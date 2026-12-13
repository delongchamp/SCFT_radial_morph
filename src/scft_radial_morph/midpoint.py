"""Geometry planning and FP64 midpoint projection for batched CUDA shells."""
from collections import Counter
from dataclasses import dataclass
from math import log, pi

import numpy as np

from .batch_cuda import shell_kernels
from .midpoint_cuda import midpoint_kernels
from .observables import Moments


_MAP_LIMIT_BYTES = 768 * 2**20
_SHARED_BYTES = 48 * 1024


@dataclass(frozen=True)
class RepeatedGeometry:
    lanes: np.ndarray
    representatives: np.ndarray
    max_entries: int
    warps: int


@dataclass(frozen=True)
class MidpointPlan:
    pairs: tuple[np.ndarray, np.ndarray]
    repeated: RepeatedGeometry | None
    workspace_bytes: int


def plan_midpoint(key, cases, problems, tile_width, cache_bytes):
    """Keep the original endpoint stencil and bound optional CSR storage."""
    cells, dr, cutoff, sigma, _, knots, pitch, _ = key
    geometries = [(problem.grid.inner_nm, case.radius_nm+case.first_midpoint_nm)
                  for case, problem in zip(cases, problems, strict=True)]
    count = Counter(geometries)
    repeated = {geometry: row for row, geometry in enumerate(g for g, n in count.items() if n > 1)}
    warps = min(4, _SHARED_BYTES//(2*8*knots))
    if cache_bytes == 0 or not warps or len(repeated) > 65535:
        repeated.clear()

    row, col = np.triu_indices(cells)
    band = (col-row)*(dr/sigma) < cutoff
    row, col = row[band], col[band]
    separation = (row+col+1)*(dr/2)
    keep = np.zeros_like(row, dtype=bool)
    max_entries = 0
    for inner, first in count:
        mean = inner+separation
        low = np.sqrt(np.maximum(mean**2-24*sigma**2, 0))
        # Include interpolation from a neighboring discarded bin over the
        # complete angular range. This is also the reference pair ordering.
        keep |= (mean > first-pitch-1e-10) & (low < first+knots*pitch+1e-10)
        if (inner, first) in repeated:
            start = np.clip(np.floor((low-first-1e-10)/pitch), 0, knots)
            end = np.clip(np.floor((mean-first+1e-10)/pitch)+2, 0, knots)
            max_entries += int((end-start).sum())
    pairs = tuple(np.asarray(a[keep], dtype=np.int32) for a in (row, col))
    if not repeated or not max_entries:
        return MidpointPlan(pairs, None, 0)

    geometry_count, pair_count = len(repeated), len(pairs[0])
    # CSR shares the row pointers and pair indices between the two channels.
    csr_bytes = 4*(geometry_count*knots+1) + 20*max_entries
    build_bytes = 8*geometry_count*(pair_count + knots + cells + 2)
    gather_bytes = 8*tile_width*(pair_count+1)
    workspace = csr_bytes + max(build_bytes, gather_bytes)
    if csr_bytes > _MAP_LIMIT_BYTES or (cache_bytes is not None and workspace > cache_bytes):
        return MidpointPlan(pairs, None, 0)

    lanes = np.array([repeated.get(geometry, -1) for geometry in geometries], dtype=np.int32)
    representatives = np.empty(geometry_count, dtype=np.int32)
    for i, lane in enumerate(lanes):
        if lane >= 0:
            representatives[lane] = i
    return MidpointPlan(pairs, RepeatedGeometry(lanes, representatives, max_entries, warps), workspace)


class MidpointProjection:
    """Cache one compatible group's angular map for the life of the solve."""

    def __init__(self, plan, mode):
        self.mode = mode
        self.geometry = plan.repeated
        self.csr = None

    def build_map(self, batch):
        xp = batch.ns.xp
        geom = self.geometry
        i, j, _ = batch.indices
        x, w = batch.angular
        cells, _, _, sigma, _, knots, pitch, _ = batch.key
        count = len(geom.representatives)
        samples = xp.asarray(geom.representatives)
        radii = xp.ascontiguousarray(batch.radii[samples])
        first = xp.ascontiguousarray(batch.centers[samples, 0])
        offsets = xp.zeros(count*knots+1, dtype=xp.int32)
        lower = xp.empty((count, i.size), dtype=xp.int32)
        upper = xp.empty_like(lower)
        params = (*map(np.int32, (i.size, cells, knots, len(x))), np.float64(sigma**2), np.float64(pitch))
        count_rows, fill_rows, _, _ = midpoint_kernels(xp, cached=True)
        count_rows(((i.size+255)//256, count), (256,), (
            i, j, radii, first, x, lower, upper, offsets[1:], *params,
        ))
        xp.cumsum(offsets, out=offsets, dtype=xp.int32)
        nnz = int(offsets[-1])
        if not 0 < nnz <= geom.max_entries:
            return None
        columns = xp.empty(nnz, dtype=xp.int32)
        mass = xp.empty(nnz, dtype=xp.float64)
        signed = xp.empty_like(mass)
        next_slot = offsets[:-1].copy()
        fill_rows(((i.size+geom.warps-1)//geom.warps, count), (32*geom.warps,), (
            i, j, radii, first, x, w, lower, upper, next_slot, columns, mass, signed, *params,
        ), shared_mem=2*8*knots*geom.warps)
        return offsets, columns, mass, signed

    def gather(self, xp, batch, left, right, score, strength, lanes, geometry, output):
        i, j, gaussian = batch.indices
        cells, _, _, _, sites, knots, _, _ = batch.key
        rows = xp.asarray(lanes, dtype=xp.int32)
        ids = xp.asarray(geometry[lanes])
        amplitudes = xp.empty((len(lanes), i.size), dtype=xp.float64)
        _, _, amplitude_kernel, gather = midpoint_kernels(xp, cached=True)
        amplitude_kernel(((i.size+3)//4, len(lanes)), (128,), (
            i, j, gaussian, left, right, score, strength, rows, amplitudes,
            *map(np.int32, (i.size, cells, sites-1)),
        ))
        gather(((knots+3)//4, len(lanes)), (128,), (
            *self.csr, amplitudes, rows, ids, output, np.int32(i.size), np.int32(knots),
        ))

    def project(self, batch, index, forward, scales, log_z, profiler):
        xp = batch.ns.xp
        cells, _, _, sigma, sites, knots, pitch, _ = batch.key
        width = forward.shape[1]
        paired_log = scales[:-1] + scales[-2::-1]
        log_offset = xp.max(paired_log, axis=0)
        coefficient = xp.exp(paired_log-log_offset)
        left = xp.ascontiguousarray((forward[:-1]*coefficient[..., None]).transpose(1, 2, 0))
        right = xp.ascontiguousarray(forward[-2::-1].transpose(1, 2, 0))
        selected = index if isinstance(index, slice) else xp.asarray(index)
        centers = batch.centers[selected]
        output = xp.zeros((width, 2, knots), dtype=xp.float64)
        i, j, gaussian = batch.indices
        x, w = batch.angular
        if i.size:
            radii, score, strength = batch.radii[selected], batch.score[selected], batch.strength[selected]
            first = xp.ascontiguousarray(centers[:, 0])
            args = (i, j, gaussian, left, right, radii, score, strength, first, x, w, output,
                    *map(np.int32, (i.size, cells, knots, sites-1, len(x))),
                    np.float64(sigma**2), np.float64(pitch))
            if self.mode == "reference":
                with profiler.section("midpoint_reference", width):
                    shell_kernels(xp)[2](((i.size+3)//4, width), (128,), args)
            else:
                uncached = self.cached_lanes(batch, index, left, right, score, strength, output, profiler)
                if len(uncached):
                    rows = xp.asarray(uncached, dtype=xp.int32)
                    with profiler.section("midpoint_warp", len(rows)):
                        midpoint_kernels(xp, cached=False)[0](((i.size+3)//4, len(rows)), (128,), (*args, rows))
        output *= xp.exp(log_offset-log(sites-1))[:, None, None]
        shell = 4*pi*centers**2*pitch
        mass = output[:, 0]
        support = (centers > 0) & (mass > 1e-12*shell)
        normalizer = xp.where(centers > 0, shell, 1)
        den = xp.where(centers > 0, mass/normalizer, 0)
        num = xp.where(centers > 0, output[:, 1]/normalizer, 0)
        qrr = xp.where(support, output[:, 1]/xp.where(support, mass, 1), 0)
        kept = xp.sum(xp.where(centers > 0, mass, 0), axis=1)
        return Moments(den, num, qrr, support, xp.exp(log_z)-kept, kept)

    def cached_lanes(self, batch, index, left, right, score, strength, output, profiler):
        """Project map-eligible rows and return the rows for warp deposition."""
        xp = batch.ns.xp
        if self.geometry is not None:
            ids = self.geometry.lanes[index]
            cached = np.flatnonzero(ids >= 0)
            if not len(cached):
                return np.arange(len(output), dtype=np.int32)
            try:
                if self.csr is None:
                    with profiler.section("midpoint_map_build", len(self.geometry.representatives)):
                        self.csr = self.build_map(batch)
                if self.csr is not None:
                    with profiler.section("midpoint_csr", len(cached)):
                        self.gather(xp, batch, left, right, score, strength, cached, ids, output)
                    return np.flatnonzero(ids < 0)
            except xp.cuda.memory.OutOfMemoryError:
                self.csr = None
            self.geometry = None
        return np.arange(len(output), dtype=np.int32)
