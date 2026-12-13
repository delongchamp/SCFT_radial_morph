"""Batched pressure and midpoint replay for the legacy Gaussian shell stencil."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from math import log, pi, sqrt
from time import perf_counter

import numpy as np

from .batch_cuda import shell_kernels
from .contour import History
from .observables import Moments
from .physics import SphereContact, sphere_contact_score
from .solver import ChainState, Solution
from .transfer import FactoredShellTransfer, angular_rule


@dataclass(frozen=True)
class BatchOptions:
    """Controls for the CUDA case axis.

    A tile cap limits the number of cases in one propagation or projection
    launch. Regrouping repacks unfinished cases across compatible tiles.
    """

    mode: str = "auto"
    tile_cases: int | None = None
    lane_policy: str = "auto"
    profile: bool = False

    def __post_init__(self):
        if self.mode not in ("auto", "serial", "batched"):
            raise ValueError("Batch mode must be auto, serial or batched")
        if self.lane_policy not in ("auto", "mask", "compact", "regroup"):
            raise ValueError("Lane policy must be auto, mask, compact or regroup")
        if self.tile_cases is not None and (not isinstance(self.tile_cases, int) or self.tile_cases < 1):
            raise ValueError("tile_cases must be a positive integer")


@dataclass(frozen=True)
class BatchProfile:
    device_seconds: dict[str, float]
    host_seconds: dict[str, float]
    launch_widths: dict[str, dict[int, int]]
    convergence_checks: int
    geometry_groups: int


class Profiler:
    def __init__(self, ns, enabled):
        self.ns = ns
        self.enabled = enabled
        self.events = defaultdict(list)
        self.host = defaultdict(float)
        self.widths = defaultdict(Counter)
        self.checks = 0
        self.groups = 0

    @contextmanager
    def section(self, name, width=0):
        if not self.enabled:
            yield
            return
        start, end = (self.ns.xp.cuda.Event() for _ in range(2))
        if width:
            self.widths[name][width] += 1
        tick = perf_counter()
        start.record(self.ns.stream)
        try:
            yield
        finally:
            end.record(self.ns.stream)
            self.events[name].append((start, end))
            self.host[name] += perf_counter() - tick

    def finish(self):
        if not self.enabled:
            return None
        self.ns.stream.synchronize()
        elapsed = self.ns.xp.cuda.get_elapsed_time
        return BatchProfile(
            {k: sum(elapsed(a, b) for a, b in pairs) / 1000 for k, pairs in self.events.items()},
            dict(self.host), {k: dict(v) for k, v in self.widths.items()}, self.checks, self.groups,
        )


def batch_key(case, problem):
    """Only group lanes with identical Gaussian and contour dimensions."""
    grid = problem.grid
    if grid.boundary != "legacy_shell" or case.train_J < 0 or case.nsites < 2:
        return None
    if grid.inner_nm <= 0 or min(problem.imposed.target) <= problem.imposed.cutoff:
        return None
    sigma = problem.chains[0].sigma_nm[0]
    cutoff_cells = grid.cutoff_sigma * sigma / grid.dr_nm
    tolerance = 16 * np.finfo(float).eps * (grid.inner_nm / grid.dr_nm + grid.cells + cutoff_cells)
    # At an exact truncation edge the legacy float subtraction can select
    # different pairs on translated grids. Keep the literal stencil there.
    if abs(cutoff_cells - round(cutoff_cells)) <= tolerance:
        return None
    return (grid.cells, grid.dr_nm, grid.cutoff_sigma, sigma, case.nsites,
            len(case.midpoint_offsets_nm), case.midpoint_step_nm, case.angle_order)


def workspace_bytes(key, width):
    """Array estimate for one tile and one shared transfer."""
    r, _, _, _, n, knots, _, _ = key
    return 8 * (4 * r*r + width * (8*n*r + 40*r + 8*knots))


def retained_bytes(key, count, history, depth):
    r, _, _, _, n, knots, _, _ = key
    # Include pressure history and output staging across compatible tiles.
    return 8 * count * ((2*depth + 18 + (2*n if history else 0)) * r + 22*knots)


@dataclass
class ShellBatch:
    ns: object
    key: tuple
    gaussian: object
    contact_gaussian: object
    indices: tuple
    angular: tuple
    radii: object
    log_radius: object
    volume: object
    diagonal: object
    score: object
    reward: object
    strength: object
    target: object
    log_target: object
    centers: object
    phi: object

    @classmethod
    def prepare(cls, ns, key, cases, problems):
        xp = ns.xp
        nr, dr, cutoff, sigma, _, knots, step, angle_order = key
        r_host = np.stack([p.grid.r_nm for p in problems])
        radii = xp.asarray(r_host)
        radius = np.asarray([c.radius_nm for c in cases])[:, None]
        score_host = sphere_contact_score(r_host, radius,
                                          np.asarray([c.contact_step_nm for c in cases])[:, None], np)
        score = xp.asarray(score_host)
        strength_host = np.expm1([c.train_J for c in cases])
        contacts = np.flatnonzero(np.any((strength_host[:, None] != 0) & (score_host > 0), axis=0))
        ncontact = int(contacts[-1] + 1) if contacts.size else 0
        strength = xp.asarray(strength_host)
        q = xp.arange(nr, dtype=xp.float64) * (dr / sigma)
        delta = q[:, None] - q[None, :]
        gaussian = xp.exp(-.5 * delta**2) * (dr / (sqrt(2*pi) * sigma))
        gaussian *= xp.abs(delta) < cutoff
        contact_gaussian = xp.ascontiguousarray(gaussian[:ncontact, :ncontact])
        front = xp.ascontiguousarray(score[:, :ncontact])
        reward = front * strength[:, None]
        # In symmetric coordinates, apply K to r before dividing by r_i.
        defect = 1 - (radii @ gaussian) / radii
        outer = r_host > (r_host[:, :1]+r_host[:, -1:]) / 2
        diagonal = xp.where(xp.asarray(outer), defect, 0)
        target = xp.asarray(np.asarray([p.imposed.target for p in problems]))
        offsets = np.stack([c.midpoint_offsets_nm for c in cases])
        centers_host = radius + offsets
        centers = xp.asarray(centers_host)
        widths = xp.asarray([c.erfc_width_nm for c in cases])
        phi = 0.5 * ns.special.erfc(-xp.asarray(offsets) / widths[:, None])

        # Share the endpoint index stencil. Prune pairs outside every lane's
        # export window using the full angular bound, including interpolation
        # from a neighboring discarded bin.
        row, col = np.triu_indices(nr)
        keep = (col-row) * (dr / sigma) < cutoff
        row, col = row[keep], col[keep]
        keep = np.zeros_like(row, dtype=bool)
        unique = {(p.grid.inner_nm, c.radius_nm + c.first_midpoint_nm)
                  for c, p in zip(cases, problems)}
        for inner, first in unique:
            mean = inner + (row + col + 1) * (dr/2)
            low = np.sqrt(np.maximum(mean**2 - 24*sigma**2, 0))
            keep |= (mean > first-step-1e-10) & (low < first+knots*step+1e-10)
        i, j = (xp.asarray(k[keep], dtype=xp.int32) for k in (row, col))
        indices = i, j, xp.ascontiguousarray(gaussian[i, j] * (4*pi*dr))
        a, b, node, weight = angular_rule(angle_order)
        width = (b-a)[:, None]
        x = a[:, None] + width*(1+node)/2
        weights = (width * weight / 2) * np.exp(-x)
        angular = xp.asarray(x.ravel()), xp.asarray((weights/weights.sum()).ravel())
        return cls(ns, key, gaussian, contact_gaussian, indices, angular, radii, xp.log(radii),
                   4*pi*radii**2*dr, diagonal, score, reward, strength, target,
                   xp.log(target), centers, phi)

    def take(self, index):
        xp = self.ns.xp
        return ShellLanes(self, self.diagonal[index], xp.ascontiguousarray(
            self.score[index, :self.contact_gaussian.shape[0]]), self.reward[index],
            self.radii[index], self.log_radius[index], self.log_target[index],
            self.target[index])

    def project(self, index, forward, scales, log_z):
        xp = self.ns.xp
        nr, _, _, sigma, sites, knots, step, _ = self.key
        width = forward.shape[1]
        paired_log = scales[:-1] + scales[-2::-1]
        log_offset = xp.max(paired_log, axis=0)
        coefficient = xp.exp(paired_log - log_offset)
        left = xp.ascontiguousarray((forward[:-1] * coefficient[..., None]).transpose(1, 2, 0))
        right = xp.ascontiguousarray(forward[-2::-1].transpose(1, 2, 0))
        output = xp.zeros((width, 2, knots), dtype=xp.float64)
        i, j, gaussian = self.indices
        x, w = self.angular
        centers = self.centers[index]
        if i.size:
            kernel = shell_kernels(xp)[2]
            kernel(((i.size+3)//4, width), (128,), (
                i, j, gaussian, left, right, self.radii[index], self.score[index],
                self.strength[index], xp.ascontiguousarray(centers[:, 0]), x, w, output,
                np.int32(i.size), np.int32(nr), np.int32(knots), np.int32(sites-1),
                np.int32(len(x)), np.float64(sigma**2), np.float64(step),
            ))
        output *= xp.exp(log_offset - log(sites-1))[:, None, None]
        shell = 4*pi*centers**2*step
        mass = output[:, 0]
        support = (centers > 0) & (mass > 1e-12*shell)
        normalizer = xp.where(centers > 0, shell, 1)
        den = xp.where(centers > 0, mass/normalizer, 0)
        num = xp.where(centers > 0, output[:, 1]/normalizer, 0)
        qrr = xp.where(support, output[:, 1]/xp.where(support, mass, 1), 0)
        kept = xp.sum(xp.where(centers > 0, mass, 0), axis=1)
        return Moments(den, num, qrr, support, xp.exp(log_z)-kept, kept)


@dataclass
class ShellLanes:
    batch: ShellBatch
    diagonal: object
    contact: object
    reward: object
    radii: object
    log_radius: object
    log_target: object
    target: object

    def transfer(self, values):
        xp = self.batch.ns.xp
        c = self.contact.shape[1]
        result = values @ self.batch.gaussian
        if c:
            result[:, :c] += ((values[:, :c] * self.contact) @ self.batch.contact_gaussian) * self.reward
        result += self.diagonal * values
        return result

    def stationary(self):
        xp = self.batch.ns.xp
        # v is the stationary fragment in the radius-scaled coordinates.
        v = self.radii * xp.sqrt(self.target)
        for _ in range(64):
            v = self.radii * xp.sqrt(v * self.target / self.transfer(v))
        return v, self.transfer(v), 2 * (xp.log(v) - self.log_radius) - self.log_target

    def precondition(self, value, stationary, zv, sites):
        # The stationary Markov matrix is similar to a symmetric transfer.
        # Approximate (I+A)^(-1) by a degree-two shifted Neumann polynomial.
        # The I/n part preserves a finite pressure response in the bulk mode.
        def markov(x):
            return self.transfer(stationary*x) / zv

        difference = value - markov(value)
        out = difference
        for _ in range(2):
            out = difference + (out - 2*markov(out))/3
        return (2/3)*out + value/sites

    def propagate(self, logw):
        xp = self.batch.ns.xp
        nr, _, _, _, n, _, _, _ = self.batch.key
        width = len(logw)
        c = self.contact.shape[1]
        bounded = xp.clip(logw, -240, 240)
        weight = xp.exp(bounded)
        forward = xp.empty((n, width, nr), dtype=xp.float64)
        logs = xp.empty((n, width), dtype=xp.float64)
        start = weight*self.radii
        factor = xp.maximum(xp.max(start, axis=1), 1e-300)
        forward[0] = start/factor[:, None]
        logs[0] = xp.log(factor)
        front = xp.ascontiguousarray(forward[0, :, :c]*self.contact)
        neutral = xp.empty_like(start)
        contact = xp.empty_like(front)
        advance, density, _ = shell_kernels(xp)
        grid = (width,)
        dim = (128,)
        for k in range(1, n):
            xp.matmul(forward[k-1], self.batch.gaussian, out=neutral)
            if c:
                xp.matmul(front, self.batch.contact_gaussian, out=contact)
            advance(grid, dim, (neutral, contact, self.diagonal, self.reward, self.contact,
                                weight, forward[k-1], logs[k-1], forward[k], logs[k], front,
                                np.int32(nr), np.int32(c)))
        paired = logs + logs[::-1]
        offset = xp.max(paired, axis=0)
        coeff = xp.exp(paired-offset)
        output = xp.empty_like(weight)
        density(((width*nr+255)//256,), (256,), (
            forward, logs, offset, coeff, bounded, self.log_radius, output,
            np.int32(width), np.int32(nr), np.int32(n), np.float64(log(n)),
        ))
        return forward, logs, output


class PressureState:
    """Independent iteration state and Anderson histories indexed by case."""

    def __init__(self, batch, options):
        self.batch, self.options = batch, options
        self.xp = xp = batch.ns.xp
        b, nr = batch.radii.shape
        self.current = xp.empty_like(batch.radii)
        self.best = xp.empty_like(batch.radii)
        self.best_norm = xp.full(b, xp.inf)
        self.status = xp.zeros(b, dtype=xp.int8)
        self.stationary = xp.empty_like(batch.radii)
        self.zv = xp.empty_like(batch.radii)
        self.baseline = xp.empty_like(batch.radii)
        self.previous = xp.empty_like(batch.radii)
        self.previous_step = xp.empty_like(batch.radii)
        depth = options.history if options.mixing == "anderson" else 0
        self.dx = xp.empty((b, depth, nr), dtype=xp.float64)
        self.dg = xp.empty_like(self.dx)
        self.record = xp.full((options.max_updates+1, b), xp.nan)

    def initialize(self, idx, warm, profiler):
        xp = self.xp
        lanes = self.batch.take(idx)
        with profiler.section("pressure_setup", len(lanes.radii)):
            v, zv, logw = lanes.stationary()
            self.stationary[idx], self.zv[idx], self.baseline[idx] = v, zv, logw
            self.current[idx], self.best[idx] = logw, logw
        if not any(s is not None for s in warm):
            return
        initial = xp.stack([logw[k] if s is None else -s.fields_kbt[0]
                            for k, s in enumerate(warm)])
        baseline = xp.stack([logw[k] if s is None or s.stationary_log_weight is None
                             or s.stationary_log_weight.shape != logw[k].shape
                             else s.stationary_log_weight for k, s in enumerate(warm)])
        candidates = logw, initial, initial + logw - baseline
        errors = []
        for candidate in candidates:
            with profiler.section("propagation", len(logw)):
                errors.append(xp.max(xp.abs(lanes.propagate(candidate)[2] - lanes.log_target), axis=1))
        error = xp.stack(errors)
        selected = xp.argmin(xp.where(xp.isfinite(error), error, xp.inf), axis=0)
        initial = xp.take_along_axis(xp.stack(candidates), selected[None, :, None], axis=0)[0]
        self.current[idx] = self.best[idx] = initial

    def update(self, idx, iteration, profiler):
        xp, opts = self.xp, self.options
        lanes = self.batch.take(idx)
        current = self.current[idx]
        with profiler.section("propagation", len(current)):
            error = lanes.propagate(current)[2]-lanes.log_target
        with profiler.section("mixing", len(current)):
            active = self.status[idx] == 0
            maximum = xp.max(xp.abs(error), axis=1)
            finite = xp.isfinite(maximum)
            best = active & finite & (maximum < self.best_norm[idx])
            self.best[idx] = xp.where(best[:, None], current, self.best[idx])
            self.best_norm[idx] = xp.where(best, maximum, self.best_norm[idx])
            self.record[iteration, idx] = xp.where(active, maximum, xp.nan)
            converged = active & finite & (maximum <= opts.tolerance)
            failed = active & ~finite
            active &= ~(converged | failed)
            self.status[idx] = xp.where(converged, 1, xp.where(failed, 2, self.status[idx]))
            if iteration == opts.max_updates:
                return
            step = lanes.precondition(xp.where(active[:, None], error, 0),
                                      self.stationary[idx], self.zv[idx], self.batch.key[4])
            proposal = -opts.damping * step
            if opts.mixing == "anderson":
                if iteration:
                    slot = (iteration-1) % opts.history
                    self.dx[idx, slot, :] = current-self.previous[idx]
                    self.dg[idx, slot, :] = step-self.previous_step[idx]
                    depth = min(iteration, opts.history)
                    dx, dg = self.dx[idx, :depth, :], self.dg[idx, :depth, :]
                    gram = dg @ dg.transpose(0, 2, 1)
                    penalty = xp.maximum(xp.trace(gram, axis1=1, axis2=2)*1e-12, 1e-28)
                    gram += penalty[:, None, None]*xp.eye(depth)
                    rhs = (dg @ step[..., None])
                    coeff = xp.linalg.solve(gram, rhs)
                    proposal -= ((dx-opts.damping*dg).transpose(0, 2, 1) @ coeff)[..., 0]
                self.previous[idx], self.previous_step[idx] = current, step
            self.current[idx] = xp.where(active[:, None],
                                         current+xp.clip(proposal, -3, 3), current)


def _tiles(count, capacity):
    return [slice(lo, min(lo+capacity, count)) for lo in range(0, count, capacity)]


def _pressure(state, initial_tiles, capacity, policy, profiler):
    xp, opts = state.xp, state.options
    if policy == "regroup":
        waves = initial_tiles
        active = len(state.status)
        for step in range(opts.max_updates+1):
            for idx in waves:
                state.update(idx, step, profiler)
            if step % opts.check_every == 0 and step < opts.max_updates:
                with profiler.section("scheduler"):
                    remaining = xp.flatnonzero(state.status == 0)
                    profiler.checks += 1
                    if not len(remaining):
                        break
                    if len(remaining) < active:
                        active = len(remaining)
                        waves = [remaining[t] for t in _tiles(active, capacity)]
        return
    for initial in initial_tiles:
        idx = initial
        active = initial.stop-initial.start
        for step in range(opts.max_updates+1):
            state.update(idx, step, profiler)
            if step % opts.check_every or step == opts.max_updates:
                continue
            with profiler.section("scheduler"):
                profiler.checks += 1
                if policy == "mask":
                    if not bool(xp.any(state.status[idx] == 0)):
                        break
                else:
                    select = xp.flatnonzero(state.status[idx] == 0)
                    if not len(select):
                        break
                    if len(select) < active:
                        active = len(select)
                        idx = select+idx.start if isinstance(idx, slice) else idx[select]


def solve_shells(ns, key, cases, problems, warm, capacity, options, retain_histories, profiler):
    """Yield original lane order with per-case state and device arrays."""
    xp = ns.xp
    config = problems[0].options
    with profiler.section("pressure_setup"):
        batch = ShellBatch.prepare(ns, key, cases, problems)
        pressure = PressureState(batch, config)
        tiles = _tiles(len(cases), capacity)
    for idx in tiles:
        pressure.initialize(idx, warm[idx], profiler)
    profiler.groups += 1
    policy = options.lane_policy
    if policy == "auto":
        policy = "compact" if len(cases) >= 8 else "mask"
    _pressure(pressure, tiles, capacity, policy, profiler)
    diagnostics = pressure.record.get()
    status = pressure.status.get()
    for idx in tiles:
        stopped = pressure.best[idx]
        with profiler.section("propagation", len(stopped)):
            forward, logs, log_density = batch.take(idx).propagate(stopped)
            volume = batch.volume[idx]
            radii = batch.radii[idx]
            partition = xp.sum(forward[-1] * volume / radii, axis=1)
            log_z = xp.log(partition) + logs[-1]
            phi = xp.exp(log_density)
            error = phi - batch.target[idx]
            metrics = xp.stack((xp.max(xp.abs(xp.expm1(log_density-batch.log_target[idx])), axis=1),
                                xp.max(xp.abs(error), axis=1),
                                xp.sqrt(xp.sum(error**2*volume, axis=1)/xp.sum(volume, axis=1))), axis=1)
        metrics = metrics.get()
        ok = (status[idx] == 1) & np.all(np.isfinite(metrics), axis=1)
        moment = None
        if ok.any():
            successful = np.flatnonzero(ok)
            with profiler.section("midpoint", len(successful)):
                if len(successful) == len(stopped):
                    moment = batch.project(idx, forward, logs, log_z)
                else:
                    select = xp.asarray(successful)
                    moment = batch.project(idx.start+select, forward[:, select], logs[:, select], log_z[select])
        if retain_histories:
            f = forward / radii[None]
            weight = xp.exp(xp.clip(stopped, -240, 240))
            log_reweight = logs + logs[::-1] - log_z[None]
            sites = f * f[::-1] * xp.exp(log_reweight[..., None]) / weight[None]
        j = 0
        for i, lane in enumerate(range(idx.start, idx.stop)):
            case, problem = cases[lane], problems[lane]
            chain = ()
            if retain_histories and np.isfinite(metrics[i]).all():
                history = History(f[:, i], f[::-1, i], logs[:, i], logs[::-1, i], log_z[i], sites[:, i])
                op = FactoredShellTransfer(batch.gaussian, batch.contact_gaussian, volume[i], radii[i],
                    key[3], batch.diagonal[lane], problem.grid,
                    SphereContact(case.radius_nm, case.contact_step_nm, case.train_J),
                    batch.score[lane], float(np.expm1(case.train_J)), case.angle_order)
                ends = xp.ones_like(radii[i])
                chain = (ChainState(xp.broadcast_to(weight[i], (key[4], key[0])),
                    (op,)*(key[4]-1), (ends, ends), history, (0,)*key[4], xp.exp(log_z[i])/key[4]),)
            state_label = "converged" if ok[i] else "max_updates"
            if status[lane] == 2 or not np.isfinite(metrics[i]).all():
                state_label = "nonfinite"
            log_history = tuple((k, float(value)) for k, value in enumerate(diagnostics[:, lane])
                                if not np.isnan(value))
            solution = Solution(problem, (-stopped[i])[None], phi[i:i+1], chain, state_label,
                                *map(float, metrics[i]), log_history, 0, pressure.baseline[lane])
            if ok[i]:
                at = slice(j, j+1)
                lane_moments = Moments(moment.M[at], moment.Grr[at], moment.Qrr[at],
                                       moment.supported[at], moment.discarded_mass[at], moment.represented_mass[at])
                j += 1
                yield solution, batch.centers[lane], batch.phi[lane], lane_moments
            else:
                yield solution, None, None, None
