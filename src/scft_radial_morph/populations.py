"""Train, loop and tail diagnostics for a reciprocal free-ended homopolymer."""
from dataclasses import dataclass
from math import isfinite, pi
from typing import Any

import numpy as np

from .backend import get_backend
from .observables import Moments, project_pairs
from .solver import Solution


SITE_CLASSES = ("fully_inside", "inside_flanked", "inside_terminal",
                "outside_loop", "outside_tail", "never_entered")
LINK_CLASSES = ("DD", "loop", "tail", "free")


@dataclass
class Populations:
    site_phi: Any
    link_moments: Moments | None
    additive_Qrr: Any
    run_counts: Any
    number_probability: Any
    site_probability: Any
    statistics: dict


def contact_populations(solution: Solution, *, cut_radius_nm: float, centers_nm: np.ndarray | None = None,
                        backend: str = "numpy", stream: Any = None) -> Populations:
    """Count excursions at a reporting radius without changing the pressure."""
    if not isfinite(cut_radius_nm):
        raise ValueError("Reporting radius must be finite")
    ns = get_backend(backend, "float64", stream)
    xp = ns.xp
    if not isinstance(solution.phi, xp.ndarray):
        raise ValueError("Use the backend of the solved state")
    if (solution.status != "converged" or solution.problem.imposed is None
            or len(solution.chains) != 1):
        raise ValueError("Use a converged imposed-density solution")
    state = solution.chains[0]
    chain = solution.problem.chains[0]
    if (chain.left_end is not None or chain.right_end is not None
            or len(state.transfers) == 0 or len({id(op) for op in state.transfers}) != 1):
        raise ValueError("Populations require free ends and one repeated transfer")
    op = state.transfers[0]
    if op.bond is not None and not getattr(op.bond, "reciprocal", False):
        raise ValueError("Populations require a reciprocal transfer")
    if xp is not np and solution.phi.device.id != xp.cuda.runtime.getDevice():
        raise ValueError("Solved state is on a different CUDA device")
    with ns.context():
        w = state.weights[0]
        h = state.history
        f, log = h.forward, h.forward_log
        n = len(f)
        region = op.radii_nm < cut_radius_nm
        volume = op.volumes_nm3
        scale = xp.exp(log[:-1] - log[1:])[:, None]

        def restrict(mask):
            rows = [f[0] * mask]
            for ratio in scale:
                rows.append(w * mask * op.forward(rows[-1]) * ratio)
            return xp.stack(rows)

        inside, outside = restrict(region), restrict(~region)
        visited, left_inside = xp.maximum(f - outside, 0), xp.maximum(f - inside, 0)
        site_weight = xp.exp(log + log[::-1] - h.log_partition)[:, None] / xp.where(w > 0, w, 1)

        def sites(a, b):
            return xp.sum(a * b[::-1] * site_weight, axis=0)

        count_scale = state.chain_number * solution.problem.species[0].volume_nm3
        site_phi = count_scale * xp.stack((
            sites(inside, inside), sites(left_inside, left_inside) * region,
            2 * sites(left_inside, inside), sites(visited, visited) * ~region,
            2 * sites(visited, outside), sites(outside, outside),
        ))
        link_weight = xp.exp(log[:-1] + log[-2::-1] - h.log_partition)

        def pairs(a, b):
            return (a[:-1] * link_weight[:, None]).T @ b[-2::-1]

        dd = pairs(f, f) * (region[:, None] & region[None, :])
        free = pairs(outside, outside)
        crossing = pairs(outside, visited)
        loop = xp.maximum(pairs(visited, visited) - dd, 0)
        cut_matrices = (dd, loop, crossing + crossing.T, free)
        cut_counts = xp.stack([xp.sum(p * op.matrix.T * volume[None, :]) for p in cut_matrices])
        inside_sites = xp.sum(solution.phi[0] * volume * region) / count_scale
        touch = xp.clip(1 - xp.sum(outside[-1] * volume) * xp.exp(log[-1] - h.log_partition), 0, 1)
        runs = inside_sites - cut_counts[0]

        def ratio(a, b):
            return xp.where(b > 0, a / xp.where(b > 0, b, 1), xp.nan)

        def lengths(mask):
            started = xp.concatenate((
                f[:1], op.forward(f[:-1] * ~mask) * w * scale,
            )) * mask
            rows = started
            result = []
            for size in range(1, n + 1):
                stop = n - size + 1
                mass = xp.sum(rows * started[:stop][::-1] * site_weight[size - 1:] * volume, axis=-1)
                empty = xp.zeros((), dtype=w.dtype)
                result.append(xp.stack((mass[0] if stop == 1 else empty,
                                        mass[0] + mass[-1] if stop > 1 else empty,
                                        mass[1:-1].sum())))
                if stop > 1:
                    rows = op.forward(rows[:-1]) * w * mask * scale[size - 1:]
            return xp.stack(result, axis=1)

        train = lengths(region)
        away = lengths(~region)
        counts = xp.stack((train.sum(axis=0), away[2], away[1]))
        weighted = counts * xp.arange(1, n + 1)
        statistics = {
            "inside_sites_per_chain": inside_sites, "DD_links_per_chain": cut_counts[0],
            "runs_per_chain": runs, "touch_probability": touch,
            "sites_per_run": ratio(inside_sites, runs),
            "loops_per_touching_chain": ratio(counts[1].sum(), touch),
            "runs_per_touching_chain": ratio(runs, touch),
            "site_closure": xp.max(xp.abs(site_phi.sum(axis=0) - solution.phi[0])),
            "link_closure": xp.abs(cut_counts.sum() - (n - 1)),
            "touch_defined": touch > 0,
        }
        moments = additive = None
        if centers_nm is not None:
            centers = np.asarray(centers_nm, dtype=float)
            if (centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all()
                    or centers[0] <= 0 or centers[1] <= centers[0]
                    or not np.allclose(np.diff(centers), centers[1] - centers[0])):
                raise ValueError("Use positive uniform midpoint centers")
            step = float(centers[1] - centers[0])
            centers = xp.asarray(centers)
            projected = [project_pairs(ns, op, matrix, centers, step) for matrix in cut_matrices]
            counts_scale = state.chain_number * n / (n - 1)
            channels = xp.stack([values for values, _ in projected]) * counts_scale
            outside_mass = xp.stack([lost for _, lost in projected]) * counts_scale
            density = channels / (4 * pi * centers**2 * step)
            mass, numerator = density[:, 0], density[:, 1]
            q = ratio(numerator, xp.where(mass > 1e-12, mass, 0))
            moments = Moments(mass, numerator, xp.nan_to_num(q, nan=0), mass > 1e-12,
                              outside_mass, channels[:, 0].sum(axis=1))
            additive = ratio(numerator, xp.where(mass.sum(axis=0) > 1e-12, mass.sum(axis=0), 0))
        return Populations(site_phi, moments, additive, counts, ratio(counts, counts.sum(axis=1, keepdims=True)),
                           ratio(weighted, weighted.sum(axis=1, keepdims=True)), statistics)
