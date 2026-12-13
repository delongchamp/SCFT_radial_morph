"""Finite-link midpoint mass and signed radial order."""
from dataclasses import dataclass
from math import pi, sqrt
from typing import Any

import numpy as np

from .backend import Backend, get_backend
from .solver import Solution
from .transfer import Transfer, angular_samples, device_rule


@dataclass(frozen=True)
class Moments:
    M: Any
    Grr: Any
    Qrr: Any
    supported: Any
    discarded_mass: Any
    represented_mass: Any


def project_pairs(ns: Backend, transfer: Transfer, pair, centers_nm, step_nm: float):
    """Deposit a matrix of contour cuts. Return mass, numerator and overflow.

    pair[i,j] is the product of forward history at left endpoint i and
    reverse history at right endpoint j, without the cut's transfer.
    """
    xp = ns.xp
    r = transfer.radii_nm
    grid = transfer.grid
    sigma = transfer.sigma_nm
    legacy = grid.boundary == "legacy_shell"
    rule = device_rule(transfer.angle_order, xp)
    count = len(centers_nm)
    # Generate compact endpoint pairs on the host from immutable mesh metadata.
    # Dynamic nonzero/find on CUDA would need a synchronization for its shape.
    rh = grid.r_nm
    select = np.abs(rh[:, None] - rh[None, :]) < grid.cutoff_sigma * sigma
    i_host, j_host = np.nonzero(np.triu(select))
    i, j = xp.asarray(i_host), xp.asarray(j_host)
    output = xp.zeros((2, count + 2), dtype=xp.float64)
    bond = transfer.bond

    def deposit(midpoint, mass, p2):
        fractional = (midpoint - centers_nm[0]) / step_nm
        index = xp.floor(fractional).astype(xp.int64)
        upper = fractional - index
        lower_index = xp.clip(index + 1, 0, count + 1)
        upper_index = xp.clip(index + 2, 0, count + 1)
        for bins, factor in ((lower_index, 1 - upper), (upper_index, upper)):
            # add.at avoids dynamic output shapes and host waits on CUDA.
            m = mass * factor
            xp.add.at(output[0], bins.ravel(), m.ravel())
            xp.add.at(output[1], bins.ravel(), (m * p2).ravel())

    prefactor = sqrt(8 * pi) * grid.dr_nm**2 / sigma
    for first in range(0, len(i_host), 4096):
        sl = slice(first, first + 4096)
        a, b = i[sl], j[sl]
        ra, rb = r[a], r[b]
        left = pair[a, b]
        right = xp.where(a != b, pair[b, a], 0)
        if bond is not None:
            left = left * bond.pair(transfer.prepared, b, a)
            right = right * bond.pair(transfer.prepared, a, b)
        amplitude = prefactor * ra * rb * xp.exp(-0.5 * ((ra - rb) / sigma)**2)
        midpoint, p2, angular = angular_samples(ra[:, None], rb[:, None], sigma, xp, rule, legacy)
        if bond is not None and bond.angular:
            # The discrete transfer's angular average is normalized to the
            # analytic Gaussian scalar before pair weighting.
            if not legacy:
                exact = -xp.expm1(-2 * ra * rb / sigma**2)
                integrated = angular.sum(axis=-1)
                angular *= (exact / xp.where(integrated > 0, integrated, 1))[:, None]
            angular *= bond.angle(midpoint, p2, xp)
        mass = (amplitude * (left + right) * transfer.scale)[:, None] * angular
        deposit(midpoint, mass, p2)
    closure = pair.diagonal() * transfer.volumes_nm3 * transfer.boundary_return
    if not legacy:
        deposit(r, closure, xp.zeros_like(r))
        closure = xp.zeros_like(closure)
    return output[:, 1:-1], output[0, 0] + output[0, -1] + closure.sum()


def _moments(solution, ns, centers, step):
    xp = ns.xp
    labels = solution.problem.species
    mass = xp.zeros((len(labels), len(centers)))
    numerator = xp.zeros_like(mass)
    discarded = xp.zeros(len(labels))
    shell_volume = 4 * pi * centers**2 * step
    for state in solution.chains:
        nsites = len(state.species_indices)
        if nsites == 1:
            continue
        h = state.history
        groups: dict[tuple[int, int, int], list[int]] = {}
        for i, op in enumerate(state.transfers):
            a, b = sorted(state.species_indices[i:i+2])
            groups.setdefault((id(op), a, b), []).append(i)
        scale = state.chain_number / (nsites - 1)
        if solution.problem.imposed is not None:
            scale *= nsites
        for (_, a, b), links in groups.items():
            ix = xp.asarray(links)
            factor = xp.exp(h.forward_log[ix] + h.backward_log[ix + 1] - h.log_partition)
            pair = (h.forward[ix] * factor[:, None]).T @ h.backward[ix + 1]
            both, outside = project_pairs(ns, state.transfers[links[0]], pair, centers, step)
            shares = ((a, 1.0),) if a == b else ((a, 0.5), (b, 0.5))
            for k, share in shares:
                mass[k] += both[0] * scale * share
                numerator[k] += both[1] * scale * share
                discarded[k] += outside * scale * share
    support = (centers[None, :] > 0) & (mass > 1e-12 * shell_volume)
    normalizer = xp.where(shell_volume > 0, shell_volume, 1)
    total = mass.sum(axis=-1)
    # An exact-origin knot has no shell measure under radial midpoint quadrature.
    lost_origin = xp.sum(xp.where(centers == 0, mass, 0), axis=-1)
    M = xp.where(centers > 0, mass / normalizer, 0)
    G = xp.where(centers > 0, numerator / normalizer, 0)
    Q = xp.where(support, numerator / xp.where(support, mass, 1), 0)
    return Moments(M, G, Q, support, discarded + lost_origin, total - lost_origin)


def midpoint_moments(solution: Solution, centers_nm: np.ndarray, *,
                     backend: str = "numpy", stream: Any = None) -> Moments:
    """Evaluate a uniform array of absolute midpoint knots on the state device."""
    if solution.status != "converged" or not solution.chains:
        raise ValueError("Midpoint evaluation requires converged retained chain histories")
    centers = np.asarray(centers_nm)
    if (centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all()
            or centers[0] < 0):
        raise ValueError("Use at least two finite nonnegative midpoint centers")
    step = float(centers[1] - centers[0])
    if step <= 0 or not np.allclose(np.diff(centers), step, rtol=1e-9, atol=1e-12):
        raise ValueError("Midpoint centers must increase uniformly")
    ns = get_backend(backend, "float64", stream)
    if not isinstance(solution.phi, ns.xp.ndarray):
        raise ValueError("Use the backend of the solved state")
    if ns.xp is not np and solution.phi.device.id != ns.xp.cuda.runtime.getDevice():
        raise ValueError("Solved state is on a different CUDA device")
    with ns.context():
        return _moments(solution, ns, ns.xp.asarray(centers, dtype=float), step)


def radial_tensor(xyz, qrr, xp=np):
    """Reconstruct a traceless tensor in a common Cartesian frame."""
    norms = xp.linalg.norm(xyz, axis=-1)
    unit = xyz / xp.where(norms[..., None] > 0, norms[..., None], 1)
    order = xp.where(norms > 0, qrr, 0)
    return order[..., None, None] * (3 * unit[..., :, None] * unit[..., None, :] - xp.eye(3)) / 2


def sample_cartesian(r_nm, phi, M, Grr, xyz, *, block: int = 3, xp=np):
    """Sample scalar channels and G tensors at Cartesian centers, then block-average.

    The G tensor is formed in one frame before aggregation. This is an
    observation of a spherical model on a Cartesian lattice.
    """
    if xyz.ndim != 4 or xyz.shape[-1] != 3 or block < 1 or any(x % block for x in xyz.shape[:3]):
        raise ValueError("Supply a Cartesian [x,y,z,3] grid divisible by the block size")
    r = xp.linalg.norm(xyz, axis=-1)
    scalar = xp.interp(r, r_nm, phi)
    mass = xp.interp(r, r_nm, M, left=0, right=0)
    g = radial_tensor(xyz, xp.interp(r, r_nm, Grr, left=0, right=0), xp)
    x, y, z = r.shape

    def reduce(a):
        return a.reshape(x//block, block, y//block, block, z//block, block, *a.shape[3:]).mean((1, 3, 5))

    return {"phi": reduce(scalar), "M": reduce(mass), "G": reduce(g)}
