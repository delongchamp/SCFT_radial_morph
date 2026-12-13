"""Reciprocal radial quadrature and discrete transfer operators."""
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt, pi
from typing import Any

import numpy as np

from .backend import Backend
from .physics import Bond
from .problem import RadialGrid


def gaussian_radial(target_nm: Any, source_nm: Any, sigma_nm: float, xp=np) -> Any:
    """Gaussian conditional density against dr_source, with a regular origin."""
    r, s = target_nm, source_nm
    variance = sigma_nm**2
    base = xp.exp(-0.5 * ((r - s) / sigma_nm)**2) / (sqrt(2 * pi) * sigma_nm)
    angular = -xp.expm1(-2 * r * s / variance)
    safe_r = xp.where(r > 0, r, 1.0)
    return base * xp.where(r > 0, s / safe_r * angular, 2 * s**2 / variance)


@lru_cache(maxsize=12)
def angular_rule(order: int):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    bounds = np.array([0.0, .001, .01, .1, 1., 4., 12., 24., 48.])
    return bounds[:-1], bounds[1:], nodes, weights


def angular_samples(ri, rj, sigma, xp, rule, legacy=False):
    low, high, nodes, weights = rule
    if legacy:
        width = high - low
    else:
        limit = 2 * ri * rj / sigma**2
        width = xp.maximum(xp.minimum(limit, high) - low, 0)
    x = (low + width * (1 + nodes) / 2)
    w = width * weights * xp.exp(-x) / 2
    if legacy:
        w = w / xp.sum(w)
    midpoint = xp.sqrt(xp.maximum(((ri + rj) / 2)**2 - .5 * sigma**2 * x, 0))
    separation2 = (ri - rj)**2 + 2 * sigma**2 * x
    divisor = 4 * midpoint**2 * separation2
    cosine2 = ((rj**2 - ri**2)**2) / xp.where(divisor > 0, divisor, 1)
    p2 = xp.where(divisor > 0, (3 * cosine2 - 1) / 2, 0)
    return midpoint, p2, w


def device_rule(order, xp):
    lo, hi, nodes, weights = angular_rule(order)
    return tuple(xp.asarray(a) for a in (
        np.repeat(lo, order), np.repeat(hi, order), np.tile(nodes, len(lo)),
        np.tile(weights, len(lo)),
    ))


@dataclass
class Transfer:
    matrix: Any
    volumes_nm3: Any
    radii_nm: Any
    sigma_nm: float
    boundary_return: Any
    scale: float
    grid: RadialGrid
    bond: Bond | None
    prepared: Any
    angle_order: int

    def forward(self, values):
        return values @ self.matrix.T

    def reverse(self, values):
        # Reverse on the final radial axis, in the shell-volume inner product.
        return ((values * self.volumes_nm3) @ self.matrix) / self.volumes_nm3


def make_transfer(grid: RadialGrid, sigma_nm: float, backend: Backend,
                  bond: Bond | None = None, angle_order: int = 8) -> Transfer:
    xp = backend.xp
    r = xp.asarray(grid.r_nm)
    volume = xp.asarray(grid.volumes_nm3)
    diff = (r[:, None] - r[None, :]) / sigma_nm
    inside = xp.abs(diff) < grid.cutoff_sigma
    legacy = grid.boundary == "legacy_shell"
    if legacy:
        neutral = xp.exp(-.5 * diff**2) * (r[None, :] / r[:, None])
        neutral *= grid.dr_nm / (sqrt(2 * pi) * sigma_nm)
    else:
        neutral = gaussian_radial(r[:, None], r[None, :], sigma_nm, xp) * grid.dr_nm
    neutral *= inside
    if grid.boundary == "closed":
        # Midpoint quadrature can slightly overshoot one. Uniform attenuation
        # preserves reciprocity before returning the unresolved mass locally.
        attenuation = 1 / xp.maximum(1., xp.max(neutral.sum(axis=1)))
        neutral *= attenuation
        diagonal = xp.maximum(0, 1 - neutral.sum(axis=1))
    elif grid.boundary in ("legacy_shell", "bulk"):
        attenuation = 1.0
        defect = 1 - neutral.sum(axis=1)
        if not legacy:
            defect = xp.maximum(0, defect)
        diagonal = xp.where(r > (r[0] + r[-1]) / 2, defect, 0)
    else:
        attenuation = 1.0
        diagonal = xp.zeros_like(r)
    prepared = None
    if bond is not None:
        prepared = bond.prepare(r, xp)
        inds = xp.arange(grid.cells)
        neutral *= bond.pair(prepared, inds[:, None], inds[None, :])
        if bond.angular:
            rule = device_rule(angle_order, xp)
            for first in range(0, grid.cells, 8):
                ends = min(first + 8, grid.cells)
                ri = r[first:ends, None, None]
                rj = r[None, :, None]
                midpoint, p2, weight = angular_samples(ri, rj, sigma_nm, xp, rule, legacy)
                denominator = xp.sum(weight, axis=-1)
                multiplier = xp.sum(weight * bond.angle(midpoint, p2, xp), axis=-1)
                neutral[first:ends] *= multiplier / xp.where(denominator > 0, denominator, 1)
    neutral[xp.diag_indices(grid.cells)] += diagonal
    return Transfer(neutral, volume, r, sigma_nm, diagonal, attenuation, grid, bond, prepared, angle_order)


@dataclass
class FactoredShellTransfer:
    """Lazy per-case view for a retained history from a shared shell operator."""

    gaussian: Any
    contact_gaussian: Any
    volumes_nm3: Any
    radii_nm: Any
    sigma_nm: float
    boundary_return: Any
    grid: RadialGrid
    bond: Bond
    prepared: Any
    strength: float
    angle_order: int
    scale = 1.0

    @property
    def matrix(self):
        """Materialize a dense view for diagnostics that inspect link weights."""
        r = self.radii_nm
        c = self.prepared
        value = self.gaussian * (r[None, :] / r[:, None])
        value *= 1 + self.strength * c[:, None] * c[None, :]
        value.ravel()[::len(r)+1] += self.boundary_return
        return value

    def forward(self, values):
        scaled = values * self.radii_nm
        out = scaled @ self.gaussian
        c = self.contact_gaussian.shape[0]
        if c and self.strength:
            score = self.prepared[:c]
            out[..., :c] += ((scaled[..., :c]*score) @ self.contact_gaussian) * score * self.strength
        return out / self.radii_nm + values * self.boundary_return

    def reverse(self, values):
        return self.forward(values)
