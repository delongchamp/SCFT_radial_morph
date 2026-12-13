"""Site and link interactions for the Gaussian-chain model."""
from dataclasses import dataclass
from math import exp, expm1, isfinite, sqrt
from typing import Any, Protocol


class SiteField(Protocol):
    """Return site energies on the supplied namespace as [species, radius]."""

    def energy(self, r_nm: Any, species: tuple[str, ...], xp: Any) -> Any: ...


class DensityField(Protocol):
    """Return additional one-site energies from local densities [species, radius]."""

    def energy(self, phi: Any, r_nm: Any, species: tuple[str, ...], xp: Any) -> Any: ...


class Bond(Protocol):
    """An interaction can supply an endpoint factor and an angular factor.

    Factors multiply the neutral Gaussian Boltzmann weight. Angular factors
    receive the same midpoint radius and P2 used by the moment operator.
    """

    angular: bool

    def prepare(self, r_nm: Any, xp: Any) -> Any: ...

    def pair(self, prepared: Any, target: Any, source: Any) -> Any: ...

    def angle(self, midpoint_nm: Any, p2: Any, xp: Any) -> Any: ...


@dataclass(frozen=True)
class SphereContact:
    radius_nm: float
    step_nm: float = 0.4
    strength: float = 0.0
    angular = False
    reciprocal = True

    def __post_init__(self):
        if not all(isfinite(x) for x in (self.radius_nm, self.step_nm, self.strength)):
            raise ValueError("Contact parameters must be finite")
        if self.radius_nm <= 0 or self.step_nm <= 0 or abs(self.strength) > 100:
            raise ValueError("Contact requires positive geometry and |J| ≤ 100")

    def prepare(self, r_nm: Any, xp: Any) -> Any:
        return sphere_contact_score(r_nm, self.radius_nm, self.step_nm, xp)

    def pair(self, prepared: Any, target: Any, source: Any) -> Any:
        if self.strength == 0:
            return 1.0
        contact = prepared[target] * prepared[source]
        if self.strength < 0:
            return (1 - contact) + exp(self.strength) * contact
        return 1.0 + expm1(self.strength) * contact


def sphere_contact_score(r, radius, step, xp):
    """The same 26-neighbor score on scalar or batched shell geometry."""
    score = xp.zeros_like(r)
    divisor = xp.where(r > 0, r, 1)
    for shell, count in enumerate((96, 48, 8), 1):
        distance = step * sqrt(shell)
        fraction = ((radius - r + distance) * (radius + r - distance)) / (4 * divisor * distance)
        overlap = xp.where(r + distance <= radius, 1.0,
                           xp.where(xp.abs(r - distance) >= radius,
                                    0.0, xp.clip(fraction, 0, 1)))
        score += count * overlap
    return score / 152


@dataclass(frozen=True)
class AxialBond:
    """Energy +strength exp(-(r_mid-center)^2/(2 width^2)) P2."""

    center_nm: float
    width_nm: float
    strength: float
    angular = True
    reciprocal = True

    def __post_init__(self):
        if (not all(isfinite(x) for x in (self.center_nm, self.width_nm, self.strength))
                or self.width_nm <= 0 or self.center_nm < 0 or abs(self.strength) > 100):
            raise ValueError("Invalid axial bond parameters")

    def prepare(self, r_nm: Any, xp: Any) -> None:
        return None

    def pair(self, prepared: Any, target: Any, source: Any) -> float:
        return 1.0

    def angle(self, midpoint_nm: Any, p2: Any, xp: Any) -> Any:
        envelope = xp.exp(-0.5 * ((midpoint_nm - self.center_nm) / self.width_nm)**2)
        return xp.exp(-self.strength * envelope * p2)
