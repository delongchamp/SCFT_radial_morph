"""Physical inputs expressed as serializable dataclasses."""
from dataclasses import asdict, dataclass, field
from math import isfinite, sqrt
from typing import Literal

import numpy as np


def positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class RadialGrid:
    dr_nm: float
    cells: int
    inner_nm: float = 0.0
    boundary: Literal["closed", "open", "bulk", "legacy_shell"] = "closed"
    cutoff_sigma: float = 7.6

    def __post_init__(self):
        positive(self.dr_nm, "dr_nm")
        positive(self.cutoff_sigma, "cutoff_sigma")
        if not isinstance(self.cells, int) or self.cells < 1:
            raise ValueError("cells must be a positive integer")
        if not isfinite(self.inner_nm) or self.inner_nm < 0:
            raise ValueError("inner_nm must be finite and nonnegative")
        if self.boundary not in ("closed", "open", "bulk", "legacy_shell"):
            raise ValueError(f"Unknown radial boundary {self.boundary}")
        if self.boundary == "legacy_shell" and self.inner_nm == 0:
            raise ValueError("The legacy shell kernel excludes the regular center")

    @property
    def r_nm(self) -> np.ndarray:
        return self.inner_nm + (np.arange(self.cells) + 0.5) * self.dr_nm

    @property
    def volumes_nm3(self) -> np.ndarray:
        return 4 * np.pi * self.r_nm**2 * self.dr_nm


@dataclass(frozen=True)
class Species:
    name: str
    volume_nm3: float = 1.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Species requires a nonempty name")
        positive(self.volume_nm3, "volume_nm3")


@dataclass(frozen=True)
class Block:
    species: str
    sites: int

    def __post_init__(self):
        if not isinstance(self.sites, int) or self.sites < 1:
            raise ValueError("A block must contain at least one site")


@dataclass(frozen=True)
class Chain:
    blocks: tuple[Block, ...]
    link_rms_nm: float | tuple[float, ...]
    count: float | None = None
    activity: float | None = None
    left_end: tuple[float, ...] | None = None
    right_end: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.blocks:
            raise ValueError("A chain needs at least one block")
        if len(self.links_nm) != len(self.sites) - 1:
            raise ValueError("Explicit link schedule must have Nsites - 1 entries")
        if isinstance(self.link_rms_nm, (int, float)):
            positive(self.link_rms_nm, "link_rms_nm")
        for length in self.links_nm:
            positive(length, "link_rms_nm")
        if self.count is not None and self.activity is not None:
            raise ValueError("Specify either molecular count or activity")
        for value in (self.count, self.activity):
            if value is not None:
                positive(value, "Molecular count or activity")

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(block.species for block in self.blocks for _ in range(block.sites))

    @property
    def links_nm(self) -> tuple[float, ...]:
        if isinstance(self.link_rms_nm, (int, float)):
            return (float(self.link_rms_nm),) * (len(self.sites) - 1)
        return tuple(self.link_rms_nm)

    @property
    def sigma_nm(self) -> tuple[float, ...]:
        return tuple(length / sqrt(3) for length in self.links_nm)


@dataclass(frozen=True)
class Interaction:
    chi: tuple[tuple[float, ...], ...]
    compressibility_penalty: float
    reference_volume_nm3: float = 1.0

    def __post_init__(self):
        positive(self.reference_volume_nm3, "reference_volume_nm3")
        if not isfinite(self.compressibility_penalty) or self.compressibility_penalty < 0:
            raise ValueError("compressibility_penalty must be finite and nonnegative")
        matrix = np.asarray(self.chi, dtype=float)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T)):
            raise ValueError("chi must be a finite symmetric matrix")


@dataclass(frozen=True)
class ImposedDensity:
    target: tuple[float, ...]
    cutoff: float = 1e-10

    def __post_init__(self):
        values = np.asarray(self.target, dtype=float)
        if (values.ndim != 1 or not np.isfinite(values).all()
                or ((values < 0) | (values > 1)).any()):
            raise ValueError("Imposed density must be a vector of fractions in [0, 1]")
        if not 0 <= self.cutoff < 1:
            raise ValueError("The density cutoff must be in [0, 1)")


@dataclass(frozen=True)
class SolverOptions:
    tolerance: float = 2e-9
    max_updates: int = 120
    mixing: Literal["anderson", "damped", "krylov"] = "anderson"
    damping: float = 0.8
    history: int = 5
    check_every: int = 5

    def __post_init__(self):
        positive(self.tolerance, "tolerance")
        if self.mixing not in ("anderson", "damped", "krylov"):
            raise ValueError(f"Unknown mixing scheme {self.mixing}")
        if not 0 < self.damping <= 1 or not 1 <= self.history <= 20 or self.check_every < 1:
            raise ValueError("Invalid mixing options")
        if not isinstance(self.max_updates, int) or self.max_updates < 0:
            raise ValueError("max_updates must be a nonnegative integer")


@dataclass(frozen=True)
class Problem:
    grid: RadialGrid
    species: tuple[Species, ...]
    chains: tuple[Chain, ...]
    imposed: ImposedDensity | None = None
    interaction: Interaction | None = None
    site_energy_kbt: tuple[tuple[float, ...], ...] | None = None
    options: SolverOptions = field(default_factory=SolverOptions)

    def __post_init__(self):
        names = {species.name for species in self.species}
        if not self.species or len(names) != len(self.species) or not self.chains:
            raise ValueError("Unique species and at least one chain are required")
        for chain in self.chains:
            if not set(chain.sites) <= names:
                raise ValueError("Chain contains an undefined species")
            for end in (chain.left_end, chain.right_end):
                if end is not None:
                    values = np.asarray(end, dtype=float)
                    if (values.shape != (self.grid.cells,) or not np.isfinite(values).all()
                            or (values < 0).any() or not (values > 0).any()):
                        raise ValueError("End weights must match the mesh and have positive support")
        if self.imposed is not None:
            if (self.interaction is not None or len(self.species) != 1 or len(self.chains) != 1
                    or self.chains[0].count is not None or self.chains[0].activity is not None):
                raise ValueError("Imposed density requires one species and a single chain at unit activity")
            if len(self.imposed.target) != self.grid.cells:
                raise ValueError("Target density must match the radial mesh")
        elif self.interaction is None:
            raise ValueError("Provide imposed density or an interaction model")
        elif (len(self.interaction.chi) != len(self.species)
              or any(c.count is None and c.activity is None for c in self.chains)):
            raise ValueError("Interacting fluids require a chi row per species and a count or activity per chain")
        if self.site_energy_kbt is not None:
            energy = np.asarray(self.site_energy_kbt, dtype=float)
            if energy.shape != (len(self.species), self.grid.cells) or not np.isfinite(energy).all():
                raise ValueError("Site energy must be finite with shape [species, radial cells]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Problem":
        values = dict(data)
        values["grid"] = RadialGrid(**data["grid"])
        values["species"] = tuple(Species(**species) for species in data["species"])
        chains = []
        for raw in data["chains"]:
            chain = {**raw, "blocks": tuple(Block(**block) for block in raw["blocks"])}
            for key in ("link_rms_nm", "left_end", "right_end"):
                if isinstance(chain.get(key), list):
                    chain[key] = tuple(chain[key])
            chains.append(Chain(**chain))
        values["chains"] = tuple(chains)
        if data.get("imposed") is not None:
            values["imposed"] = ImposedDensity(**{**data["imposed"], "target": tuple(data["imposed"]["target"])})
        if data.get("interaction") is not None:
            chi = tuple(tuple(row) for row in data["interaction"]["chi"])
            values["interaction"] = Interaction(**{**data["interaction"], "chi": chi})
        if data.get("site_energy_kbt") is not None:
            values["site_energy_kbt"] = tuple(tuple(row) for row in data["site_energy_kbt"])
        if data.get("options") is not None:
            values["options"] = SolverOptions(**data["options"])
        return cls(**values)
