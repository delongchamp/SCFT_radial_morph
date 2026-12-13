"""Spherical shorthand and the radial-morph/1 exchange owner."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import erfc

from .backend import get_backend
from .observables import Moments, _moments
from .physics import SphereContact
from .problem import Block, Chain, ImposedDensity, Problem, RadialGrid, SolverOptions, Species, positive
from .solver import Solution, _solve


@dataclass(frozen=True)
class SphereCase:
    case_id: str
    radius_nm: float
    erfc_width_nm: float
    link_rms_nm: float
    dr_nm: float
    first_midpoint_nm: float
    last_midpoint_nm: float
    site_count: int | None = None
    link_count: int | None = None
    Mn_g_mol: float | None = None
    kuhn_mass_g_mol: float | None = None
    train_J: float = 0
    contact_step_nm: float = 0.4
    reporter_cut_nm: float = 0.8
    exterior_extent_nm: float = 24
    midpoint_step_nm: float = 0.05
    material_ids: tuple[str, str] = ("PS", "SiO2")
    boundary: str = "legacy_shell"
    angle_order: int = 8

    def __post_init__(self):
        for name in ("radius_nm", "erfc_width_nm", "link_rms_nm", "dr_nm",
                     "contact_step_nm", "exterior_extent_nm", "midpoint_step_nm"):
            positive(getattr(self, name), name)
        if not isinstance(self.case_id, str) or not self.case_id:
            raise ValueError("case_id must be a nonempty string")
        if (len(self.material_ids) != 2 or len(set(self.material_ids)) != 2
                or any(not isinstance(x, str) or not x for x in self.material_ids)):
            raise ValueError("Supply two distinct material IDs")
        if not isfinite(self.reporter_cut_nm):
            raise ValueError("reporter_cut_nm must be finite")
        n = self.nsites
        if not isinstance(n, int) or n < 1:
            raise ValueError("site_count must be a positive integer")
        if self.link_count is not None and (not isinstance(self.link_count, int) or self.link_count != n - 1):
            raise ValueError("link_count must equal site_count minus one")
        if not all(isfinite(x) for x in (self.first_midpoint_nm, self.last_midpoint_nm)):
            raise ValueError("Midpoint endpoints must be finite")
        extent = (self.last_midpoint_nm - self.first_midpoint_nm) / self.midpoint_step_nm
        if (self.radius_nm + self.first_midpoint_nm < 0 or extent < 1
                or abs(extent - round(extent)) > 1e-8):
            raise ValueError("Midpoint endpoints must span a whole number of steps at nonnegative radii")
        if self.last_midpoint_nm >= self.exterior_extent_nm:
            raise ValueError("Midpoint window must end within the pressure domain")

    @property
    def nsites(self) -> int:
        if self.Mn_g_mol is not None or self.kuhn_mass_g_mol is not None:
            if (self.Mn_g_mol is None or self.kuhn_mass_g_mol is None
                    or self.site_count is not None or self.link_count is not None):
                raise ValueError("Specify Mn and Kuhn mass together, separately from explicit site or link counts")
            positive(self.Mn_g_mol, "Mn_g_mol")
            positive(self.kuhn_mass_g_mol, "kuhn_mass_g_mol")
            return round(self.Mn_g_mol / self.kuhn_mass_g_mol) + 1
        if self.site_count is not None:
            return self.site_count
        if self.link_count is not None:
            return self.link_count + 1
        raise ValueError("Provide a chain length")

    @property
    def midpoint_offsets_nm(self) -> np.ndarray:
        steps = round((self.last_midpoint_nm - self.first_midpoint_nm) / self.midpoint_step_nm)
        return self.first_midpoint_nm + np.arange(steps + 1) * self.midpoint_step_nm

    def to_problem(self, options: SolverOptions) -> Problem:
        cutoff = 1e-10
        if self.boundary == "legacy_shell":
            interior = min(self.radius_nm, 6 * max(1., self.erfc_width_nm))
            lo = max(-round(interior / self.dr_nm),
                     int(np.ceil(-self.radius_nm / self.dr_nm)))
            hi = round(self.exterior_extent_nm / self.dr_nm)
            d = (np.arange(lo, hi) + 0.5) * self.dr_nm
            support = np.flatnonzero(self.profile(d) > cutoff)
            if not len(support):
                raise ValueError("No polymer sites on the pressure mesh")
            start = lo + int(support[0])
            grid = RadialGrid(self.dr_nm, hi - start, self.radius_nm + start * self.dr_nm, "legacy_shell")
        else:
            cells = int(np.ceil((self.radius_nm + self.exterior_extent_nm) / self.dr_nm))
            grid = RadialGrid(self.dr_nm, cells, boundary=self.boundary)
        ps = self.material_ids[0]
        return Problem(grid, (Species(ps),), (Chain((Block(ps, self.nsites),), self.link_rms_nm),),
                       imposed=ImposedDensity(tuple(self.profile(grid.r_nm - self.radius_nm)), cutoff),
                       options=options)

    def profile(self, distance_nm, special=erfc):
        return 0.5 * special(-distance_nm / self.erfc_width_nm)


@dataclass
class CaseResult:
    case: SphereCase
    solution: Solution
    r_nm: Any = None
    phi: Any = None
    moments: Moments | None = None


class SolveFailure(RuntimeError):
    """One or more pressure cases failed acceptance."""

    def __init__(self, cases):
        self.failures = {c.case.case_id: (c.solution.status, c.solution.residual) for c in cases}
        super().__init__(f"Pressure solve failed for {self.failures}")


@dataclass(frozen=True)
class MemoryPlan:
    workspace_bytes: int
    retained_bytes: int
    output_bytes: int
    reserve_bytes: int

    @property
    def estimated_bytes(self) -> int:
        return self.workspace_bytes + self.retained_bytes + self.output_bytes + self.reserve_bytes


def plan_memory(cases: Sequence[SphereCase], *, options: SolverOptions | None = None,
                retain_histories: bool = True, reserve_bytes: int = 0) -> MemoryPlan:
    """Estimate array storage for serial case tiles, excluding library contexts."""
    if not cases or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError("Supply at least one case and a nonnegative byte reserve")
    options = options or SolverOptions()
    largest = retained = outputs = 0
    for case in cases:
        cells = case.to_problem(options).grid.cells
        n = case.nsites
        angular_tile = min(4096, cells * (cells + 1)//2) * case.angle_order * 8
        # Multiple simultaneous quadrature and scatter arrays, dense field
        # preconditioning, contours, output channels and Anderson history.
        workspace = 12*8*cells*cells + 14*8*angular_tile + 4*8*n*cells + 32*cells*options.history
        largest = max(largest, workspace)
        retained += (8*cells*cells + 32*n*cells + 56*cells) if retain_histories else 24*cells
        outputs += 8 * (9*len(case.midpoint_offsets_nm) + 4) * 2
    return MemoryPlan(largest, retained, outputs, reserve_bytes)


@dataclass
class SolvedBatch:
    cases: tuple[CaseResult, ...]
    _payloads: tuple[dict, ...]
    event: Any = None
    memory_plan: MemoryPlan | None = None

    def to_radial_v1(self) -> dict:
        batches = self.radial_buckets()
        if len(batches) != 1:
            raise ValueError("Cases have unequal grids or material IDs. Use radial_buckets().")
        return batches[0]

    def radial_buckets(self) -> tuple[dict, ...]:
        failed = tuple(row for row in self.cases if row.solution.status != "converged")
        if failed:
            raise SolveFailure(failed)
        return self._payloads

    def wait_on(self, stream) -> None:
        """Queue a wait for this producer on a same-device consumer stream."""
        if self.event is None:
            raise ValueError("Only a CUDA producer has a completion event")
        device = self._payloads[0]["phi"].device.id if self._payloads else self.cases[0].solution.phi.device.id
        if stream.device_id not in (-1, device):
            raise ValueError("Consumer stream belongs to a different device")
        stream.wait_event(self.event)


def solve_many(cases: Sequence[Mapping[str, Any] | SphereCase], *, backend: str,
               precision: str, stream: Any = None, options: SolverOptions | None = None,
               warm_starts: Mapping[str, Solution] | None = None, retain_histories: bool = True,
               memory_budget_bytes: int | None = None, reserve_bytes: int = 0) -> SolvedBatch:
    """Solve the free-ended, complementary erfc sphere shorthand."""
    ns = get_backend(backend, precision, stream)
    xp = ns.xp
    inputs = tuple(row if isinstance(row, SphereCase) else SphereCase(**row) for row in cases)
    if not inputs or len({c.case_id for c in inputs}) != len(inputs):
        raise ValueError("Supply at least one case with unique case IDs")
    options = options or replace(SolverOptions(), mixing="krylov" if xp is np else "anderson")
    plan = plan_memory(inputs, options=options, retain_histories=retain_histories, reserve_bytes=reserve_bytes)
    if memory_budget_bytes is not None:
        if not isinstance(memory_budget_bytes, int) or memory_budget_bytes <= 0:
            raise ValueError("memory_budget_bytes must be a positive integer")
        if plan.estimated_bytes > memory_budget_bytes:
            raise MemoryError(f"Estimated array storage with reserve is {plan.estimated_bytes} bytes")
    results = []
    groups = defaultdict(list)
    with ns.context():
        for case in inputs:
            problem = case.to_problem(options)
            contact = SphereContact(case.radius_nm, case.contact_step_nm, case.train_J)
            initial = prior_stationary = None
            if warm_starts and case.case_id in warm_starts:
                previous = warm_starts[case.case_id]
                if (previous.problem.grid != problem.grid or previous.problem.imposed != problem.imposed
                        or previous.problem.chains != problem.chains):
                    raise ValueError(f"Incompatible warm state for {case.case_id}")
                initial = previous.fields_kbt
                prior_stationary = previous.stationary_log_weight
            state = _solve(problem, ns, contact, None, initial, case.angle_order, prior_stationary)
            row = CaseResult(case, state)
            results.append(row)
            if state.status == "converged":
                offsets = xp.asarray(case.midpoint_offsets_nm)
                row.r_nm = offsets + case.radius_nm
                row.phi = case.profile(offsets, ns.special.erfc)
                row.moments = _moments(state, ns, row.r_nm, case.midpoint_step_nm)
                groups[(tuple(case.material_ids), len(offsets))].append(row)
            if not retain_histories:
                row.solution = replace(state, chains=())
            del state

        payloads = []
        for (materials, _), rows in groups.items():
            def both(channel):
                return xp.stack([xp.stack((value, xp.zeros_like(value))) for value in channel])

            count = len(rows)
            core = xp.tile(xp.asarray((0., 1.)), (count, 1))
            payloads.append({
                "schema": "radial-morph/1", "case_ids": tuple(r.case.case_id for r in rows),
                "material_ids": materials, "density_mode": "volume_fraction",
                "r_nm": xp.stack([r.r_nm for r in rows]), "core_phi": core,
                "exterior_phi": xp.ascontiguousarray(core[:, ::-1]),
                "phi": xp.stack([xp.stack((r.phi, 1-r.phi)) for r in rows]),
                "M": both(r.moments.M[0] for r in rows),
                "Grr": both(r.moments.Grr[0] for r in rows),
                "Qrr": both(r.moments.Qrr[0] for r in rows),
            })
        event = None if xp is np else ns.stream.record()
    return SolvedBatch(tuple(results), tuple(payloads), event, plan)
