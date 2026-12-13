"""Spherical shorthand and the radial-morph/1 exchange owner."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import erfc

from .backend import get_backend
from .batch import BatchOptions, BatchProfile, Profiler, batch_key, retained_bytes, solve_shells, workspace_bytes
from .midpoint import plan_midpoint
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
        SphereContact(self.radius_nm, self.contact_step_nm, self.train_J)
        if not isinstance(self.angle_order, int) or self.angle_order < 1:
            raise ValueError("angle_order must be a positive integer")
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


def _serial_storage(case, problem, options, retain_histories):
    cells = problem.grid.cells
    n = case.nsites
    angular_tile = min(4096, cells * (cells + 1)//2) * case.angle_order * 8
    workspace = 12*8*cells*cells + 14*8*angular_tile + 4*8*n*cells + 32*cells*options.history
    retained = (8*cells*cells + 32*n*cells + 56*cells) if retain_histories else 24*cells
    return workspace, retained


def _plan(cases, problems, groups, serial, batch_options, retain_histories, reserve, budget=None):
    options = problems[0].options
    serial_sizes = [_serial_storage(cases[i], problems[i], options, retain_histories) for i in serial]
    serial_work = max((w for w, _ in serial_sizes), default=0)
    keep = sum(v for _, v in serial_sizes)
    output = sum(16*(9*len(c.midpoint_offsets_nm) + 4) for c in cases)
    for key, indexes in groups.items():
        keep += retained_bytes(key, len(indexes), retain_histories, options.history)
        keep += 8*(options.max_updates+1)*len(indexes)
        if retain_histories:
            keep += 16*key[0]**2  # Shared Gaussian and contact transfer views.
    fixed = keep + output + reserve
    widths = {}
    workspace = serial_work
    for key, indexes in groups.items():
        # The sweep reaches near-full throughput at this width while using
        # less memory than one launch over the whole 1,600-case campaign.
        well_sized = min(len(indexes), batch_options.tile_cases or 512, 65535)
        if budget is not None:
            base = workspace_bytes(key, 0)
            increment = workspace_bytes(key, 1) - base
            well_sized = min(well_sized, max(1, (budget-fixed-base)//increment))
        workspace = max(workspace, workspace_bytes(key, well_sized))
        widths[key] = well_sized
    plan = MemoryPlan(workspace, keep, output, reserve)
    if budget is not None and plan.estimated_bytes > budget:
        raise MemoryError(f"Estimated array storage with reserve is {plan.estimated_bytes} bytes")
    midpoints = {}
    for key, indexes in groups.items():
        pressure_bytes = workspace_bytes(key, widths[key])
        available = None if budget is None else max(0, budget-fixed-pressure_bytes)
        if batch_options.midpoint == "reference":
            available = 0
        midpoint = plan_midpoint(key, [cases[i] for i in indexes], [problems[i] for i in indexes],
                                 widths[key], available)
        workspace = max(workspace, pressure_bytes+midpoint.workspace_bytes)
        midpoints[key] = midpoint
    return replace(plan, workspace_bytes=workspace), widths, midpoints


def _group_cases(cases, problems, batched):
    groups = defaultdict(list)
    serial = []
    for i, (case, problem) in enumerate(zip(cases, problems, strict=True)):
        key = batch_key(case, problem) if batched else None
        if key is None:
            serial.append(i)
        else:
            groups[key].append(i)
    return groups, serial


def plan_memory(cases: Sequence[SphereCase], *, options: SolverOptions | None = None,
                retain_histories: bool = True, reserve_bytes: int = 0,
                batch_options: BatchOptions | None = None) -> MemoryPlan:
    """Estimate array storage. Pass batch options for a CUDA tile estimate."""
    if not cases or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError("Supply at least one case and a nonnegative byte reserve")
    options = options or SolverOptions()
    batch_options = batch_options or BatchOptions(mode="serial")
    problems = [case.to_problem(options) for case in cases]
    groups, serial = _group_cases(cases, problems, batch_options.mode != "serial")
    return _plan(cases, problems, groups, serial, batch_options, retain_histories, reserve_bytes)[0]


@dataclass
class SolvedBatch:
    cases: tuple[CaseResult, ...]
    _payloads: tuple[dict, ...]
    event: Any = None
    memory_plan: MemoryPlan | None = None
    batch_profile: BatchProfile | None = None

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
               memory_budget_bytes: int | None = None, reserve_bytes: int = 0,
               batch_options: BatchOptions | None = None) -> SolvedBatch:
    """Solve the free-ended, complementary erfc sphere shorthand."""
    ns = get_backend(backend, precision, stream)
    xp = ns.xp
    inputs = tuple(row if isinstance(row, SphereCase) else SphereCase(**row) for row in cases)
    if not inputs or len({c.case_id for c in inputs}) != len(inputs):
        raise ValueError("Supply at least one case with unique case IDs")
    options = options or replace(SolverOptions(), mixing="krylov" if xp is np else "anderson")
    config = batch_options or BatchOptions()
    if config.mode == "batched" and xp is np:
        raise ValueError("Batched shell execution requires CuPy")
    if options.mixing == "krylov" and xp is not np:
        raise ValueError("Krylov pressure mixing is supported for NumPy imposed-density cases")
    if not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a nonnegative integer")
    if memory_budget_bytes is not None and (not isinstance(memory_budget_bytes, int) or memory_budget_bytes <= 0):
        raise ValueError("memory_budget_bytes must be a positive integer")
    problems = [case.to_problem(options) for case in inputs]
    batched_groups, serial = _group_cases(inputs, problems, xp is not np and config.mode != "serial")
    if config.mode == "batched" and serial:
        ids = ", ".join(inputs[i].case_id for i in serial)
        raise ValueError(f"Cases outside the batched legacy shell stencil: {ids}")
    budget = memory_budget_bytes
    if batched_groups:
        free = xp.cuda.runtime.memGetInfo()[0]
        budget = min(budget, free) if budget is not None else free * 3 // 4
    plan, widths, midpoints = _plan(inputs, problems, batched_groups, serial, config, retain_histories,
                                    reserve_bytes, budget)
    profiler = Profiler(ns, config.profile and bool(batched_groups))
    results: list[CaseResult | None] = [None] * len(inputs)
    warm = [None if not warm_starts else warm_starts.get(case.case_id) for case in inputs]
    for case, problem, previous in zip(inputs, problems, warm, strict=True):
        if previous is None:
            continue
        if (previous.problem.grid != problem.grid or previous.problem.imposed != problem.imposed
                or previous.problem.chains != problem.chains):
            raise ValueError(f"Incompatible warm state for {case.case_id}")
        initial = previous.fields_kbt
        if (not isinstance(initial, xp.ndarray) or initial.dtype != xp.float64
                or initial.shape != (len(problem.species), problem.grid.cells)
                or (xp is not np and initial.device.id != xp.cuda.runtime.getDevice())):
            raise ValueError(f"Incompatible warm fields for {case.case_id}")
        stationary = previous.stationary_log_weight
        if stationary is not None and (not isinstance(stationary, xp.ndarray)
                or (xp is not np and stationary.device.id != initial.device.id)):
            raise ValueError(f"Incompatible stationary initialization for {case.case_id}")
    groups = defaultdict(list)
    with ns.context():
        for key, indexes in batched_groups.items():
            solved = solve_shells(ns, key, [inputs[i] for i in indexes], [problems[i] for i in indexes],
                                  [warm[i] for i in indexes], widths[key], config, retain_histories, profiler,
                                  midpoints[key])
            for i, row in zip(indexes, solved, strict=True):
                results[i] = CaseResult(inputs[i], *row)
        for i in serial:
            case, problem, previous = inputs[i], problems[i], warm[i]
            contact = SphereContact(case.radius_nm, case.contact_step_nm, case.train_J)
            initial = None if previous is None else previous.fields_kbt
            prior = None if previous is None else previous.stationary_log_weight
            state = _solve(problem, ns, contact, None, initial, case.angle_order, prior)
            row = CaseResult(case, state)
            if state.status == "converged":
                offsets = xp.asarray(case.midpoint_offsets_nm)
                row.r_nm = offsets + case.radius_nm
                row.phi = case.profile(offsets, ns.special.erfc)
                row.moments = _moments(state, ns, row.r_nm, case.midpoint_step_nm)
            if not retain_histories:
                row.solution = replace(state, chains=())
            results[i] = row
            del state
        for row in results:
            if row.solution.status == "converged":
                groups[(tuple(row.case.material_ids), len(row.r_nm))].append(row)

        payloads = []
        for (materials, _), rows in groups.items():
            def both(channel):
                polymer = xp.stack(tuple(channel))
                return xp.stack((polymer, xp.zeros_like(polymer)), axis=1)

            count = len(rows)
            core = xp.tile(xp.asarray((0., 1.)), (count, 1))
            phi = xp.stack([r.phi for r in rows])
            payloads.append({
                "schema": "radial-morph/1", "case_ids": tuple(r.case.case_id for r in rows),
                "material_ids": materials, "density_mode": "volume_fraction",
                "r_nm": xp.stack([r.r_nm for r in rows]), "core_phi": core,
                "exterior_phi": xp.ascontiguousarray(core[:, ::-1]),
                "phi": xp.stack((phi, 1-phi), axis=1),
                "M": both(r.moments.M[0] for r in rows),
                "Grr": both(r.moments.Grr[0] for r in rows),
                "Qrr": both(r.moments.Qrr[0] for r in rows),
            })
        event = None if xp is np else ns.stream.record()
    return SolvedBatch(tuple(results), tuple(payloads), event, plan, profiler.finish())
