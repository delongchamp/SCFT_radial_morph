"""Inverse pressure and finite-compressibility mean-field iteration."""
from dataclasses import dataclass
from math import log as host_log
from typing import Any

import numpy as np
from scipy.optimize import NoConvergence, newton_krylov
from scipy.sparse.linalg import LinearOperator

from .backend import Backend, get_backend
from .contour import History, propagate
from .physics import Bond, DensityField, SiteField
from .problem import Problem, SolverOptions
from .transfer import Transfer, make_transfer


@dataclass
class ChainState:
    weights: Any
    transfers: tuple[Transfer, ...]
    ends: tuple[Any, Any]
    history: History
    species_indices: tuple[int, ...]
    chain_number: Any


@dataclass
class Solution:
    problem: Problem
    fields_kbt: Any
    phi: Any
    chains: tuple[ChainState, ...]
    status: str
    residual: float
    max_absolute: float
    weighted_rms: float
    residual_history: tuple[tuple[int, float], ...]
    host_checks: int
    stationary_log_weight: Any = None


def _mix(xp, initial, residual, precondition, options, monitor):
    """Regularized type-II Anderson updates with a best-iterate fallback."""
    values: list[Any] = []
    steps: list[Any] = []
    checks = []
    best, best_error = initial, float("inf")
    current = initial
    for i in range(options.max_updates + 1):
        error = residual(current)
        if i % options.check_every == 0 or i == options.max_updates:
            maximum = monitor(error)
            checks.append((i, maximum))
            if not np.isfinite(maximum):
                return best, "nonfinite", tuple(checks)
            if maximum < best_error:
                best, best_error = current, maximum
            if maximum <= options.tolerance:
                return current, "converged", tuple(checks)
        if i == options.max_updates:
            break
        step = precondition(error)
        proposal = current - options.damping * step
        if options.mixing == "anderson":
            if values:
                dx = xp.stack([b - a for a, b in zip(values, [*values[1:], current])])
                df = xp.stack([b - a for a, b in zip(steps, [*steps[1:], step])])
                flat = df.reshape(len(df), -1)
                gram = flat @ flat.T
                regularization = xp.maximum(xp.trace(gram) * 1e-12, 1e-28)
                coefficients = xp.linalg.solve(gram + regularization * xp.eye(len(df)), flat @ step.ravel())
                correction = coefficients @ (dx - options.damping * df).reshape(len(df), -1)
                proposal -= correction.reshape(current.shape)
            values = [*values, current][-options.history:]
            steps = [*steps, step][-options.history:]
        # Protect trial site weights while preserving the local fixed point.
        current = current + xp.clip(proposal - current, -3.0, 3.0)
    return best, "max_updates", tuple(checks)


def solve_problem(problem: Problem, *, backend: str = "numpy", precision: str = "float64",
                  stream: Any = None, bond: Bond | None = None, site_field: SiteField | None = None,
                  density_field: DensityField | None = None, initial_fields_kbt: Any = None,
                  angle_order: int = 8) -> Solution:
    """Solve one physical problem. A returned status gates downstream export."""
    ns = get_backend(backend, precision, stream)
    if density_field is not None and problem.imposed is not None:
        raise ValueError("A density-dependent field requires an interacting fluid")
    with ns.context():
        return _solve(problem, ns, bond, site_field, initial_fields_kbt, angle_order,
                      density_field=density_field)


def _solve(problem: Problem, ns: Backend, bond, site_field, initial, angle_order=8,
           prior_stationary=None, density_field=None):
    xp = ns.xp
    options = problem.options
    if options.mixing == "krylov" and (xp is not np or problem.imposed is None):
        raise ValueError("Krylov pressure mixing is supported for NumPy imposed-density cases")
    if not isinstance(angle_order, int) or angle_order < 1:
        raise ValueError("angle_order must be a positive integer")
    grid = problem.grid
    radii = xp.asarray(grid.r_nm)
    volume = xp.asarray(grid.volumes_nm3)
    names = tuple(s.name for s in problem.species)
    segment_volume = xp.asarray([s.volume_nm3 for s in problem.species])
    shape = len(names), grid.cells
    external = xp.zeros(shape) if problem.site_energy_kbt is None else xp.asarray(problem.site_energy_kbt, dtype=float)
    if site_field is not None:
        added = site_field.energy(radii, names, xp)
        if added.shape != shape:
            raise ValueError("Plugin site energy must have shape [species, radius]")
        external = external + added
    transfers: dict[float, Transfer] = {}
    schedules = []
    for chain in problem.chains:
        sigmas = chain.sigma_nm
        for sigma in dict.fromkeys(sigmas):
            if sigma not in transfers:
                transfers[sigma] = make_transfer(grid, sigma, ns, bond, angle_order)
        indices = tuple(names.index(label) for label in chain.sites)
        ends = tuple(xp.ones_like(radii) if end is None else xp.asarray(end, dtype=float)
                     for end in (chain.left_end, chain.right_end))
        operators = tuple(transfers[sigma] for sigma in sigmas)
        reciprocal = (indices == indices[::-1] and sigmas == sigmas[::-1]
                      and chain.left_end is None and chain.right_end is None
                      and (bond is None or getattr(bond, "reciprocal", False)))
        schedules.append((chain, indices, xp.asarray(indices), operators, ends, reciprocal))
    if initial is not None:
        if not isinstance(initial, xp.ndarray) or initial.shape != shape or initial.dtype != xp.float64:
            raise ValueError("Initial fields must be a float64 array in the selected namespace and mesh")
        if xp is not np and initial.device.id != radii.device.id:
            raise ValueError("Initial fields are on a different CUDA device")
    active = None
    if problem.imposed is not None:
        target_cpu = np.asarray(problem.imposed.target)
        active_cpu = target_cpu > problem.imposed.cutoff
        if not active_cpu.any():
            raise ValueError("Imposed density has empty active support")
        active = xp.asarray(active_cpu)
        active_indices = xp.asarray(np.flatnonzero(active_cpu))
        target = xp.asarray(target_cpu)
        nt = len(schedules[0][1])

    def evaluate(fields):
        phi = xp.zeros(shape)
        states = []
        for chain, indices, device_indices, ops, ends, reciprocal in schedules:
            weight = xp.exp(xp.clip(-fields[device_indices], -240, 240))
            if active is not None:
                weight *= active
            history = propagate(xp, weight, ops, volume, ends, reciprocal=reciprocal)
            if active is not None:
                number = xp.exp(history.log_partition) / (len(indices) * segment_volume[0])
            elif chain.count is not None:
                number = chain.count
            else:
                number = chain.activity * xp.exp(history.log_partition)
            # Sum chain site marginals by species on the selected device.
            for k in sorted(set(indices)):
                mask = device_indices == k
                phi[k] += segment_volume[k] * number * xp.sum(history.site_profiles * mask[:, None], axis=0)
            states.append(ChainState(weight, ops, ends, history, indices, number))
        return phi, tuple(states)

    stationary = None
    if active is not None:
        def fields(logw):
            f = external.copy()
            f[0, active_indices] = -logw
            return f

        _, _, _, op, ends, reciprocal = schedules[0]
        t = target[active_indices]
        log_target = xp.log(t)

        def residual(logw):
            weight = xp.zeros(grid.cells)
            bounded = xp.clip(logw, -240, 240)
            weight[active_indices] = xp.exp(bounded)
            weights = xp.broadcast_to(weight, (nt, grid.cells))
            h = propagate(xp, weights, op, volume, ends, reciprocal=reciprocal, compute_sites=False)
            f, b = h.forward[:, active_indices], h.backward[:, active_indices]
            both = (f > 0) & (b > 0)
            product_log = xp.log(xp.where(f > 0, f, 1)) + xp.log(xp.where(b > 0, b, 1))
            cuts = xp.where(both, product_log + (h.forward_log + h.backward_log)[:, None], -xp.inf)
            return ns.special.logsumexp(cuts, axis=0) - bounded - host_log(nt) - log_target
        if op and all(x is op[0] for x in op) and schedules[0][-1]:
            kernel = op[0].matrix[active_indices[:, None], active_indices[None, :]]
            v = xp.sqrt(t)
            for _ in range(64):
                v = xp.sqrt(v * t / (kernel @ v))
            initial_logw = xp.log(v**2 / t)
            identity = xp.eye(len(t), dtype=xp.float64)
            markov = kernel * (v[None, :] / (kernel @ v)[:, None])
            matrix = xp.linalg.solve(identity + markov, identity - markov) + identity / nt
            precondition = lambda x: matrix @ x
        else:
            initial_logw = xp.log(t) / nt
            precondition = lambda x: x / nt
        stationary = initial_logw
        if initial is not None:
            proposed = -(initial + external)[0, active_indices]
            candidates = [initial_logw, proposed]
            if prior_stationary is not None and prior_stationary.shape == stationary.shape:
                candidates.append(proposed + stationary - prior_stationary)
            errors = xp.stack([xp.max(xp.abs(residual(weight))) for weight in candidates])
            choice = xp.argmin(xp.where(xp.isfinite(errors), errors, xp.inf))
            initial_logw = xp.stack(candidates)[choice]
        if options.mixing == "krylov" and options.max_updates:
            log: list[tuple[int, float]] = []
            best = initial_logw.copy()
            best_error = float("inf")
            calls = 0

            def record(x, r):
                nonlocal best, best_error, calls
                norm = float(np.max(np.abs(r)))
                log.append((calls, norm))
                calls += 1
                if norm < best_error:
                    best, best_error = x.copy(), norm

            record(initial_logw, residual(initial_logw))
            if best_error <= options.tolerance:
                logw, status = best, "converged"
            else:
                try:
                    logw = newton_krylov(residual, initial_logw, f_tol=options.tolerance,
                                         rdiff=3e-9, maxiter=options.max_updates, callback=record,
                                         inner_M=LinearOperator((len(t), len(t)), matvec=precondition))
                    status = "converged"
                except (NoConvergence, ValueError, FloatingPointError):
                    logw, status = best, "max_updates"
            records = tuple(log)
        else:
            logw, status, records = _mix(xp, initial_logw, residual, precondition, options,
                                         lambda r: float(xp.max(xp.abs(r))))
        final = fields(logw)
        saved_fields = final - external
        phi, state = evaluate(final)
        delta = phi[0] - target
        active_error = xp.max(xp.abs(phi[0, active_indices] / target[active_indices] - 1))
    else:
        interaction = problem.interaction
        chi = xp.asarray(interaction.chi, dtype=float)
        gradient_units = segment_volume[:, None] / interaction.reference_volume_nm3

        def residual(fields):
            phi, _ = evaluate(fields + external)
            mean = gradient_units * (chi @ phi + interaction.compressibility_penalty * (phi.sum(0) - 1))
            if density_field is not None:
                added = density_field.energy(phi, radii, names, xp)
                if added.shape != shape:
                    raise ValueError("Plugin density energy must have shape [species, radius]")
                mean += added
            return fields - mean

        if initial is None:
            initial = xp.zeros(shape)
        saved_fields, status, records = _mix(xp, initial, residual, lambda x: x, options,
                                             lambda r: float(xp.max(xp.abs(r))))
        phi, state = evaluate(saved_fields + external)
        delta = residual(saved_fields)
        active_error = xp.max(xp.abs(delta))
    metrics = xp.stack((active_error, xp.max(xp.abs(delta)),
                        xp.sqrt(xp.sum(delta**2 * volume) / (len(names) * volume.sum()))))
    # One final scalar-table download provides the health/status of the case.
    if xp is not np:
        metrics = metrics.get()
    norm, absolute, rms = map(float, metrics)
    if not np.isfinite(metrics).all():
        status = "nonfinite"
    return Solution(problem, saved_fields, phi, state, status, norm, absolute, rms, records,
                    len(records) + 1 if xp is not np else 0, stationary)
