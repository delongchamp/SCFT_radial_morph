import itertools
import json
from dataclasses import replace
from math import exp

import numpy as np
import pytest
from scipy.special import spherical_jn

from scft_radial_morph import (
    AxialBond, BatchOptions, Block, Chain, ImposedDensity, Interaction, Problem, RadialGrid,
    SolveFailure, SolverOptions, Species, SphereCase, SphereContact, contact_populations,
    load_restart, midpoint_moments, plan_memory, radial_tensor, save_restart, solve_many, solve_problem,
)
from scft_radial_morph.backend import get_backend
from scft_radial_morph.contour import propagate
from scft_radial_morph.transfer import gaussian_radial, make_transfer


def sphere(**changes):
    return replace(SphereCase("synthetic", 9.0, .5, 1.2, .15, -1.5, 4.5,
                              link_count=8, midpoint_step_nm=.15, exterior_extent_nm=12), **changes)


def test_gaussian_bulk_regular_center_and_second_moment():
    r = (np.arange(300) + .5) * .03
    sigma = .65
    k = gaussian_radial(np.array([[0.], [2.2]]), r[None, :], sigma)
    np.testing.assert_allclose(k.sum(1) * .03, 1, atol=1e-12)
    np.testing.assert_allclose(k @ (r**2 * .03), np.array([0, 2.2**2]) + 3*sigma**2, atol=1e-12)
    f = spherical_jn(0, .8*r)
    np.testing.assert_allclose(.03*(k @ f), spherical_jn(0, .8*np.array([0, 2.2])) * exp(-(.8*sigma)**2/2),
                               atol=1e-12)


def test_reciprocity_and_partition_at_two_unlike_links():
    ns = get_backend("numpy", "float64")
    grid = RadialGrid(.12, 80)
    a, b = (make_transfer(grid, s, ns) for s in (.5, .85))
    r, v = grid.r_nm, grid.volumes_nm3
    f, g = np.sin(r), np.cos(r)
    np.testing.assert_allclose(a.forward(np.ones_like(r)), 1, atol=1e-14)
    np.testing.assert_allclose((f*v) @ a.forward(g), (a.reverse(f)*v) @ g, atol=1e-12)
    w = np.stack((1-.1*f, 1-.2*g, .8+.1*f))
    ends = 1+.1*f, 1+.15*g
    h = propagate(np, w, (a, b), v, ends)
    np.testing.assert_allclose(h.site_profiles @ v, 1, atol=1e-12)
    for i, op in enumerate((a, b)):
        z = (op.forward(h.forward[i]) * h.backward[i+1]) @ v
        np.testing.assert_allclose(np.log(z) + h.forward_log[i] + h.backward_log[i+1], h.log_partition)
    h1 = propagate(np, w[:1], (), v, ends)
    np.testing.assert_allclose(np.exp(h1.log_partition), (w[0] * ends[0] * ends[1]) @ v)


def test_long_chain_rescaling():
    ns = get_backend("numpy", "float64")
    grid = RadialGrid(.2, 45)
    op = make_transfer(grid, .6, ns)
    weights = np.full((1544, grid.cells), .4)
    h = propagate(np, weights, (op,) * 1543, grid.volumes_nm3, (1, 1), reciprocal=True)
    np.testing.assert_allclose(h.log_partition, np.log(grid.volumes_nm3.sum()) + 1544*np.log(.4), atol=1e-9)
    np.testing.assert_allclose(h.site_profiles @ grid.volumes_nm3, 1., atol=5e-11)


def test_asymmetric_pair_adjoint_and_moment_mass():
    class Directed:
        angular = False

        def prepare(self, r_nm, xp):
            return r_nm

        def pair(self, r_nm, target, source):
            return np.exp(.04 * (r_nm[target] - r_nm[source]))

    grid = RadialGrid(.12, 75, boundary="open")
    volume = grid.volumes_nm3.sum()
    chain = Chain((Block("A", 1), Block("B", 1)), .9, count=volume / 2)
    problem = Problem(grid, (Species("A"), Species("B")), (chain,),
                      interaction=Interaction(((0., 0.), (0., 0.)), 0))
    state = solve_problem(problem, bond=Directed())
    h = state.chains[0].history
    np.testing.assert_allclose(h.site_profiles @ grid.volumes_nm3, 1)
    moments = midpoint_moments(state, grid.r_nm)
    np.testing.assert_allclose(moments.represented_mass + moments.discarded_mass, volume / 4, rtol=1e-10)
    np.testing.assert_allclose(moments.M[0], moments.M[1])


def test_contact_score_and_partition_derivative():
    ns = get_backend("numpy", "float64")
    grid = RadialGrid(.1, 66, boundary="open")
    r = grid.r_nm
    np.testing.assert_array_equal(SphereContact(2).prepare(np.array([0., 1., 3.]), np), [1, 1, 0])
    assert SphereContact(.1).prepare(np.array([0.]), np)[0] == 0
    neutral = make_transfer(grid, .52, ns)
    field = np.broadcast_to(np.exp(-.3*(r-2)**2), (4, len(r)))

    def solve(factor):
        transfer = make_transfer(grid, .52, ns, SphereContact(2., strength=factor))
        return propagate(np, field, (transfer,)*3, grid.volumes_nm3, (1, 1), reciprocal=True)

    factor = 1.3
    np.testing.assert_array_equal(neutral.matrix, make_transfer(grid, .52, ns, SphereContact(2.)).matrix)
    history = solve(factor)
    c = SphereContact(2.).prepare(r, np)
    derivative = np.exp(factor) * neutral.matrix * (c[:, None] * c[None, :])
    lhs = sum(((derivative @ history.forward[i]) * history.backward[i+1]) @ grid.volumes_nm3
              * np.exp(history.forward_log[i] + history.backward_log[i+1] - history.log_partition)
              for i in range(3))
    h = 1e-5
    rhs = (solve(factor+h).log_partition - solve(factor-h).log_partition) / (2*h)
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)


def test_restart_reporter_and_failure(tmp_path):
    inputs = sphere(train_J=2)
    owner = solve_many([inputs, replace(inputs, case_id="other", reporter_cut_nm=1.2)],
                       backend="numpy", precision="float64")
    payload = owner.to_radial_v1()
    np.testing.assert_array_equal(payload["Qrr"][0], payload["Qrr"][1])
    row = owner.cases[0]
    save_restart(tmp_path / "state.npz", row.solution)
    problem, fields = load_restart(tmp_path / "state.npz")
    assert problem.to_dict() == Problem.from_dict(json.loads(json.dumps(problem.to_dict()))).to_dict()
    restarted = solve_problem(problem, initial_fields_kbt=fields, bond=SphereContact(9., strength=2))
    np.testing.assert_allclose(restarted.phi, row.solution.phi, atol=1e-9)
    failed = solve_many([inputs], backend="numpy", precision="float64", options=SolverOptions(max_updates=0))
    with pytest.raises(SolveFailure, match="synthetic"):
        failed.to_radial_v1()


def test_imposed_pressure_cancels_external_site_energy():
    class Wall:
        def energy(self, radius, species, xp):
            return -0.7 * xp.exp(-((radius - 9) / .8)**2)[None, :]

    problem = sphere().to_problem(SolverOptions(mixing="krylov"))
    a = solve_problem(problem)
    b = solve_problem(problem, site_field=Wall())
    assert a.status == b.status == "converged"
    np.testing.assert_allclose(a.phi, b.phi, atol=1e-11)
    mask = np.array(problem.imposed.target) > problem.imposed.cutoff
    np.testing.assert_allclose((b.fields_kbt-a.fields_kbt)[0, mask],
                               -Wall().energy(problem.grid.r_nm, ("PS",), np)[0, mask], atol=1e-11)


def test_axial_bond_changes_signed_order():
    grid = RadialGrid(.12, 65)
    n = grid.volumes_nm3.sum()/2
    chain = Chain((Block("A", 2),), 1., count=n)
    problem = Problem(grid, (Species("A"),), (chain,), interaction=Interaction(((0.,),), 0.))
    x = solve_problem(problem)
    y = solve_problem(problem, bond=AxialBond(3, .9, 1.2))
    select = np.abs(grid.r_nm - 3) < .4
    assert midpoint_moments(y, grid.r_nm).Qrr[0, select].mean() < midpoint_moments(x, grid.r_nm).Qrr[0, select].mean() - .1
    m = midpoint_moments(y, grid.r_nm)
    np.testing.assert_allclose(m.represented_mass + m.discarded_mass, n, rtol=1e-10)


def test_population_count_against_full_enumeration():
    grid = RadialGrid(.4, 7)
    problem = Problem(grid, (Species("A"),), (Chain((Block("A", 4),), .7),),
                      imposed=ImposedDensity(tuple(np.full(grid.cells, .9))))
    result = solve_problem(problem)
    assert result.status == "converged"
    for cut in (0., 1., 100.):
        pop = contact_populations(result, cut_radius_nm=cut, centers_nm=grid.r_nm)
        state = result.chains[0]
        transfer = state.transfers[0].matrix
        di = grid.r_nm < cut
        counts = np.zeros((3, 4))
        for path in itertools.product(range(grid.cells), repeat=4):
            w = grid.volumes_nm3[path[-1]] * np.prod(state.weights[np.arange(4), path])
            for a, b in zip(path, path[1:]):
                w *= transfer[b, a]
            runs = [(flag, sum(1 for _ in group)) for flag, group in itertools.groupby(di[list(path)])]
            for i, (flag, length) in enumerate(runs):
                if flag:
                    counts[0, length-1] += w
                elif len(runs) > 1:
                    counts[2 if i in (0, len(runs)-1) else 1, length-1] += w
        np.testing.assert_allclose(pop.run_counts, counts / np.exp(state.history.log_partition), atol=2e-13)
        assert pop.statistics["site_closure"] < 1e-12
        assert pop.statistics["link_closure"] < 1e-12
        moments = midpoint_moments(result, grid.r_nm)
        np.testing.assert_allclose(pop.link_moments.Grr.sum(axis=0), moments.Grr[0], atol=1e-12)


def test_radial_tensor_trace_and_rotations():
    rng = np.random.default_rng(151)
    u = rng.normal(size=(9, 3))
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q = rng.uniform(-.5, 1, len(u))
    t = radial_tensor(u, q)
    rotated = radial_tensor(u @ matrix.T, q)
    np.testing.assert_allclose(rotated, matrix @ t @ matrix.T, atol=2e-15)
    np.testing.assert_allclose(np.trace(t, axis1=-2, axis2=-1), 0, atol=2e-15)
    np.testing.assert_array_equal(radial_tensor(np.zeros(3), .4), np.zeros((3, 3)))


@pytest.mark.cuda
def test_cuda_stream_batch_order_and_lifetime():
    import os
    if os.environ.get("SCFT_TEST_CUDA") != "1":
        pytest.skip("Set SCFT_TEST_CUDA=1 to run CUDA tests")
    cp = pytest.importorskip("cupy")
    a, b = sphere(), sphere(case_id="b", radius_nm=12., train_J=6)
    producer = cp.cuda.Stream(non_blocking=True)
    consumer = cp.cuda.Stream(non_blocking=True)
    owner = solve_many([b, a], backend="cupy", precision="float64", stream=producer)
    owner.wait_on(consumer)
    gpu = owner.to_radial_v1()
    warm = owner.cases[0].solution
    del owner
    mixed = solve_many([a, b], backend="cupy", precision="float64", stream=producer,
                       options=SolverOptions(max_updates=0), warm_starts={b.case_id: warm})
    with pytest.raises(SolveFailure) as fail:
        mixed.to_radial_v1()
    assert tuple(fail.value.failures) == (a.case_id,)
    again = solve_many([b], backend="cupy", precision="float64", stream=producer)
    again.wait_on(consumer)
    cpu = solve_many([a, b], backend="numpy", precision="float64").to_radial_v1()
    with consumer:
        for name in ("r_nm", "phi", "M", "Grr", "Qrr"):
            np.testing.assert_allclose(gpu[name].get(), cpu[name][::-1], atol=5e-8, rtol=2e-7)
        np.testing.assert_allclose(again.to_radial_v1()["Qrr"].get(), cpu["Qrr"][1:], atol=5e-8, rtol=2e-7)


@pytest.mark.cuda
def test_cuda_factored_lanes_against_serial_and_under_forced_tiling():
    import os
    if os.environ.get("SCFT_TEST_CUDA") != "1":
        pytest.skip("Set SCFT_TEST_CUDA=1 to run CUDA tests")
    cp = pytest.importorskip("cupy")
    cases = [sphere(case_id="high", radius_nm=12., train_J=12.),
             sphere(case_id="neutral"), sphere(case_id="mid", radius_nm=16., train_J=2.)]
    stream = cp.cuda.Stream(non_blocking=True)
    common = dict(backend="cupy", precision="float64", stream=stream,
                  options=SolverOptions(check_every=1))
    reference = solve_many(cases, **common, batch_options=BatchOptions(mode="serial"))
    mask = solve_many(cases, **common, batch_options=BatchOptions(mode="batched", profile=True))
    assert mask.batch_profile.launch_widths["propagation"][3] > 1
    assert mask.batch_profile.launch_widths["midpoint"] == {3: 1}

    forced_options = BatchOptions(mode="batched", tile_cases=2, lane_policy="regroup", profile=True)
    budget = plan_memory(cases, retain_histories=False, options=common["options"],
                         batch_options=replace(forced_options, tile_cases=1)).estimated_bytes
    forced = solve_many(cases, **common, batch_options=forced_options,
                        memory_budget_bytes=budget, retain_histories=False)
    assert forced.memory_plan.estimated_bytes == budget
    assert forced.batch_profile.launch_widths["midpoint"] == {1: 3}
    fallback_case = sphere(case_id="negative", train_J=-.5)
    fallback = solve_many([fallback_case, cases[0]], **common, batch_options=BatchOptions(profile=True))
    assert fallback.batch_profile.launch_widths["midpoint"] == {1: 1}
    assert fallback.to_radial_v1()["case_ids"] == ("negative", "high")

    stream.synchronize()
    for original, batched in zip(reference.cases, mask.cases, strict=True):
        a, b = original.solution, batched.solution
        for attr in ("fields_kbt", "phi"):
            np.testing.assert_allclose(getattr(a, attr).get(), getattr(b, attr).get(), atol=3e-8)
        original_chain, batched_chain = a.chains[0], b.chains[0]
        np.testing.assert_allclose(original_chain.transfers[0].matrix.get(),
                                   batched_chain.transfers[0].matrix.get(), atol=3e-12, rtol=3e-13)
        for attr in ("log_partition", "site_profiles"):
            np.testing.assert_allclose(getattr(original_chain.history, attr).get(),
                                       getattr(batched_chain.history, attr).get(), atol=3e-9)
    serial = reference.to_radial_v1()
    for actual in (mask.to_radial_v1(), forced.to_radial_v1()):
        assert actual["case_ids"] == serial["case_ids"]
        for key in ("r_nm", "phi", "M", "Grr", "Qrr"):
            np.testing.assert_allclose(actual[key].get(), serial[key].get(), atol=3e-9)


@pytest.mark.cuda
def test_cuda_midpoint_dispatch_and_reference_parity():
    import os
    if os.environ.get("SCFT_TEST_CUDA") != "1":
        pytest.skip("Set SCFT_TEST_CUDA=1 to run CUDA tests")
    cp = pytest.importorskip("cupy")
    cases = [sphere(case_id="shifted", first_midpoint_nm=-1.35, last_midpoint_nm=4.65),
             sphere(case_id="a1", train_J=1.), sphere(case_id="b12", radius_nm=12., train_J=12.),
             sphere(case_id="a6", train_J=6.), sphere(case_id="b0", radius_nm=12.)]
    producer = cp.cuda.Stream(non_blocking=True)
    common = dict(backend="cupy", precision="float64", stream=producer,
                  retain_histories=False, reserve_bytes=4096)
    auto = BatchOptions(tile_cases=3, profile=True)
    original = replace(auto, midpoint="reference")
    reference = solve_many(cases, **common, batch_options=original)
    cached = solve_many(cases, **common, batch_options=auto)
    budget = plan_memory(cases, batch_options=original, retain_histories=False,
                         reserve_bytes=common["reserve_bytes"]).estimated_bytes
    bounded = solve_many(cases, **common, batch_options=auto, memory_budget_bytes=budget)

    assert reference.batch_profile.launch_widths["midpoint_reference"] == {3: 1, 2: 1}
    assert cached.batch_profile.launch_widths["midpoint_map_build"] == {2: 1}
    assert cached.batch_profile.launch_widths["midpoint_csr"] == {2: 2}
    assert cached.batch_profile.launch_widths["midpoint_warp"] == {1: 1}
    assert bounded.batch_profile.launch_widths["midpoint_warp"] == {3: 1, 2: 1}
    assert "midpoint_map_build" not in bounded.batch_profile.launch_widths
    assert cached.memory_plan.estimated_bytes > bounded.memory_plan.estimated_bytes == budget

    expected = reference.to_radial_v1()
    for owner in (cached, bounded):
        actual = owner.to_radial_v1()
        assert actual["case_ids"] == expected["case_ids"] == tuple(case.case_id for case in cases)
        for key in ("r_nm", "phi", "M", "Grr", "Qrr"):
            np.testing.assert_allclose(actual[key].get(), expected[key].get(), atol=2e-12, rtol=2e-12)
        for actual, expected_case in zip(owner.cases, reference.cases, strict=True):
            np.testing.assert_array_equal(actual.moments.supported.get(), expected_case.moments.supported.get())
            for attr in ("discarded_mass", "represented_mass"):
                np.testing.assert_allclose(getattr(actual.moments, attr).get(),
                                           getattr(expected_case.moments, attr).get(), atol=3e-10, rtol=2e-12)


def test_multiblock_json_round_trip():
    grid = RadialGrid(.2, 5)
    end = tuple(np.linspace(.1, .5, grid.cells))
    chain = Chain((Block("A", 1), Block("B", 2)), (.3, .6), count=1.5, left_end=end)
    problem = Problem(grid, (Species("A", .4), Species("B", 1.3)), (chain,),
                      interaction=Interaction(((0., .5), (.5, 0.)), .8),
                      site_energy_kbt=(end, end))
    assert Problem.from_dict(json.loads(json.dumps(problem.to_dict()))) == problem
    np.testing.assert_allclose(chain.sigma_nm, np.array((.3, .6)) / np.sqrt(3))


def test_large_continuation_step_and_memory_budget():
    a = sphere(train_J=0)
    b = replace(a, train_J=12)
    opts = dict(backend="numpy", precision="float64")
    neutral = solve_many([a], **opts)
    cold = solve_many([b], **opts)
    w = plan_memory([b], retain_histories=False, reserve_bytes=1024)
    with pytest.raises(MemoryError, match="Estimated array storage"):
        solve_many([b], retain_histories=False, memory_budget_bytes=w.estimated_bytes-1,
                   reserve_bytes=1024, **opts)
    warm = solve_many([b], warm_starts={a.case_id: neutral.cases[0].solution}, **opts,
                      retain_histories=False, memory_budget_bytes=w.estimated_bytes, reserve_bytes=1024)
    assert not warm.cases[0].solution.chains
    np.testing.assert_allclose(warm.to_radial_v1()["Qrr"], cold.to_radial_v1()["Qrr"], atol=2e-9)
