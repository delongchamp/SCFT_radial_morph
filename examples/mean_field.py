"""Synthetic compressible wall and templated AB diblock plus solvent."""
from math import isfinite

import numpy as np

from scft_radial_morph import (
    Block, Chain, Interaction, Problem, RadialGrid, SolverOptions, Species,
    midpoint_moments, solve_problem,
)


class Wall:
    def energy(self, r_nm, species, xp):
        return (-xp.maximum(1 - xp.abs(r_nm - 2) / .9, 0)**2)[None, :]


class CubicResponse:
    def energy(self, phi, r_nm, species, xp):
        return 2 * (phi - 1)**3


def compressible():
    grid = RadialGrid(.1, 70)
    chain = Chain((Block("P", 5),), .8, activity=.2)
    p = Problem(grid, (Species("P"),), (chain,), interaction=Interaction(((0.,),), 6),
                options=SolverOptions(damping=.065, history=10, max_updates=250))
    bulk = solve_problem(p)
    liquid = solve_problem(p, site_field=Wall(), density_field=CubicResponse())
    assert bulk.residual < 1e-6 and liquid.residual < 1e-6
    center = np.argmin(np.abs(grid.r_nm - 2))
    assert liquid.phi[0, center] > bulk.phi[0, center]
    assert np.max(np.abs(bulk.phi-1)) < 1e-8
    return liquid


def diblock(dr_nm=.12, outer_nm=12.):
    grid = RadialGrid(dr_nm, round(outer_nm/dr_nm))
    r = grid.r_nm
    volume = grid.volumes_nm3.sum()
    template = np.exp(-.5*((r-6.0)/.85)**2)
    chains = (Chain((Block("A", 8), Block("B", 8)),
                    (.8,)*7 + (.76,) + (.72,)*7, count=.24*volume/16),
              Chain((Block("S", 1),), .8, count=.76*volume))
    problem = Problem(
        grid, tuple(Species(x) for x in "ABS"), chains,
        interaction=Interaction(((0.,1.4,0.),(1.4,0.,2.5),(0.,2.5,0.)),8),
        site_energy_kbt=(tuple(.55*template), tuple(-2*template), tuple(0*template)),
        options=SolverOptions(max_updates=550, history=12, damping=.1, tolerance=1e-8),
    )
    state = solve_problem(problem)
    other = solve_problem(problem, initial_fields_kbt=np.stack((0*template,-1.3*template,0*template)))
    assert state.residual < 1e-6 and other.residual < 1e-6 and isfinite(state.weighted_rms)
    np.testing.assert_allclose(state.phi, other.phi, atol=2e-7)
    np.testing.assert_allclose(state.phi @ grid.volumes_nm3 / volume, [.12,.12,.76], atol=1e-10)
    inner_face, shell, outer_face = [np.argmin(abs(r-x)) for x in (4.8, 6, 7.2)]
    assert state.phi[2,0] > .9 and state.phi[2,-1] > .9
    assert state.phi[1,shell] > state.phi[1,inner_face] + .5
    assert state.phi[1,shell] > state.phi[1,outer_face] + .5
    assert np.minimum(state.phi[0,inner_face],state.phi[0,outer_face]) > state.phi[0,shell] + .1
    return state


if __name__ == "__main__":
    for label, solution in (("compressible wall", compressible()), ("templated AB shell", diblock())):
        r = solution.problem.grid.r_nm
        m = midpoint_moments(solution, r)
        print(label, solution.status, solution.residual, "center/outer densities", solution.phi[:,0],
              solution.phi[:,-1], "represented and discarded link mass", m.represented_mass, m.discarded_mass)
