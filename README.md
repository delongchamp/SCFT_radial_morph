# SCFT radial morphology

Spherical Gaussian-chain self-consistent field theory with prescribed-density and finite-compressibility solvers, contour diagnostics, and the `radial-morph/1` array exchange. The CPU implementation uses NumPy and SciPy. The CUDA implementation uses CuPy and keeps the fields, contour histories and midpoint deposition on one device.

## Install and run

```sh
uv sync --locked
uv run pytest
uv run python examples/sphere.py
uv run python examples/mean_field.py
uv run python examples/contour_memory.py
```

For Linux with a CUDA 13 toolkit use `uv sync --locked --extra cuda13`. The CUDA 12 extra includes toolkit runtime libraries and is an alternative install. Set `SCFT_TEST_CUDA=1` to opt into the device test. The checked CUDA configuration uses FP64 on Turing and Ampere. A CUDA stream must belong to the current device.

## Prescribed-density sphere

```python
from scft_radial_morph import solve_many

cases = [{
    "case_id": "sphere", "radius_nm": 16., "erfc_width_nm": .6,
    "link_count": 14, "link_rms_nm": 1.4, "train_J": 1.,
    "dr_nm": .1, "midpoint_step_nm": .1, "first_midpoint_nm": -2.95,
    "last_midpoint_nm": 5.95, "exterior_extent_nm": 16.,
}]
owner = solve_many(cases, backend="numpy", precision="float64")
morphology = owner.to_radial_v1()
```

Distances are in nm. There are `N-1` links for `N` sites and the component standard deviation is the link RMS length divided by √3. Molecular-weight conversion uses the rounded ratio of number-average molecular weight to Kuhn mass and counts the result as links. With `d = r - R50`, the prescribed polymer fraction is `erfc(-d/width)/2`. The second material is the complementary sphere phase. The pressure support cutoff is `1e-10`. The reported grid runs from the first through last supplied midpoint offsets, translated to absolute radii. Defaults are `PS` and `SiO2`, and both labels are configurable.

The exchange preserves the case and material axes even for a singleton, uses float64 contiguous arrays, and keeps site fraction separate from link moments. `M` and `Grr` are deposited with one shell-volume measure, then `Qrr = Grr/M` on `M > 1e-12`. The accompanying core and exterior are isotropic and filled by the sphere and polymer respectively. Use `owner.radial_buckets()` for unequal numbers of knots or material labels. Names and case IDs are opaque. If any case fails pressure convergence, the exchange raises `SolveFailure` with the failing case IDs. Use `owner.cases` to inspect the residuals and best available fields.

### CUDA sweeps

With `backend="cupy"`, compatible `legacy_shell` sphere cases run simultaneously in FP64 on the current CUDA device. Case rows share a Gaussian matrix on the surface-relative mesh. Each row carries its own radius factors, boundary correction, contact strength, pressure fields, and Anderson coefficients. Propagation uses a contour-by-case-by-radius history, and the midpoint kernel deposits moments for multiple cases in the same launch. Each case freezes independently at its pressure tolerance. Cases are combined in input order within each output bucket.

The default scheduler groups equal pressure and midpoint dimensions and reduces the tile width to fit available memory, up to 512 cases per tile. The serial solver handles general boundaries, negative `train_J`, single-site chains, and legacy truncation edges that coincide with a mesh step. Use `BatchOptions(mode="serial")` to run the reference explicitly, or `mode="batched"` to require the batched stencil for every case. A warm start must use the same pressure mesh, chain, and density target. To continue in J, pass the previous `Solution` for each diameter under its next case ID in `warm_starts`.

For repeated geometries in a compatible group, CUDA builds one sparse angular map and reuses it across that group's tiles. The map shares CSR indices between midpoint mass and the signed moment. Cases with isolated geometry use warp-local merging, and a group whose map exceeds the memory allowance uses the same warp path. The memory planner includes the map and its workspace when selected. Maps are scoped to the solve and capped at 768 MiB. Use `BatchOptions(midpoint="reference")` to run the original midpoint kernel with the same batched pressure solver.

Pass `stream=` or use the current CUDA stream. Call `owner.wait_on(consumer)` before using the returned arrays from a different stream on that device and keep a reference to the payload until the consumer completes. Convergence is tested on the device after each residual evaluation. A host check every `SolverOptions.check_every` updates decides when to compact or stop a tile. Finalization copies pressure diagnostics in bulk and returns device-resident fields and midpoint results.

```python
from scft_radial_morph import BatchOptions, plan_memory, solve_many

batch = BatchOptions(profile=True)
plan = plan_memory(cases, batch_options=batch, retain_histories=False)
owner = solve_many(cases, backend="cupy", precision="float64",
                   retain_histories=False, batch_options=batch)
morphology = owner.to_radial_v1()
print(owner.batch_profile.launch_widths)
```

`BatchOptions` also accepts `tile_cases` and a `lane_policy` of `mask`, `compact`, or `regroup`. Profiling reports stream-event times by stage, observed case widths, and the number of convergence checks. `midpoint` covers the full stage, and the nested midpoint entries identify map construction, CSR application, warp merging, or the reference kernel. Use `retain_histories=False` for compact sweeps and `memory_budget_bytes` with `reserve_bytes` to budget array workspace alongside a consumer. The estimate excludes the CUDA context, vendor workspace, and pool fragmentation.

## Physical problems and extensions

`Problem` combines a radial grid, species and reference volumes, arbitrary block and link schedules, free or weighted ends, and either imposed density or local interactions. `Problem.to_dict()` and `Problem.from_dict()` round-trip the model parameters. Users supply plugins again when replaying a saved field. `save_restart` and `load_restart` explicitly serialize and verify CPU fields. Restart and continuation use the same mesh and pressure convention.

All site and bond energies are in kBT. A positive site energy enters the Boltzmann weight as `exp(-energy)`. The contact plugin has factor `1 + expm1(J)*c_i*c_j`, with a rotational average over the weighted 26-neighbor score. Positive `J` favors two nearby sites. The reporting cutoff only classifies excursions. `AxialBond` applies an angular term in both propagation and midpoint projection. `SiteField` provides a one-site potential, `DensityField` provides a local density-dependent energy, and `Bond` provides pair and angular factors using the same physics for the cut link as for propagation. The low-level contour walker supports additional state axes with a volume-weighted adjoint. The one-gap example shows the forward and reverse operations and verifies the partition by enumeration.

For interacting fluids, each chain is canonical with a specified molecule count or grand canonical with a specified activity. A chain's canonical site marginals integrate to its site counts after volume normalization. In units of kBT the local excess free energy is the radial integral of `(phi.T chi phi + kappa (sum(phi)-1)^2)/(2 v_ref)`, plus external site energies. A segment of volume `v_a` feels `(v_a/v_ref) * ((chi phi)_a + kappa (sum(phi)-1))`. Finite compressibility allows the summed relative density to vary. A mixed link contributes half of its mass and signed moment to each endpoint species. The synthetic AB shell uses an explicit thermodynamic template and two initial fields. Reported shell profiles are converged stationary solutions for that template.

## Discretization and diagnostics

- Radial nodes are cell centers with weight `4*pi*r**2*dr`. The general Gaussian kernel includes the spherical image term and an analytic origin limit. Boundaries are open, closed with local diagonal return, or bulk with an outer diagonal return. The legacy shell stencil omits the image term in its large-radius regime and uses the archived outer closure. Choose a general boundary for small radii or regular-center models.
- Transfers use a finite radial cutoff of 7.6 component standard deviations by default. General angular quadrature includes the finite endpoint domain and truncates the exponentially small tail at angular coordinate 48. The legacy stencil uses its fixed angular interval. In the general boundary stencils the unresolved local diagonal return contributes isotropic moment mass.
- The imposed-density pressure gauge is fixed through unit chain activity divided by the number of sites. The returned fields omit external site energies. CPU Krylov and damped or Anderson iterations are available as documented in `SolverOptions`. The last accepted fields are evaluated again before exchange.
- `contact_populations` decomposes a converged reciprocal free-ended homopolymer with a single repeated transfer. The classification and run counts reuse the existing field. The class moments sum at the numerator and denominator level. The Cartesian sampler reconstructs the tensor in one frame before block averaging.
- FP64 is the supported exchange precision. The mean-field solver supports finite compressibility and the separate single-species imposed-density mode. For a relative-density optical model, specify the density-to-susceptibility law in the consumer. Absolute radii and material assignments are kept in the exchange.
# SCFT_radial_morph
