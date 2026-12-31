# Public multi-topology nonlinear FEM benchmark

**Scope:** released Core solver, unchanged exact P1 tetrahedral compressible neo-Hookean static model. 12 public synthetic elastic coupons across four topology families and three mesh resolutions (948–10,200 free DOF); rotated/permuted geometries, identical exact input bytes across methods. No industrial material, commercial solver, dynamic/impact simulation or customer data. This is a new transparent development benchmark of the released algorithm, not a held-out qualification of a newly optimized candidate.

![Multi-topology benchmark](assets/public_multimesh_v09/mesh-performance.png)

## What was measured

- Strong conventional FEM consistent-tangent Newton with fresh sparse CSC/COLAMD direct factorization and quadratic continuation.
- MeshDynamicsLab Core released adaptive solver, `v08_p1_injected`.
- PyAMG 5.2.1 smoothed-aggregation preconditioned GMRES with exact Newton and sparse coarse solve (same physics).
- Three cold isolated processes for each of 3 methods on 12 inputs = **108/108** passed (36 Core trajectories, 468 Core equilibrium states). Method order rotated by repeat.
- Two numerical threads; macOS M2, Python 3.9, NumPy 1.26.3, SciPy 1.12.0, PyAMG 5.2.1. Exact environment and input hashes in the [manifest](../fixtures/public-multimesh-v09/manifest.json); per-trial outer process time and peak RSS are also saved separately.
- Timing boundary: **solver-only**, externally measured call including solver setup and nonlinear iterations, excluding mesh generation/preflight and independent verification/export. Compare medians of the three repeats for each input; reported aggregate is median of the 12 per-input ratios, not a ratio of pooled times. Min/max describe observed repetitions, not a confidence interval.
- Every trajectory independently evaluated for all 13 equilibrium states on the exact hashed mesh; displacement, reactions, strain and total energies compared to the first physically verified classical Newton solution. All canonical tolerances unchanged. Both strict geometric-validation implementations agree on all inputs. No failed/partial run omitted; do not calculate speedup unless the corresponding paired case has three valid runs in both methods.

## Results

**3.30× median vs classical FEM Newton (12/12 faster), 2.10× median vs PyAMG (10/12 faster).** The largest tapered coupon with 10,200 DOF took 18.724 s → 3.382 s (5.54× vs Newton). The equally sized warped case took 20.078 → 3.929 s (5.11×). PyAMG was slightly faster on the largest tapered case (3.365 s) and faster on the largest warped case (3.448 s); adaptive solver superiority is not universal.

Max Core relative displacement difference 1.71474e-9, reaction difference 1.39695e-9, strain energy 5.35192e-10, total energy 4.92743e-13. Numeric gates and baseline source unchanged. See [all 108 trials](../fixtures/public-multimesh-v09/trials.json) and [summary with ranges and stage timing](../fixtures/public-multimesh-v09/summary.json).

## Reproduce

On Linux/macOS (existing cold-process runner uses POSIX process-group watchdog). Python 3.9+; the original benchmark used versions above; exact timing will vary by host. Locked input bytes and source hashes are supplied. To regenerate fresh deterministic inputs, omit `--locked-suite`; platform floating-point differences may affect geometric generation/NPZ bytes.

```bash
python -m pip install . 'pyamg==5.2.1'
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python scripts/benchmark_multimesh.py --locked-suite fixtures/public-multimesh-v09 --out multimesh-replay --repeats 3
python -m pip install matplotlib
python scripts/plot_multimesh.py --root multimesh-replay --out multimesh-report
```

The locked inputs were originally generated in a separate clean environment; all timed runs in this report are from a single uninterrupted macOS run. Interrupted diagnostic runs were not merged into these timings. The replay verifies manifest and input hashes, both geometry reports, settings, and reference gates anew.

## History and distinct measurements

The earlier private v0.7 qualification used another 12-case held-out set and different comparator routes: 144/144 valid solves, 51,516 free DOF 44.79 → 15.37 s (2.91× vs v0.5), 24.1% median time reduction on six ≥9k cases. Those figures are historical development results, not claimed as reproduced by this clean public source snapshot, and excluded from the new comparison. The [v0.8 engineering pipeline](ENGINEERING_PIPELINE_BENCHMARK.md) 2.00× figure includes Gmsh import, solve, independent check and VTU readback at 6,912 DOF. It is not directly comparable to the solver-only timings above.

## First-principles bottleneck evidence

The [50,901-DOF diagnostic profile](assets/public_multimesh_v09/solver-profile-50k.json) independently verifies the full physical trajectory (49 Newton iterations, 836 Krylov iterations, max free residual 3.04e-10 N; independent numerical reference bundle not included for this fixture). Profiler overhead means its 18.74 s is **not** a formal speed result. Self-time: tangent assembly 6.837 s (~36.5%) and CSC sparse matvec 6.226 s (~33.2%). These disjoint top self-times account for ~70% of the profiled solver time. The stage timer `linear_solve_ms` includes assembly, so those stage values are not additive.

[Format microprobe](assets/public_multimesh_v09/sparse-operator-probe.json): on 20k and 50k exact tangents, CSR saved ~11.4% and ~10.2% per matvec, but ordinary conversion needs ~35 and ~46 matvecs to break even. Precomputed symbolic numeric refresh was slower than ordinary conversion and adds significant memory; 3×3 BSR reduces storage but ran slower on this Mac. Both affine-state scatter comparisons reproduced the exact numerical matrix; do not change the default CPU route based on these limited microbenchmarks.

That evidence motivates an opt-in GPU-resident operator/hierarchy path, not another neural network or arbitrary solver relaxation. See [RTX 4070 SUPER FP64 GPU feasibility](GPU_FEASIBILITY.md) for a separate Windows diagnostic: two warm/order sparse-action runs at 50,901 DOF achieved ~13.5–13.9× resident operator speed, while same block-Jacobi CG solve including transfer was 3.23× vs CPU, 18/18 true residual checks passed. These are linear-system diagnostics only, not current Core multilevel/nonlinear speedups. The next acceptance gate is identical resident multilevel V-cycle / full nonlinear trajectory, including residency, upload/refresh and coarse-level costs, with small cases retained on CPU.
