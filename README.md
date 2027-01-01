# MeshDynamicsLab Core

A deterministic nonlinear finite-element engineering preview. Offline heuristic learning helped discover numerical algorithms; the runtime is conventional NumPy/SciPy code. No API key, language model, trained checkpoint, commercial solver or company data is needed.

## Quick start

Python 3.9+ (Linux and Windows tested). Install the optional mesh and process watchdog extensions:

```bash
python -m pip install ".[io,guard]"
meshdynamics fem import-msh --mesh examples/coupon-mm.msh --out problem.npz --length-unit mm --clamp clamp --load load --force-n 0 0 -25 --young-pa 220000 --poisson 0.3
meshdynamics fem solve --problem problem.npz --out-dir run --hard-timeout-s 120 --hard-rss-cap-mib 1024
meshdynamics fem verify --problem problem.npz --solution run/solution.npz
meshdynamics fem export-vtu --problem problem.npz --solution run/solution.npz --out result.vtu
```

Open result.vtu in ParaView. Use Warp By Vector with displacement_m and factor 1; colour by von_mises_Pa. See the [synthetic coupon example](examples/README.md).

## Multi-mesh solver performance

![Four mesh families, measured solver times](docs/assets/public_multimesh_v09/mesh-performance.png)

On twelve synthetic meshes across four topology families: **108/108 verified solves, 3.30× median speedup vs conventional FEM consistent-tangent Newton, 2.10× vs tuned PyAMG 5.2.1** (10/12 faster; two large cases slightly slower). Maximum relative Core displacement difference 1.71e-9. All 13 equilibrium states were checked against the same-input verified Newton reference; unchanged numerical tolerances. This is solver-only timing, not a commercial solver benchmark or an industrial certification. [Protocol, locked mesh inputs, raw runs and replay instructions](docs/PUBLIC_MULTIMESH_BENCHMARK.md).

A separate [GPU FP64 feasibility experiment](docs/GPU_FEASIBILITY.md) initially probed linear operators on an RTX 4070 SUPER. An optional lazy FP64 CUDA backend (`--backend auto|cuda`, default `cpu` with zero CuPy import) is integrated for the multilevel nonlinear path via explicit per-solve injection seams, alongside an opt-in experimental GPU-resident preconditioner variant (`--gpu-variant resident_precond`, default `spectral_resident`) that reduced `>50k` synthetic holdout solver times by 39.1% cold / 43.5% warm (matched full API 15.2% cold / 43.4% warm) vs `spectral_resident` across 6 disjoint meshes (72 GPU + 3 CPU ref trajectories / 975 states verified); see [CUDA FP64 backend guide, routing policy, measured evidence and limits](docs/GPU_BACKEND.md). Prior 13.7× GPU speedups at ~508k DOFs compare against MeshDynamicsLab Core CPU on synthetic coupons (not a commercial FEM benchmark), and the 1M-DOF Core CPU reference timed out at 2,460 s.

## Measured engineering performance

![Measured results](docs/assets/engineering_pipeline_v08/engineering-performance-v2.png)

The complete Gmsh-to-verified-VTU workflow showed 1.52× and 2.00× median cold speedup on 2,592 and 6,912 free DOF respectively against a conventional FEM consistent-tangent Newton baseline (fresh sparse CSC/COLAMD direct factorization with quadratic continuation); the 384-DOF task was slightly slower. At 6,912 free DOF the solver-only median was 8.41 → 2.69 s (3.13×); the 2.00× result includes import, independent verification and VTU readback. All 18 trajectories passed independent numerical and reference comparisons. Separate strict-geometry-only cold timings showed approximately 21% less validation time at 19,992 and 50,901 free DOF; 12 fresh meshes also had identical full quality reports. These are development diagnostics on synthetic cases, with different timing boundaries, not a commercial solver benchmark.

- [Engineering pipeline benchmark and raw timing evidence](docs/ENGINEERING_PIPELINE_BENCHMARK.md)
- [Geometric preflight optimization](docs/ENGINEERING_GEOMETRY_PREFLIGHT.md)
- [Engineering verification contract and adversarial regression](docs/ENGINEERING_QUALITY.md)

Reproduce the two engineering timing experiments:
```bash
python scripts/benchmark_engineering_pipeline.py --out pipeline-benchmark --repeats 3
python scripts/benchmark_geometry_preflight.py --suite fixtures/geometry-dev --out geometry-benchmark --repeats 3 --candidate-mode sphere_batched
python scripts/check_geometry_variant.py --out fresh-geometry.json
```

## Verification and limits

Whole-node clamping, first-order tetrahedra, homogeneous isotropic compressible neo-Hookean material, reference-surface dead traction, nonlinear static equilibrium. Gmsh MSH 2.2 ASCII/binary and 4.1 (ASCII tested); explicit SI conversion; no contact, plasticity, dynamics, proprietary material calibration, or general industrial certification. A strict geometric/numerical check is required; outputs fail closed, do not overwrite existing files, and are hash-bound. The optional RSS watchdog samples memory, not an OS allocation quota. No proprietary inputs or commercial solver code/data are present.

```bash
python -m pip install ".[test]"
python -m pytest
```

This source-only release retains the numerical engine and selected engineering tests. The original private historical experiment archive, prior Git history, trained checkpoints, and full optional historical GNN replay fixtures are not included. The old v0.7 qualification is not claimed as a new independent reproduction from this source snapshot.

Released under the [MIT License](LICENSE). Third-party dependency sources: [NOTICE](NOTICE.md).
