# MeshDynamicsLab Core

A deterministic nonlinear finite-element engineering preview with **explainable heuristic learning (XHL)** for offline algorithm development. The runtime uses conventional numerical code (NumPy/SciPy, optional C++17 geometry and FP64 CUDA), not an LLM or neural surrogate. No API key, trained checkpoint, commercial solver or company data is needed.

**What it does:** import a tetrahedral Gmsh mesh, check geometry, solve nonlinear static equilibrium, independently verify numerical results, and export VTU for engineering review. XHL records why candidate algorithms were accepted or rejected without changing physical accuracy requirements.

[![Engineering CI](https://github.com/Kevoyuan/MeshDynamicsLab-Core/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kevoyuan/MeshDynamicsLab-Core/actions/workflows/ci.yml)

![Engineering preview: verified end-to-end FEM workflow and paired explainable heuristic learning pilot](docs/assets/native_xhl_preview/engineering-preview.png)

*Measured synthetic workloads; the native-vs-portable and paired-agent comparisons have different baselines. Both agents passed one of two task gates.*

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

The optional FP64 CUDA backend (`--backend cuda`, default CPU) supports an experimental resident preconditioner. On six disjoint synthetic meshes, it reduced >50k-DOF solver time by 39.1% cold / 43.5% warm vs the existing CUDA variant; equivalent full API reductions were 15.2% / 43.4%. 975 equilibrium states were verified. [GPU backend, baselines, timeouts and limits](docs/GPU_BACKEND.md).

## Measured engineering performance

![Measured results](docs/assets/engineering_pipeline_v08/engineering-performance-v2.png)

The original full Gmsh-to-verified-VTU workflow achieved **1.52× and 2.00×** median cold speedup at 2,592 and 6,912 free DOF respectively vs conventional consistent-tangent Newton; the 384-DOF case was slightly slower. All 18 trajectories passed independent numerical and reference comparisons. At 6,912 free DOF, solver-only speedup was 3.13×. These timings cover distinct stages and must not be multiplied.

- [Engineering pipeline benchmark and raw timing evidence](docs/ENGINEERING_PIPELINE_BENCHMARK.md)
- [Geometric preflight optimization](docs/ENGINEERING_GEOMETRY_PREFLIGHT.md)
- [Engineering verification contract and adversarial regression](docs/ENGINEERING_QUALITY.md)

Reproduce the two engineering timing experiments:
```bash
python scripts/benchmark_engineering_pipeline.py --out pipeline-benchmark --repeats 3
python scripts/benchmark_geometry_preflight.py --suite fixtures/geometry-dev --out geometry-benchmark --repeats 3 --candidate-mode sphere_batched
python scripts/check_geometry_variant.py --out fresh-geometry.json
```

## Native geometry preflight (opt-in)

The C++17 BVH, exact topology reuse, and size-scoped memory layout accelerate strict geometry checks without changing the final intersection predicates or the FEM solver. Portable geometry remains the default.

- **3.88× geometry-only speedup** on a synthetic 323,640 free-DOF mesh (65.79 → 16.95 s) for the accepted round-1 face-reuse candidate vs the original portable path; median 4.26× across four target meshes. [Round-3 evaluation](docs/HL_NIGHT_ROUND3.md).
- **19.4% additional median peak RSS reduction** across three fresh large meshes for the final scoped mesh-direct layout vs the previously accepted resource route, with 4.8% median time reduction. [Round-6 acceptance](docs/HL_BVH_LAYOUT_ROUND6.md).
- **24/24 matched complete CLI workflows passed** on Windows and Linux; displacement and reaction arrays agreed exactly between native and portable modes on each platform. For the 7,776 free-DOF coupon, native vs portable median full-workflow time was 11.80 vs 13.60 s (Linux) and 7.13 vs 9.23 s (Windows). These are separate comparisons, not cumulative speedups.

![Large-mesh native BVH memory and performance, rounds 5–6](docs/assets/native_xhl_preview/native-layout-round6.png)

*Historical research snapshot, before the integration and final CI. For the earlier large-mesh timing and rejected candidates, see the [rounds 1–4 report](docs/assets/native_xhl_preview/resource-routing-round4.png).*

Build the optional native library in an editable source checkout with a GCC-compatible C++17 toolchain:

```bash
python -m pip install -e ".[test]"
python scripts/build_native_aabb_research.py
meshdynamics fem solve --problem problem.npz --out-dir run-native --geometry native
```

Use the same geometry flag during import, independent verification, and VTU export. The native path retains the portable sphere algorithm on small meshes; there is no silent fallback if the native library is required but unavailable. See the [native geometry guide](docs/NATIVE_GEOMETRY_PREVIEW.md) for all commands, Windows build details and the reproducible pipeline benchmark.

## Explainable heuristic learning

Instead of relying on the speed of generated code alone, XHL makes the experimental decision auditable:

**Hypothesis → locked plan → candidate + ablation → independent holdout → verified evidence → review or reject**

The deterministic CLI includes `hl plan`, `freeze`, `verify`, `explain`, `feedback`, and `compare`. It checks input/code hashes, named invariant tests and measured gates; a failed candidate never automatically replaces the incumbent. [Evidence contract and CLI guide](docs/EXPLAINABLE_HL.md).

A controlled two-kernel pilot compared an ordinary coding agent with XHL under equal wall-clock caps. Both met the acceptance gates on one of two tasks; XHL provided an explicit hypothesis, ablation and rejection record, not a proven performance advantage or token saving. The [paired evaluator](scripts/compare_hl_agents.py) can generate new hidden test cases after candidate freeze. The full historical experiment archive is not bundled.

## Verification and limits

Whole-node clamping, first-order tetrahedra, homogeneous isotropic compressible neo-Hookean material, reference-surface dead traction, nonlinear static equilibrium. Gmsh MSH 2.2 ASCII/binary and 4.1 (ASCII tested); explicit SI conversion; no contact, plasticity, dynamics, proprietary material calibration, or general industrial certification. A strict geometric/numerical check is required; outputs fail closed, do not overwrite existing files, and are hash-bound. The optional RSS watchdog samples memory, not an OS allocation quota. No proprietary inputs or commercial solver code/data are present.

```bash
python -m pip install ".[test]"
python -m pytest
```

Native preview CI on Windows and Linux at the Jan 2, 2027 merge passed **287 tests, 9 GPU tests skipped** per platform; all five CI jobs passed. This does not constitute GPU CI or industrial validation. [Verified CI run](https://github.com/Kevoyuan/MeshDynamicsLab-Core/actions/runs/53276752584).

This source-only release retains the numerical engine and selected engineering tests. The original private historical experiment archive, prior Git history, trained checkpoints, and full optional historical GNN replay fixtures are not included. The old v0.7 qualification is not claimed as a new independent reproduction from this source snapshot.

Released under the [MIT License](LICENSE). Third-party dependency sources: [NOTICE](NOTICE.md).
