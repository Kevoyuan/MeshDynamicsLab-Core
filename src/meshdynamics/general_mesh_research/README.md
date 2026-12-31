# `meshdynamics.general_mesh_research` (v0.5 G0)

General explicit-mesh FEM contract, strict validator, benign synthetic specimen generators, fresh-NumPy independent checker, exact reference solver, frozen v0.4 incumbent port, factor-controlled classical baselines, and isolated cold-subprocess benchmark runner.

## Module Map

- `contract.py` — Immutable bytes-backed `ExplicitMeshProblem`, `SolverSettings`, `SolverOutput`, strict topological/mechanical/geometric conformity validation (no silent repair), and SHA-256 helpers.
- `geometry.py` — Documented generator-only `orient_tetrahedra_positive`, exact `area / 3` exterior surface traction integration, rotation/permutation transforms, 4 specimen families (`structured_mapped`, `jittered_structured`, `conforming_stepped_structured`, `unstructured_delaunay`), analytic patch tests, zero-load verification fixture, and v0.4 parity bridge.
- `checker.py` — Independent fresh-NumPy neo-Hookean checker (`np.linalg.det`/`inv`, `np.add.at`) checking residuals, fixed BC, `min_J`, reactions, net force & deformed moment balance, and strict denominator-floor reference agreement (displacement, reaction, strain energy, total potential energy).
- `reference.py` — General-mesh `ExplicitMeshCache` and trusted exact consistent tangent Newton + direct sparse LU reference solver.
- `incumbent_v04.py` — Minimal explicit-input adapter around frozen `solver_research/candidate.py` (imports `SymmetricCSCCache`, `_lbfgs_two_loop`, and all frozen constants directly) with allowlisted `diff_audit_against_v04_candidate()`.
- `baselines.py` — Four factor-controlled classical baselines (`classical_newton_coo_colamd_secant`, `classical_newton_csc_colamd_secant`, `classical_newton_csc_colamd_quad`, `classical_newton_csc_gmres_ilu`).
- `dev_cases.py` — 10 deterministic DEV-ONLY benign synthetic civilian specimens across `small_1k`, `medium_3k`, and `large_9k` (no holdout).
- `worker.py` / `runner.py` — Cold-subprocess worker with isolated `cwd`, opaque `problem.npz`, sanitized environment, 2-thread enforcement, file-backed logs, external deadline & aggregate process-group RSS watchdog, and `g0_protection_lock.json` verification.
- `profile.py` / `cli.py` — Passed/failed bottleneck profiler with Amdahl bounds and runnable CLI.

## CLI Usage

```bash
# Generate DEV-ONLY explicit meshes, exact Newton references, and protection lock (refuses overwrite)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src \
  python3 -m meshdynamics.general_mesh_research.cli generate-dev \
  --out-dir artifacts/general_mesh_v05/dev --timeout-s 120 --memory-cap-mb 3584

# Run certified 3-repeat interleaved cold-subprocess benchmark + bottleneck profile
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src \
  python3 -m meshdynamics.general_mesh_research.cli benchmark \
  --manifest-dir artifacts/general_mesh_v05/dev --repeats 3 --warmup 1 --seed 510701 \
  --expected-lock-sha256 1b9deaaa6c0bb64da217b22db236bca671766ad27d00505f76e9d51bc85f364d

# Verify integrity lock and prior v0.1-v0.4 immutability
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src \
  python3 -m meshdynamics.general_mesh_research.cli verify-integrity \
  --manifest-dir artifacts/general_mesh_v05/dev --strict-certification \
  --expected-lock-sha256 1b9deaaa6c0bb64da217b22db236bca671766ad27d00505f76e9d51bc85f364d

# Verify allowlisted adapter-only diff vs frozen v0.4 candidate.py
PYTHONPATH=src python3 -m meshdynamics.general_mesh_research.cli audit-incumbent
```

Full G0 report, per-case numbers, digests, and profiling analysis: [docs/v05_general_mesh_g0.md](../../../docs/v05_general_mesh_g0.md).
