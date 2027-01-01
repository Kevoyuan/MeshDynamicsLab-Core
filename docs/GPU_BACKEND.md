# Optional CUDA FP64 Backend (`spectral_resident`)

MeshDynamicsLab Core keeps the **CPU NumPy/SciPy solver as the untouched default** (`backend="cpu"`). An optional lazy CuPy FP64 backend (`spectral_resident`) accelerates the multilevel nonlinear static FEM path (`adaptive_p1_injected` and `v06_multilevel`) without changing physical equations, canonical tolerances, or the independent fresh-NumPy verification gate.

## Architecture and safety invariants

- **No global monkey-patching**: GPU element residual/energy/state, fused tangent assembly into resident CSR, GPU spectral-radius power iteration, and GPU Krylov/V-cycle solvers (`safeguarded_pcg`, `right_fgmres`) are injected via explicit per-solve callables on `_solve_v06_impl`. Module and class attributes are never mutated; concurrent solves do not share mutable solver state.
- **Lazy optional CuPy dependency**: `cupy` is never imported when `backend="cpu"` or when `backend="auto"` deterministically routes small problems (`< 24,000` free DOFs) or CPU-only methods (`v05_direct`, `adaptive_p0`) to CPU.
- **Exact FP64 only**: All GPU kernels use IEEE-754 `float64` (`--fmad=false`) and verify every Krylov solution against the exact CPU tangent residual `||K x - b||_2 <= tol`. No FP32 downgrade or relaxed threshold is used.
- **Fail-closed independent check**: Every CLI solve runs the independent fresh-NumPy checker (`verify_solution`) before writing `solution.npz`. Failed, timed-out, or memory-capped runs do not publish a solution artifact.

## Installation

Core CPU installs require no CUDA packages. For NVIDIA GPUs on Windows or Linux with CUDA 13.x (verified on Windows with CPython 3.12.16, `cupy-cuda13x[ctk]==14.3.0`, CUDA runtime 13.5, RTX 4070 SUPER 12 GiB):

```powershell
# Python >= 3.11 on Windows/Linux (cupy-cuda13x 14.3 constraint)
python -m pip install ".[cuda13,guard]"
# Or for CUDA 12.x toolkits (Python >= 3.10 on Windows/Linux):
python -m pip install ".[cuda12,guard]"
```

## API and CLI usage

```python
from meshdynamics.engineering import (
    CudaBackendError,
    probe_cuda_availability,
    solve_problem,
    verify_solution,
)

probe = probe_cuda_availability()
output = solve_problem(problem, backend="auto")  # "cpu" (default), "cuda", or "auto"
# Optional experimental GPU-resident preconditioner variant (default gpu_variant="spectral_resident"):
output_rp = solve_problem(problem, backend="cuda", gpu_variant="resident_precond")
check = verify_solution(problem, output)
```

```bash
# Default CPU path (never imports CuPy)
meshdynamics fem solve --problem problem.npz --out-dir run-cpu --backend cpu

# Explicit FP64 CUDA path (default --gpu-variant spectral_resident; fails closed with exit code 2 if unavailable or OOM)
meshdynamics fem solve --problem problem.npz --out-dir run-cuda --backend cuda --hard-timeout-s 120 --hard-rss-cap-mib 4096

# Opt-in experimental GPU-resident preconditioner variant (zero K/state D2H, GPU 3x3 block-Jacobi + GPU Galerkin/Cholesky)
meshdynamics fem solve --problem problem.npz --out-dir run-cuda-rp --backend cuda --gpu-variant resident_precond --hard-timeout-s 120 --hard-rss-cap-mib 4096

# Conservative auto routing (CPU below 24,000 free DOFs; validated CUDA at/above 24,000 free DOFs)
meshdynamics fem solve --problem problem.npz --out-dir run-auto --backend auto --hard-timeout-s 120 --hard-rss-cap-mib 4096

# Independent verification of any produced solution
meshdynamics fem verify --problem problem.npz --solution run-cuda/solution.npz
```

## Routing, memory guards, and fallback policy

| Requested backend | Behavior |
|---|---|
| `cpu` (default) | Runs the canonical CPU path; never imports CuPy. |
| `cuda` | Requires `adaptive_p1_injected` or `v06_multilevel`, probes CUDA device and live free memory against `estimate_gpu_memory_bytes(...) + 512 MiB`, forces the multilevel GPU path, and **never** falls back to CPU. Raises `CudaUnavailableError`, `CudaOutOfMemoryError`, `CudaDeviceRuntimeError`, `CudaNumericalError`, or `CudaFakeExecutionError` on failure (CLI exits with code `2` and writes no solution artifact). Enforces soft wall deadline across probe + solve and host RSS cap (`memory_cap_mb`) before and after solve. Verifies nonzero GPU kernel execution before reporting success. |
| `auto` | Conservative routing policy: selects CPU (without importing CuPy) for unsupported methods or `< 24,000` free DOFs (`HARD_NO_FINE_DIRECT_DOFS`). At/above `24,000` free DOFs, probes live free device memory via `memGetInfo()` (no hardcoded VRAM tier claim). If CUDA preflight declines, runs CPU within remaining time budget and records the reason. Mid-solve CPU fallback is allowed **only** for defined GPU device/memory faults (`AUTO_FALLBACK_EXCEPTIONS = (CudaOutOfMemoryError, CudaDeviceRuntimeError)`) when host RSS is within `memory_cap_mb` and at least 25% of `timeout_s` remains. **Never** falls back on GPU numerical non-convergence (`reported_converged=False`, preserved directly), `CudaNumericalError` (nonfinite tangent/direction), `CudaFakeExecutionError`, or `CudaTimeoutError`. Every decision, attempt list, fallback reason, and GPU kernel counter is recorded in `verification.json` under `"backend"`. |

## Measured evidence and honest limits

### Phase 1 & post-watchdog-hardening end-to-end CLI verification (Windows, RTX 4070 SUPER, 2 CPU threads)

- **Phase 1 initial production integration (pre-Phase-3 `spectral_resident`)**:
  - Fresh 1,512-DOF smoke (`--mesh-dims 14 5 5`, `--backend cuda --hard-timeout-s 90 --hard-rss-cap-mib 4096`): passed `fem verify` (`gpu_assembly=50`, `gpu_residual=62`, `gpu_rho=50`, `resident_csr_reuse=16`, `max_res_abs_n=2.87e-9`).
  - Fresh 50,400-DOF bounded tapered coupon (`--backend auto` routed to CUDA vs `--backend cpu`, `--hard-timeout-s 180 --hard-rss-cap-mib 4096`):
    - Internal solver time (`solver.total_wall_ms`): **5.53 s** (`auto -> cuda`, `gpu_peak_pool_mib=306.0 MiB`) vs **20.24 s** (`cpu`), **3.66×** internal solver ratio.
    - Full guarded subprocess wall time (`resources.child_wall_ms`, including Python startup, CuPy/CUDA init, strict geometry preflight ~5.70 s, solve, independent verify ~1.84 s, and export): **14.19 s** (`auto -> cuda`) vs **28.50 s** (`cpu`), **2.01×** full cold pipeline ratio.
    - Independent all-state parity across all 13 load states: max relative displacement difference **1.50e-16**, reaction **5.69e-15**, strain energy **3.32e-15**.
- **Final promoted backend + hardened process-tree watchdog (`--mesh-dims 12 4 4`, 900 free DOFs, `--backend cuda --hard-timeout-s 60 --hard-rss-cap-mib 4096`)**:
  - Passed `fem solve` and independent `fem verify` (`max_res_rel=2.38e-9`, `min_j_overall=0.9194`, `direct_coarse_uploads=7`, `lu_reconstruct_fallbacks=0`).
  - Process-tree watchdog telemetry confirmed full Windows venv launcher + worker child accounting (`max_tree_processes=2`, `rss_samples=67`, `sampled_tree_peak_rss_mib=527.02 MiB` vs `worker_peak_rss_mib=521.31 MiB`, `tree_termination_policy="psutil_process_tree"`, `tree_termination_survivors=0`).

### Prior pre-production scaling research (historical `spectral_resident`, Windows RTX 4070 SUPER vs incumbent Core CPU)

Historical isolated research measurements collected prior to production integration and prior to the Phase 3 `cand_b_gpu_cost_refresh` promotion (the large raw overnight research archive is not bundled in this source-only release; 2 repeats per holdout/scaling case, 1 repeat at 1M DOFs; `solver_s` is solver-only from entry including CuPy import/setup; `outer_s` is full worker subprocess including independent check and I/O):

| Case | Free DOFs | Incumbent Core CPU `solver_s` | GPU `solver_s` (2 repeats) | Solver speedup vs Core CPU | GPU `outer_s` (2 repeats) | Max rel disp vs CPU ref |
|---|---:|---:|---:|---:|---:|---:|
| Holdout `rho_warped` | 54,288 | 26.91 s | 7.32 s / 7.36 s | 3.65×–3.67× | 10.14 s / 10.15 s | 1.62e-16 |
| Holdout `rho_stepped` | 72,285 | 30.74 s | 6.62 s / 6.66 s | 4.61×–4.65× | 10.15 s / 10.15 s | 2.98e-16 |
| Holdout `rho_taper` | 115,938 | 57.50 s | 13.40 s / 13.54 s | 4.25×–4.29× | 18.76 s / 19.27 s | 1.56e-16 |
| Scaling `250k` | 247,500 | 502.07 s | 39.65 s / 39.83 s | 12.61×–12.66× | 51.23 s / 51.23 s | 1.40e-9 |
| Scaling `500k` | 507,780 | 1,322.95 s | 96.43 s / 96.66 s | 13.69×–13.72× | 121.70 s / 122.17 s | 6.62e-11 |
| Scaling `million` | 1,025,640 | TIMED OUT (2,460 s) | 191.86 s | N/A (CPU timeout) | 247.37 s | N/A (physical pass) |

- **Important scope disclaimer**: The **13.7×** speedup compares the GPU `spectral_resident` backend against MeshDynamicsLab Core's own 2-thread CPU solver on synthetic neo-Hookean coupons. It is **not** a commercial FEM solver benchmark (Abaqus, Ansys, etc.) and is not an industrial certification.
- **Known limits**: First-order tetrahedra, homogeneous isotropic compressible neo-Hookean static elasticity, whole-node clamping, dead nodal loads; coarse dense Cholesky on GPU is guarded at `<= 4,000` coarse DOFs; NVIDIA CUDA on Windows/Linux only. The CLI watchdog (`--hard-timeout-s`, `--hard-rss-cap-mib`) requires `psutil` (`guard` extra) for recursive process-tree RSS sampling (root launcher + descendants, reported separately from worker high-water `process_peak_rss_mib`) and process-tree termination; it is a sampled watchdog, not an OS-enforced allocation quota. On timeout-only runs without `psutil`, POSIX uses process-group termination while Windows can only terminate the direct child handle (`tree_termination_policy: "root_only_psutil_unavailable"`, no wrapper-descendant termination claim).

## Phase 2: Bounded fresh-mesh strong-baseline comparison (separate from Phase 1)

`scripts/benchmark_gpu_strong_baselines.py` runs paired cold-subprocess comparisons on identical SHA-256-verified fresh synthetic meshes, canonical `SolverSettings(timeout_s=90.0, num_threads=2)`, and the same Windows host (Intel i5-13600KF with 2 OpenBLAS threads, NVIDIA RTX 4070 SUPER 12 GiB, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, PyAMG 5.2.1, CuPy 14.3.0).

**Timing boundaries**:
- **Internal solver time (`internal_solver_ms`)**: `output.total_wall_ms` inside the worker (solver engine + selector only; excludes geometry preflight, lazy CuPy import/CUDA probe, and session cleanup).
- **Call wall excluding preflight (`call_wall_ex_preflight_ms`)**: full solver API call wall minus `geometry_preflight_ms` (for GPU, includes lazy CuPy import, CUDA probe/init, kernels, copies, and cleanup). Recorded on all new runs; the historical pre-Phase-3 bounded run below predates this separate field and reports matched `internal_solver_ms` and `outer_ms`.
- **Cold subprocess wall (`outer_ms`)**: full isolated subprocess lifetime including Python startup, imports, NPZ I/O, solve, and (for Core CPU/GPU via `solve_problem`) strict geometry preflight; parent-process independent verification (`verify_ms`) is excluded from `outer_ms`.

**Historical Phase 2 bounded run (pre-Phase-3 frozen `spectral_resident`, 2 repeats/method, 90 s timeout + 15 s hard grace; scrubbed machine-readable summary: [phase2-strong-baselines-historical.json](assets/gpu_backend_v09/phase2-strong-baselines-historical.json))**:
Measured prior to the Phase 3 `cand_b_gpu_cost_refresh` promotion. Reference solutions were verified Classical Newton on the 2k–3.1k cases and verified **PyAMG 5.2.1** (`v06_external_pyamg_sa_gmres`) on `tapered-28k` and `warped-26k` (where Classical Newton exceeded the 90 s timeout). `petsc_hypre` was **`NOT_RUN`** (`petsc4py_not_installed`).

| Fresh Case | Free DOFs | CPU Ref Used | Classical Newton (internal / outer) | Tuned PyAMG 5.2.1 (internal / outer) | Core CPU (internal / outer) | Core GPU (internal / outer) | GPU vs PyAMG (internal / outer) | GPU vs Core CPU (internal / outer) | Max Rel Disp Diff |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tapered-med` | 2,940 | Newton | 1.35 s / 1.89 s | 0.88 s / 1.47 s | **0.49 s / 1.26 s** | 3.39 s / 4.82 s | 0.26× / 0.30× | 0.14× / 0.26× | 6.85e-11 |
| `stepped-med` | 3,114 | Newton | 1.04 s / 1.57 s | 0.88 s / 1.47 s | **0.45 s / 1.22 s** | 1.47 s / 2.61 s | 0.60× / 0.56× | 0.30× / 0.47× | 1.16e-10 |
| `delaunay-med` | 2,031 | Newton | 0.67 s / 1.20 s | 0.59 s / 1.18 s | **0.24 s / 0.91 s** | 1.78 s / 2.83 s | 0.33× / 0.42× | 0.13× / 0.32× | 1.91e-10 |
| `tapered-28k` | 28,080 | PyAMG | TIMEOUT (>90 s) | 11.59 s / 12.32 s | 10.03 s / 13.50 s | **3.52 s / 7.40 s** | **3.29× / 1.67×** | **2.85× / 1.82×** | 3.30e-11 |
| `warped-26k` | 26,208 | PyAMG | TIMEOUT (98.7–100.3 s) | 11.15 s / 11.87 s | 9.43 s / 12.95 s | **3.70 s / 7.57 s** | **3.01× / 1.57×** | **2.55× / 1.71×** | 2.04e-12 |

- **Empirical scope**: On the tested 2k–3.1k free-DOF meshes, Core CPU won on both internal solver time and cold subprocess wall time. On the tested 26k–28k free-DOF meshes, Classical Newton exceeded the 90 s timeout while Core GPU outperformed both tuned PyAMG 5.2.1 and Core CPU on both internal solver time (`3.01×–3.29×` vs PyAMG, `2.55×–2.85×` vs Core CPU) and full cold subprocess wall time (`1.57×–1.67×` vs PyAMG, `1.71×–1.82×` vs Core CPU, even with strict geometry preflight included in Core GPU's `outer_ms`). The `24,000` free-DOF threshold in `backend="auto"` is a conservative routing policy; the intermediate ~4k–24k regime was not benchmarked here.

## Phase 3: Production GPU profiling, HL screening, and disjoint holdouts

Micro-profiling the pre-Phase-3 production FP64 CUDA backend at 50,400 and 104,652 free DOFs (scrubbed machine-readable summary: [phase3-hl-summary.json](assets/gpu_backend_v09/phase3-hl-summary.json)) showed that `gpu_build` consumed 16–18% of total internal solver time (`64.4 ms/call` CPU `L@U` sparse reconstruction + `46.9 ms/call` GPU dense `dense - dense.T` temporary), CuPy's `einsum` in `dinv` was `11.3×` slower than an exact FP64 CUDA 3×3 kernel, and CPU-calibrated `cost_ref=1.0` triggered premature Level-2 Galerkin refreshes on GPU. Previously rejected HL variants (`route`, `sync`, `route_sync`, `inverse` from prior exploratory screening) were not repeated.

Two isolated candidates were screened on fresh dev meshes (50,400 and 104,652 free DOFs, 2 interleaved cold repeats each, locked gate `>= 5%` median reduction, no case regression `> 10%`, 100% 13-state independent CPU reference parity; comparisons use matched `internal_solver_ms` and `call_wall_ex_preflight_ms` because `frozen_gpu` entered through `solve_problem` with strict geometry preflight while isolated candidates entered `_solve_v06_impl` directly):

- **`cand_a_fast_build_dinv`** (heuristic 1-vector LU consistency probe `lu.solve(K_c v) ≈ v` + sparse symmetry check to upload unshifted `K_c` directly — a preconditioner-only heuristic, not a mathematical proof, falling back to `L@U` reconstruction if shifted while keeping the exact outer Krylov and independent verification residual gates — plus exact FP64 `--fmad=false` `dinv3` kernel): **+10.90%** median internal reduction (`+10.63%` worst), **+10.65%** median call-wall reduction, `max_disp <= 1.79e-16`.
- **`cand_b_gpu_cost_refresh`** (`cand_a` + GPU-calibrated Level-2 Galerkin refresh cost multiplier `cost_ref=4.0`, preconditioner refresh schedule only; unchanged equations/tangent/tolerances/drift guards): **+23.98%** median internal reduction (`+22.02%` worst), **+23.05%** median call-wall reduction, `max_disp <= 9.33e-14`.

`cand_b_gpu_cost_refresh` was frozen (selection digest recorded in [phase3-hl-summary.json](assets/gpu_backend_v09/phase3-hl-summary.json)) and evaluated without tuning on 3 disjoint fresh holdout families (2 interleaved cold repeats each, independent 13-state Core CPU reference):

| Disjoint Holdout | Free DOFs | Core CPU ref (internal) | Frozen GPU (internal / call) | Promoted `cand_b` (internal / call) | Internal reduction | Call-wall reduction | Max rel disp vs CPU ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p3_hold_warped_53k` | 56,448 | 24.43 s | 5.24 s / 5.56 s | **4.41 s / 4.70 s** | **+15.83%** | **+15.40%** | 1.42e-12 |
| `p3_hold_stepped_65k` | 62,208 | 25.83 s | 5.49 s / 5.80 s | **4.46 s / 4.76 s** | **+18.76%** | **+17.94%** | 1.33e-11 |
| `p3_hold_taper_112k` | 112,860 | 55.83 s | 9.18 s / 9.52 s | **8.11 s / 8.43 s** | **+11.71%** | **+11.39%** | 1.62e-12 |

All 3 holdout families passed (`+15.83%` median internal / `+15.40%` median call-wall reduction, worst case `+11.71%` internal / `+11.39%` call-wall), and `cand_b_gpu_cost_refresh` was promoted into `src/meshdynamics/engineering/gpu_backend.py` (CPU config untouched).

## Phase 4: Bounded multi-regime physical verification scan (final promoted backend)

`scripts/verify_gpu_regime_scan.py` verifies the final promoted FP64 CUDA backend across 8 diverse regimes strictly within the existing homogeneous isotropic compressible neo-Hookean static P1 tetrahedral model (no new physical laws claimed; `petsc_hypre: NOT_RUN` as `petsc4py` is not installed). All 8/8 cases passed both independent physical checks and all-state CPU reference parity (scrubbed machine-readable summary: [phase4-regime-scan-summary.json](assets/gpu_backend_v09/phase4-regime-scan-summary.json)):

| Case | Regime (supported neo-Hookean static) | Free DOFs | `E` (Pa) / `nu` | CPU Ref | `min J` | Max `u/diag` | Krylov iters (FGMRES) | Max rel disp vs ref |
|---|---|---:|---|---|---:|---:|---:|---:|
| `near_incomp_nu045_taper` | Near-incompressible tapered | 2,940 | 1.2e5 / +0.45 | Newton | 0.956 | 0.443 | 858 (0) | 2.25e-10 |
| `near_incomp_nu048_stepped` | Extreme near-incompressible stepped | 2,076 | 2.0e5 / +0.48 | Newton | 0.983 | 0.184 | 950 (0) | 3.73e-11 |
| `auxetic_nu_neg020_delaunay` | Auxetic unstructured Delaunay | 1,521 | 2.5e5 / -0.20 | Newton | 0.885 | 0.299 | 576 (0) | 2.05e-10 |
| `stiff_20mpa_graded_schedule` | Stiff 20 MPa, 9-state graded path | 2,940 | 2.0e7 / +0.31 | Newton | 0.934 | 0.374 | 458 (0) | 2.46e-11 |
| `compression_lateral_warped` | Compression+shear, 7-state path | 2,940 | 2.4e5 / +0.33 | Newton | 0.925 | 0.364 | 298 (0) | 9.11e-11 |
| `slender_high_strain_taper` | Slender large bending | 2,592 | 2.2e5 / +0.30 | Newton | 0.912 | 0.617 | 1,002 (5) | 6.84e-10 |
| `combined_tension_twist_28k` | 28k warped tension+bending+twist | 28,080 | 3.1e5 / +0.34 | Core CPU | 0.910 | 0.343 | 621 (0) | 1.78e-11 |
| `near_incomp_nu045_26k_stepped` | 26k near-incompressible stepped | 25,734 | 1.8e5 / +0.45 | Core CPU | 0.933 | 0.295 | 559 (0) | 2.04e-11 |

- **Quantified limits**: Near-incompressibility (`nu=0.48`, `lam/mu=24`) and extreme slender finite bending (`u/diag=0.617`) substantially increase Krylov iterations (950–1,002) and coarse refreshes (22 at `nu=0.48`) or trigger GPU FGMRES handoffs (5 on slender bending), though all 8/8 maintained `<= 6.84e-10` relative displacement agreement across every load state. On the two moderate 26k–28k cases (warm in-process single runs, not cold subprocesses; for parity/regime coverage rather than cold-start benchmark claims), GPU solved in `2.63 s` vs `9.69 s` Core CPU (`3.69×` internal) and `3.17 s` vs `9.05 s` Core CPU (`2.86×` internal).

## Opt-in Experimental GPU Variant (`--gpu-variant resident_precond`)

An opt-in experimental GPU-resident preconditioner variant (`gpu_variant="resident_precond"`; default remains `backend="cpu"` and `gpu_variant="spectral_resident"`) plugs four exact FP64 (`--fmad=false`) primitives directly behind the existing `_MultilevelLinear` controller in `mechanisms.py` without changing the controller policy, forcing terms, equations, tolerances, line search, or verification gate:

1. **Device-resident deformation state & tangent**: keeps `(invt, c1)` and CSR `K.data` on GPU across residual/tangent/Krylov steps (`k_d2h_copies=0`, `state_d2h_copies=0`).
2. **GPU 3×3 block-Jacobi + exact Sylvester SPD check**: computes exact analytic 3×3 inverses on device; falls back fail-closed to CPU `eigh` preconditioner-only repair on non-SPD blocks and raises `CudaNumericalError` on nonfinite entries.
3. **Direct GPU block-aggregate Galerkin (`P0^T K P0`)**: writes directly into a dense `(nc, nc)` GPU buffer (zero cuSPARSE SpGEMM workspace; guarded at `nc <= 4,000` with VRAM headroom check).
4. **GPU dense Cholesky**: factors `K_c` on GPU with preconditioner-only regularized retry (eliminating wasted CPU `splu(K_c)`).

- **Tiny-grid dispatch & telemetry**: Below `RESIDENT_PRECOND_MIN_FREE_DOFS = 2048` free DOFs, `gpu_variant="resident_precond"` transparently delegates to `spectral_resident`. Every CLI `verification.json` records `backend.requested_gpu_variant`, `backend.effective_gpu_variant`, `backend.resident_precond_dispatch_reason`, `backend.active_backend`, `backend.fallback_occurred`, and `backend.fallback_reason`. Explicit `--backend cuda` never silently falls back to CPU; `--backend auto` retains the same budgeted device-fault-only fallback contract.

### Bounded disjoint holdout evaluation (`resident_precond` vs current GPU `spectral_resident`)

Measured on 6 fresh synthetic held-out meshes across 4 topology families (Windows, RTX 4070 SUPER 12 GiB, 2 CPU threads, 3 interleaved isolated subprocess rounds × cold-first and warm-repeat = **72 GPU trials + 3 fresh CPU references = 75 trajectories / 975 physical states**; scrubbed summary: [resident-precond-holdout-summary.json](assets/gpu_backend_v09/resident-precond-holdout-summary.json)). Both variants ran through the **identical public `solve_problem(...)` API path** including identical strict geometry preflight.

- **Independent verification (all 75 trajectories / 975 states passed)**: max relative displacement error **`7.1578e-10`** vs fresh CPU ref (`<= 2.33e-15` on `>50k` vs baseline GPU `spectral_resident`); max nonlinear relative residual **`1.41037e-8`** across all 75 trajectories under the independent physical checker gate (`6.953e-9` across the 72 GPU trials; distinct from the inner linear solver `1e-8` tolerance). **0 measured fallbacks, 0 timeouts**; GPU contention was not detected at pre/post sampled boundaries.
- **Aggregate `>50k` medians vs baseline GPU `spectral_resident`**: matched `solver_wall_ms` **-39.1% cold / -43.5% warm**; matched full API `call_wall_ms` (inclusive of identical strict geometry preflight on cold runs) **-15.2% cold / -43.4% warm**. No small-grid regression.

| Synthetic Holdout Case | Free DOFs | Cold `solver_wall_ms` (`base -> rp`) | Warm `solver_wall_ms` (`base -> rp`) | Cold API `call_wall_ms` (`base -> rp`) | Warm API `call_wall_ms` (`base -> rp`) | Max Rel Disp Err | GPU Pool (`base -> rp`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `small_tapered_4k` (CPU ref) | 4,992 | `1.493 -> 1.420 s` (-4.8%) | `1.305 -> 1.146 s` (-12.2%) | `2.207 -> 2.146 s` (-2.8%) | `1.306 -> 1.148 s` (-12.2%) | 6.57e-10 | `18 -> 26 MiB` |
| `small_delaunay_5k` (CPU ref) | 4,527 | `1.322 -> 1.170 s` (-11.5%) | `1.003 -> 0.905 s` (-9.7%) | `2.023 -> 1.870 s` (-7.5%) | `1.004 -> 0.907 s` (-9.7%) | 7.16e-10 | `17 -> 25 MiB` |
| `irregular_delaunay_14k` (CPU ref) | 12,369 | `1.955 -> 1.490 s` (-23.8%) | `1.669 -> 1.219 s` (-27.0%) | `3.635 -> 3.166 s` (-12.9%) | `1.671 -> 1.222 s` (-26.9%) | 2.94e-11 | `65 -> 101 MiB` |
| `holdout_stepped_58k` | 56,961 | `4.349 -> 2.662 s` (-38.8%) | `4.146 -> 2.343 s` (-43.5%) | `10.477 -> 8.804 s` (-16.0%) | `4.151 -> 2.348 s` (-43.4%) | 1.80e-15 | `248 -> 341 MiB` |
| `holdout_warped_68k` | 65,280 | `4.975 -> 3.026 s` (-39.2%) | `4.800 -> 2.702 s` (-43.7%) | `12.859 -> 10.910 s` (-15.2%) | `4.805 -> 2.708 s` (-43.6%) | 2.33e-15 | `251 -> 346 MiB` |
| `holdout_tapered_110k` | 109,440 | `8.112 -> 4.943 s` (-39.1%) | `8.129 -> 4.799 s` (-41.0%) | `21.770 -> 18.706 s` (-14.1%) | `8.139 -> 4.808 s` (-40.9%) | 7.49e-16 | `550 -> 770 MiB` |

- **Honest scope**: Baseline is the current GPU `spectral_resident` backend (not CPU, classical Newton, or commercial FEM). At 109,440 free DOFs, GPU memory pool increases from `550` to `770 MiB` (while host RSS drops `1,757 -> 1,598 MiB`). No `>250k` integration claims are made from this bounded holdout.

## Reproducible verification commands

```powershell
# 1. Non-GPU CI-safe test suite (passes without CuPy or a GPU)
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
python -m pytest -o addopts="" -q tests/test_engineering_gpu_backend.py tests/test_gpu_resident_preconditioner.py tests/test_gpu_strong_baselines.py tests/test_engineering_v08.py tests/test_engineering_quality.py tests/test_engineering_watchdog.py

# 2. Opt-in real CUDA FP64 parity tests against CPU (fresh multi-topology meshes + CLI)
$env:MESHDYNAMICS_RUN_GPU_TESTS="1"
python -m pytest -o addopts="" -v tests/test_engineering_gpu_parity.py tests/test_gpu_resident_preconditioner.py

# 3. Phase 2 strong-baseline comparison (writes local output directory)
python scripts/benchmark_gpu_strong_baselines.py --out phase2-strong-baselines --profile bounded --repeats 2 --timeout-s 90 --threads 2

# 4. Phase 4 bounded multi-regime physical verification scan (writes local output directory)
python scripts/verify_gpu_regime_scan.py --out phase4-regime-scan
```
