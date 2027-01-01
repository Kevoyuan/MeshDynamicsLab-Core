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
check = verify_solution(problem, output)
```

```bash
# Default CPU path (never imports CuPy)
meshdynamics fem solve --problem problem.npz --out-dir run-cpu --backend cpu

# Explicit FP64 CUDA path (fails closed with exit code 2 if CUDA unavailable or OOM)
meshdynamics fem solve --problem problem.npz --out-dir run-cuda --backend cuda --hard-timeout-s 120 --hard-rss-cap-mib 4096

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

### Phase 1 end-to-end CLI verification (Windows, RTX 4070 SUPER, 2 CPU threads)

- Fresh 1,512-DOF smoke (`--mesh-dims 14 5 5`, `--backend cuda --hard-timeout-s 90 --hard-rss-cap-mib 4096`): passed `fem verify` (`gpu_assembly=50`, `gpu_residual=62`, `gpu_rho=50`, `resident_csr_reuse=16`, `max_res_abs_n=2.87e-9`).
- Fresh 50,400-DOF bounded tapered coupon (`--backend auto` routed to CUDA vs `--backend cpu`, `--hard-timeout-s 180 --hard-rss-cap-mib 4096`):
  - Internal solver time (`solver.total_wall_ms`): **5.53 s** (`auto -> cuda`, `gpu_peak_pool_mib=306.0 MiB`) vs **20.24 s** (`cpu`), **3.66×** internal solver ratio.
  - Full guarded subprocess wall time (`resources.child_wall_ms`, including Python startup, CuPy/CUDA init, strict geometry preflight ~5.70 s, solve, independent verify ~1.84 s, and export): **14.19 s** (`auto -> cuda`) vs **28.50 s** (`cpu`), **2.01×** full cold pipeline ratio.
  - Independent all-state parity across all 13 load states: max relative displacement difference **1.50e-16**, reaction **5.69e-15**, strain energy **3.32e-15**.

### Prior isolated scaling research (`spectral_resident`, Windows RTX 4070 SUPER vs incumbent Core CPU)

Exact values verified from `artifacts/gpu-overnight-spectral/ledger.jsonl` (2 repeats per holdout/scaling case, 1 repeat at 1M DOFs; `solver_s` is solver-only from entry including CuPy import/setup; `outer_s` is full worker subprocess including independent check and I/O):

| Case | Free DOFs | Incumbent Core CPU `solver_s` | GPU `solver_s` (2 repeats) | Solver speedup vs Core CPU | GPU `outer_s` (2 repeats) | Max rel disp vs CPU ref |
|---|---:|---:|---:|---:|---:|---:|
| Holdout `rho_warped` | 54,288 | 26.91 s | 7.32 s / 7.36 s | 3.65×–3.67× | 10.14 s / 10.15 s | 1.62e-16 |
| Holdout `rho_stepped` | 72,285 | 30.74 s | 6.62 s / 6.66 s | 4.61×–4.65× | 10.15 s / 10.15 s | 2.98e-16 |
| Holdout `rho_taper` | 115,938 | 57.50 s | 13.40 s / 13.54 s | 4.25×–4.29× | 18.76 s / 19.27 s | 1.56e-16 |
| Scaling `250k` | 247,500 | 502.07 s | 39.65 s / 39.83 s | 12.61×–12.66× | 51.23 s / 51.23 s | 1.40e-9 |
| Scaling `500k` | 507,780 | 1,322.95 s | 96.43 s / 96.66 s | 13.69×–13.72× | 121.70 s / 122.17 s | 6.62e-11 |
| Scaling `million` | 1,025,640 | TIMED OUT (2,460 s) | 191.86 s | N/A (CPU timeout) | 247.37 s | N/A (physical pass) |

- **Important scope disclaimer**: The **13.7×** speedup compares the GPU `spectral_resident` backend against MeshDynamicsLab Core's own 2-thread CPU solver on synthetic neo-Hookean coupons. It is **not** a commercial FEM solver benchmark (Abaqus, Ansys, etc.) and is not an industrial certification.
- **Known limits**: First-order tetrahedra, homogeneous isotropic compressible neo-Hookean static elasticity, whole-node clamping, dead nodal loads; coarse dense Cholesky on GPU is guarded at `<= 4,000` coarse DOFs; NVIDIA CUDA on Windows/Linux only; process RSS watchdog is sampled, not an OS allocation quota.

## Phase 2: Bounded fresh-mesh strong-baseline comparison (separate from Phase 1)

`scripts/benchmark_gpu_strong_baselines.py` runs paired cold-subprocess comparisons on identical SHA-256-verified fresh synthetic meshes, canonical `SolverSettings(timeout_s=90.0, num_threads=2)`, and the same Windows host (Intel i5-13600KF with 2 OpenBLAS threads, NVIDIA RTX 4070 SUPER 12 GiB, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, PyAMG 5.2.1, CuPy 14.3.0).

**Timing boundaries**:
- **Internal solver time (`internal_solver_ms`)**: `output.total_wall_ms` inside the worker (solver engine + selector only; excludes geometry preflight, lazy CuPy import/CUDA probe, and session cleanup).
- **Call wall excluding preflight (`call_wall_ex_preflight_ms`)**: full solver API call wall minus `geometry_preflight_ms` (for GPU, includes lazy CuPy import, CUDA probe/init, kernels, copies, and cleanup). Recorded on all new runs; historical `artifacts/phase2-strong-baselines-20270101` below predates this separate field and reports matched `internal_solver_ms` and `outer_ms`.
- **Cold subprocess wall (`outer_ms`)**: full isolated subprocess lifetime including Python startup, imports, NPZ I/O, solve, and (for Core CPU/GPU via `solve_problem`) strict geometry preflight; parent-process independent verification (`verify_ms`) is excluded from `outer_ms`.

**Historical Phase 2 bounded run (`artifacts/phase2-strong-baselines-20270101`, 2 repeats/method, 90 s timeout + 15 s hard grace)**:
Reference solutions were verified Classical Newton on the 2k–3.1k cases and verified **PyAMG 5.2.1** (`v06_external_pyamg_sa_gmres`) on `tapered-28k` and `warped-26k` (where Classical Newton exceeded the 90 s timeout). `petsc_hypre` was **`NOT_RUN`** (`petsc4py_not_installed`).

| Fresh Case | Free DOFs | CPU Ref Used | Classical Newton (internal / outer) | Tuned PyAMG 5.2.1 (internal / outer) | Core CPU (internal / outer) | Core GPU (internal / outer) | GPU vs PyAMG (internal / outer) | GPU vs Core CPU (internal / outer) | Max Rel Disp Diff |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tapered-med` | 2,940 | Newton | 1.35 s / 1.89 s | 0.88 s / 1.47 s | **0.49 s / 1.26 s** | 3.39 s / 4.82 s | 0.26× / 0.30× | 0.14× / 0.26× | 6.85e-11 |
| `stepped-med` | 3,114 | Newton | 1.04 s / 1.57 s | 0.88 s / 1.47 s | **0.45 s / 1.22 s** | 1.47 s / 2.61 s | 0.60× / 0.56× | 0.30× / 0.47× | 1.16e-10 |
| `delaunay-med` | 2,031 | Newton | 0.67 s / 1.20 s | 0.59 s / 1.18 s | **0.24 s / 0.91 s** | 1.78 s / 2.83 s | 0.33× / 0.42× | 0.13× / 0.32× | 1.91e-10 |
| `tapered-28k` | 28,080 | PyAMG | TIMEOUT (>90 s) | 11.59 s / 12.32 s | 10.03 s / 13.50 s | **3.52 s / 7.40 s** | **3.29× / 1.67×** | **2.85× / 1.82×** | 3.30e-11 |
| `warped-26k` | 26,208 | PyAMG | TIMEOUT (98.7–100.3 s) | 11.15 s / 11.87 s | 9.43 s / 12.95 s | **3.70 s / 7.57 s** | **3.01× / 1.57×** | **2.55× / 1.71×** | 2.04e-12 |

- **Empirical scope**: On the tested 2k–3.1k free-DOF meshes, Core CPU won on both internal solver time and cold subprocess wall time. On the tested 26k–28k free-DOF meshes, Classical Newton exceeded the 90 s timeout while Core GPU outperformed both tuned PyAMG 5.2.1 and Core CPU on both internal solver time (`3.01×–3.29×` vs PyAMG, `2.55×–2.85×` vs Core CPU) and full cold subprocess wall time (`1.57×–1.67×` vs PyAMG, `1.71×–1.82×` vs Core CPU, even with strict geometry preflight included in Core GPU's `outer_ms`). The `24,000` free-DOF threshold in `backend="auto"` is a conservative routing policy; the intermediate ~4k–24k regime was not benchmarked here.

## Reproducible verification commands

```powershell
# 1. Non-GPU CI-safe test suite (passes without CuPy or a GPU)
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
python -m pytest -o addopts="" -q tests/test_engineering_gpu_backend.py tests/test_gpu_strong_baselines.py tests/test_engineering_v08.py tests/test_engineering_quality.py

# 2. Opt-in real CUDA FP64 parity tests against CPU (fresh multi-topology meshes + CLI)
$env:MESHDYNAMICS_RUN_GPU_TESTS="1"
python -m pytest -o addopts="" -v tests/test_engineering_gpu_parity.py

# 3. Phase 2 strong-baseline comparison
python scripts/benchmark_gpu_strong_baselines.py --out artifacts/phase2-strong-baselines --profile bounded --repeats 2 --timeout-s 90 --threads 2
```
