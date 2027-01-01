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
| `cuda` | Requires `adaptive_p1_injected` or `v06_multilevel`, probes CUDA device and live free memory against `estimate_gpu_memory_bytes(...) + 512 MiB`, forces the multilevel GPU path, and **never** silently falls back to CPU. Raises `CudaUnavailableError`, `CudaOutOfMemoryError`, or `CudaRuntimeError` on failure (CLI exits with code `2` and writes no solution artifact). Verifies nonzero GPU kernel execution before reporting success. |
| `auto` | Deterministically selects CPU (without importing CuPy) for unsupported methods or `< 24,000` free DOFs. At/above `24,000` free DOFs, probes live free device memory via `memGetInfo()` (no hardcoded VRAM tier claim). If CUDA preflight declines, runs CPU and records the reason. If CUDA fails mid-solve with OOM/runtime error, cleans up GPU buffers and falls back to CPU **only** when host RSS is within `memory_cap_mb` and at least 25% of `timeout_s` remains; timeout exhaustion never falls back. Every decision, attempt list, fallback reason, and GPU kernel counter is recorded in `verification.json` under `"backend"`. |

## Measured evidence and honest limits

- **Production Phase 1 end-to-end CLI verification (Windows, RTX 4070 SUPER, 2 CPU threads)**:
  - Fresh 1,512-DOF smoke (`--mesh-dims 14 5 5`, `--backend cuda --hard-timeout-s 90 --hard-rss-cap-mib 4096`): passed `fem verify` (`gpu_assembly=50`, `gpu_residual=62`, `gpu_rho=50`, `resident_csr_reuse=16`, `max_res_abs_n=2.87e-9`).
  - Fresh 50,400-DOF bounded tapered coupon (`--backend auto` routed to CUDA vs `--backend cpu`, `--hard-timeout-s 180 --hard-rss-cap-mib 4096`): solver time **5.53 s** (`auto -> cuda`, `gpu_peak_pool_mib=306.0 MiB`) vs **20.24 s** (`cpu`), **3.66× solver-only speedup** (14.19 s vs 28.50 s full guarded child wall time including strict geometry preflight, independent verification, and export). Independent all-state parity across all 13 load states: max relative displacement difference **1.50e-16**, reaction **5.69e-15**, strain energy **3.32e-15**.
- **Prior isolated scaling research (`spectral_resident`, Windows RTX 4070 SUPER vs incumbent Core CPU)**:
  - Fresh holdouts (54k–116k free DOFs): **3.66×–4.65×** solver speedup vs Core CPU with `~1e-16` max relative displacement difference.
  - 247,500 free DOFs: **12.6×** vs Core CPU (39.6–39.8 s vs 502.1 s); 507,780 free DOFs: **13.7×** vs Core CPU (96.4–96.7 s vs 1,322.9 s), all 13 states independently reference-verified.
  - 1,025,640 free DOFs (1.935M tets): GPU solved and passed independent physical verification in **191.9 s** (`gpu_peak_pool_mib=4,627 MiB`); the incumbent Core CPU timed out at **2,460 s** (`stage_timeout_2460s`), so no CPU speedup ratio is claimed at 1M DOFs.
- **Important scope disclaimer**: The **13.7×** speedup compares the GPU `spectral_resident` backend against MeshDynamicsLab Core's own 2-thread CPU solver on synthetic neo-Hookean coupons. It is **not** a commercial FEM solver benchmark (Abaqus, Ansys, etc.) and is not an industrial certification.
- **Known limits**: First-order tetrahedra, homogeneous isotropic compressible neo-Hookean static elasticity, whole-node clamping, dead nodal loads; coarse dense Cholesky on GPU is guarded at `<= 4,000` coarse DOFs; NVIDIA CUDA on Windows/Linux only; process RSS watchdog is sampled, not an OS allocation quota.

## Reproducible verification commands

```powershell
# 1. Non-GPU CI-safe test suite (passes without CuPy or a GPU)
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
python -m pytest -o addopts="" -q tests/test_engineering_gpu_backend.py tests/test_gpu_strong_baselines.py tests/test_engineering_v08.py tests/test_engineering_quality.py

# 2. Opt-in real CUDA FP64 parity tests against CPU (fresh multi-topology meshes + CLI)
$env:MESHDYNAMICS_RUN_GPU_TESTS="1"
python -m pytest -o addopts="" -v tests/test_engineering_gpu_parity.py
```

## Phase 2: Bounded fresh-mesh strong-baseline comparison (separate from Phase 1)

`scripts/benchmark_gpu_strong_baselines.py` runs paired cold-subprocess comparisons on identical SHA-256-verified fresh synthetic meshes, canonical `SolverSettings(timeout_s=90.0, num_threads=2)`, and the same Windows host (Intel i5-13600KF with 2 BLAS threads, NVIDIA RTX 4070 SUPER 12 GiB, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, PyAMG 5.2.1, CuPy 14.3.0), with separated `solver_ms`, `outer_ms`, and parent-process `verify_ms` boundaries. All 13 load states per trial are checked independently.

| Fresh Case | Free DOFs | Classical Newton (`splu` COLAMD) | Tuned PyAMG 5.2.1 (SA + `splu` + GMRES) | Core CPU (`v08_p1_injected`) | Core GPU (`spectral_resident`) | PETSc / hypre | GPU vs PyAMG | GPU vs Core CPU | Max Rel Disp Diff |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `tapered-med` | 2,940 | 1,350 ms | 880 ms | **486 ms** | 3,387 ms | `NOT_RUN` | 0.26× | 0.14× | 6.85e-11 |
| `stepped-med` | 3,114 | 1,038 ms | 878 ms | **446 ms** | 1,474 ms | `NOT_RUN` | 0.60× | 0.30× | 1.16e-10 |
| `delaunay-med` | 2,031 | 673 ms | 589 ms | **236 ms** | 1,779 ms | `NOT_RUN` | 0.33× | 0.13× | 1.91e-10 |
| `tapered-28k` | 28,080 | TIMEOUT (>90 s) | 11,589 ms | 10,029 ms | **3,517 ms** | `NOT_RUN` | **3.29×** | **2.85×** | 3.30e-11 |
| `warped-26k` | 26,208 | TIMEOUT (98.7–100.3 s) | 11,146 ms | 9,431 ms | **3,702 ms** | `NOT_RUN` | **3.01×** | **2.55×** | 2.04e-12 |

- **What this shows**: Below `24,000` free DOFs, CPU direct LU (`Core CPU`) is strictly faster than both tuned PyAMG and GPU, confirming the conservative `GPU_AUTO_MIN_FREE_DOFS = 24,000` threshold in `backend="auto"`. At 26k–28k free DOFs, classical direct Newton exceeds the 90 s timeout while Core GPU solves 3.01×–3.29× faster than tuned PyAMG 5.2.1 and 2.55×–2.85× faster than Core CPU (and 7.40–7.57 s vs 11.87–12.32 s / 12.95–13.50 s on full cold-subprocess `outer_ms`).
- **PETSc / hypre**: `petsc4py` is not installed on this Windows host and is explicitly marked `NOT_RUN` in `manifest.json` and `summary.json`.
- **Reproduce**:
  ```powershell
  python scripts/benchmark_gpu_strong_baselines.py --out artifacts/phase2-strong-baselines --profile bounded --repeats 2 --timeout-s 90 --threads 2
  ```

