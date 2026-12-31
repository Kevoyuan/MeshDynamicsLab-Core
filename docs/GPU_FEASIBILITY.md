# RTX 4070 SUPER: deterministic FP64 FEM GPU feasibility

![Measured GPU linear diagnostics](assets/gpu_feasibility/gpu-performance.png)

## Scope and reproducibility

Public source base: MeshDynamicsLab-Core commit 675acb976d18bda37208e8462a0d5fc97f0b2a30; no production numerical code changed. Ordinary synthetic elastic coupons, no private or industrial data. Same exact FP64 sparse tangent, not an explicit impact solver. Windows, RTX 4070 SUPER 12 GB, driver 621.47, CUDA 13.5, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, CuPy 14.3.0 with isolated NVIDIA CUDA component wheels. CPU i5-13600KF; two numeric threads. GPU utilization returned to idle after the run. No system driver changes.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe "numpy==2.3.5" "scipy==1.17.0" "threadpoolctl==3.6.0" "cupy-cuda13x[ctk]==14.3.0"
$env:PYTHONPATH="src"
$env:OMP_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
.venv\Scripts\python.exe scripts\profile_gpu_operators.py --reverse --out operators-reverse-warm.json
.venv\Scripts\python.exe scripts\profile_gpu_linear.py --out linear-cg.json
```

Source: https://docs.cupy.dev/en/stable/install.html and https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ for the package/setup and transfer motivation; results measured on this PC.

## Sparse matrix-vector action

Same tangent on CPU CSC/CSR/BSR3 and GPU CSR, using the fastest CPU representation per case. 7 repeated batches of 64 resident actions; warmup 1.5 s per case in reverse-order replicate. GPU host-round-trip includes vector upload and result copy, not matrix upload; separate full matrix upload and numeric-value refresh measured. Maximum FP64 relative action discrepancy 2.81e-16. Smaller cases can lose to CPU; initial nonuniform GPU warm state caused order-dependent results at 20k DOF, so keep both raw reports rather than claiming one uniform GPU speed. FP32 action errors ~8e-8–9e-8, no precision downgrade.

| Free DOF | First run resident speedup | Reverse warm resident | Reverse warm vector round-trip | Full upload break-even matvecs |
|---:|---:|---:|---:|---:|
| 1,296 | 0.26x | 0.39x | 0.19x | none |
| 6,912 | 0.85x | 1.79x | 0.77x | 19.94 |
| 19,992 | 1.05x | 5.57x | 1.70x | 6.56 |
| 50,901 | 13.46x | 13.85x | 3.37x | 3.68 |

A 1024x1024 dense GPU matrix multiply yielded about 444 GFLOP/s FP64 vs 15,420 GFLOP/s FP32 in the initial run. FP64 relative error 1.12e-15, FP32 error 2.91e-7. This is diagnostic only and not FLOPS for the sparse or nonlinear solver.

## Actual linear systems: block-Jacobi CG

Same mild affine state exact tangent and actual nodal external load RHS. Same FP64 block-Jacobi preconditioner, fixed relative residual 1e-8, 5000-iteration cap; three interleaved repetitions per method. GPU total includes matrix/RHS/preconditioner transfer and result download; CPU uses CSR. Independent CPU recalculation of true residual and reference solution agreement. All 18/18 solves passed. The first 6912-DOF GPU solve also paid first-time CUDA initialization/JIT (3.54 s) and remains in raw results and min/max; median includes all three.

| DOF | CPU median total | GPU median total | Ratio CPU/GPU | Iterations CPU/GPU | Max GPU displacement discrepancy |
|---:|---:|---:|---:|---:|---:|
| 6,912 | 69.63 ms | 165.64 ms | 0.42x | 538/538 | 2.25e-13 |
| 19,992 | 350.18 ms | 252.92 ms | 1.38x | 848/848 | 4.23e-14 |
| 50,901 | 1791.68 ms | 553.86 ms | 3.23x | 1190/1190 | 5.70e-14 |

No claim of a GPU improvement for the existing adaptive nonlinear FEM solver. These systems use a simpler block-Jacobi CG, not the current CPU multilevel solver; direct CPU multilevel comparison and full trajectories remain to be tested.

## Next experimental gate

Explore a resident GPU multilevel V-cycle using the same P1 tangent, coarse spaces and pivots, device-resident sparse restriction/prolongation and smoother, plus preconditioner numerical refresh. Measure setup, data transfers, exact fine residual, iteration count, memory and total solve time. First reproduce each CPU V-cycle action / exact linear solve and compare against strong CPU multilevel on same input. Only if total time improves while gates remain unchanged, evaluate the 13-state nonlinear static path on fresh synthetic meshes. Preserve CPU fallback; small cases remain CPU; no automatic enable, no FP32 shortcut. Do not compare against the social-media impact result.

Raw evidence: [initial exploratory operator run](assets/gpu_feasibility/operators.json), [reverse-order warm operator rerun](assets/gpu_feasibility/operators-reverse-warm.json), [actual linear CG trials](assets/gpu_feasibility/linear-cg.json). The current script reproduces the reverse warm protocol; the initial run was collected before adding the fixed 1.5 s warmup. These CPU/GPU results are Windows-specific and must not be combined with Mac timings.
