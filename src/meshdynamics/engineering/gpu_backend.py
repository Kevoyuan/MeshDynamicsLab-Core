"""Optional lazy CUDA (FP64) backend for the engineering FEM preview.

Implements the verified ``spectral_resident`` GPU multilevel acceleration using explicit
per-solve dependency injection seams (zero global module or class monkey-patching):

1. Exact FP64 fused element residual, strain energy, Jacobian and deformation state on GPU.
2. Exact FP64 fused element tangent assembly directly into resident GPU CSR values.
3. Exact FP64 GPU spectral-radius power recurrence reusing the resident GPU CSR operator.
4. Resident GPU 2/3-level V-cycle preconditioner reusing the device CSR matrix without
   redundant host-to-device re-uploads, paired with FP64 guarded GPU PCG and FP64 GPU
   right-FGMRES (CGS2 Arnoldi) verified against the exact CPU tangent residual.

CPU remains the untouched default backend. CuPy is imported lazily only when CUDA is
explicitly requested or conservatively validated by ``backend="auto"``.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from ..adaptive_solver_research.candidate import (
    V07_MULTILEVEL_CONFIG,
    V07_MULTILEVEL_DELEGATE_NAME,
)
from ..adaptive_solver_research.p1_injected import (
    V08_P1_INJECTED_METHOD,
    fused_cache_factory,
    injected_diag_inverse,
)
from ..adaptive_solver_research.selector import (
    POLICY_ALG,
    ROUTE_V06_MULTILEVEL,
    select_route,
)
from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..multilevel_research import hierarchy as H
from ..multilevel_research.candidate import FROZEN_V06_CANDIDATE_NAME, FROZEN_V06_CONFIG
from ..multilevel_research.krylov import KrylovResult
from ..multilevel_research.mechanisms import _solve_v06_impl

DEFAULT_BACKEND = "cpu"
BACKEND_CHOICES: Tuple[str, ...] = ("cpu", "cuda", "auto")
GPU_SUPPORTED_METHODS: Tuple[str, ...] = ("adaptive_p1_injected", "v06_multilevel")
GPU_VARIANT_NAME = "spectral_resident"
DEFAULT_GPU_VARIANT = GPU_VARIANT_NAME
GPU_VARIANT_RESIDENT_PRECOND = "resident_precond"
GPU_VARIANT_CHOICES: Tuple[str, ...] = (GPU_VARIANT_NAME, GPU_VARIANT_RESIDENT_PRECOND)
# Deterministic general minimum free-DOF threshold for opt-in resident_precond dispatch,
# calibrated strictly on Phase B development meshes: at 4.2k-4.7k DOFs resident_precond
# already beats spectral_resident by 9-14% warm / 13-25% cold inside _MultilevelLinear,
# while below 2048 DOFs (<~680 nodes, <0.5 MB tangent) tiny grids retain the exact baseline
# spectral_resident path transparently.
RESIDENT_PRECOND_MIN_FREE_DOFS = 2048

# Conservative deterministic auto-routing threshold: matches HARD_NO_FINE_DIRECT_DOFS so
# auto mode only attempts CUDA in the multilevel regime where GPU amortizes launch/transfer
# overhead, leaving small direct-LU problems on CPU without importing CuPy.
GPU_AUTO_MIN_FREE_DOFS = 24000
MIN_DEVICE_HEADROOM_BYTES = 512 * 1024 * 1024  # 512 MiB conservative safety headroom
COARSE_DENSE_MAX_DOFS = 4000
AUTO_FALLBACK_MIN_REMAINING_FRACTION = 0.25
# GPU-calibrated Level-2 Galerkin refresh cost multiplier (preconditioner refresh schedule
# only; reflects higher T_galerkin_refresh / T_gpu_krylov_iter ratio on GPU. Verified in
# Phase 3 dev + disjoint holdouts: +15.8% median internal / +15.4% call-wall reduction).
GPU_GALERKIN_COST_REF = 4.0


class CudaBackendError(RuntimeError):
    """Base error for explicit CUDA backend availability, memory, or runtime failures."""


class CudaUnavailableError(CudaBackendError):
    """Raised when CUDA/CuPy is unavailable, unsupported for a method, or has no device."""


class CudaOutOfMemoryError(CudaBackendError):
    """Raised when free GPU memory fails conservative guards or CUDA reports OOM."""


class CudaRuntimeError(CudaBackendError):
    """Base error for GPU runtime, numerical, or execution-integrity failures."""


class CudaDeviceRuntimeError(CudaRuntimeError):
    """Raised when a CUDA/CuPy driver, kernel-launch, or library runtime fault occurs."""


class CudaNumericalError(CudaRuntimeError):
    """Raised on nonfinite GPU operator/direction or symmetry violation (never masked by fallback)."""


class CudaFakeExecutionError(CudaRuntimeError):
    """Raised when a GPU solve completes with iterations but zero real GPU kernel calls."""


class CudaTimeoutError(CudaBackendError):
    """Raised when the per-solve wall-time budget expires during GPU execution."""


# Only defined device/memory runtime faults may trigger auto CPU fallback (never numerical
# non-convergence, nonfinite numerical errors, timeouts, or missing GPU kernel execution).
AUTO_FALLBACK_EXCEPTIONS = (CudaOutOfMemoryError, CudaDeviceRuntimeError)


@dataclass(frozen=True)
class CudaProbeResult:
    """Result of a lazy, non-mutating CUDA environment and free-memory check."""

    available: bool
    reason: str
    device_id: Optional[int] = None
    device_name: Optional[str] = None
    cuda_runtime_version: Optional[int] = None
    cupy_version: Optional[str] = None
    free_bytes: Optional[int] = None
    total_bytes: Optional[int] = None
    estimated_required_bytes: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        mib = float(1024 * 1024)
        return {
            "available": bool(self.available),
            "reason": self.reason,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "cuda_runtime_version": self.cuda_runtime_version,
            "cupy_version": self.cupy_version,
            "free_mib": None if self.free_bytes is None else float(self.free_bytes) / mib,
            "total_mib": None if self.total_bytes is None else float(self.total_bytes) / mib,
            "estimated_required_mib": (
                None if self.estimated_required_bytes is None else float(self.estimated_required_bytes) / mib
            ),
        }


# Exact FP64 CUDA kernels verified in scripts/profile_gpu_fused_assembly.py and
# scripts/benchmark_gpu_nonlinear_scaling_v3.py.
_FUSED_TANGENT_CUDA = r"""
extern "C" __global__ void assemble(
    const int n,
    const int* e,
    const int* aa,
    const int* bb,
    const int* direct,
    const int* mirror,
    const double* g,
    const double* vols,
    const double* c1,
    const double* gg,
    const double mu,
    const double lam,
    double* out
) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    int t = e[k];
    int a = aa[k];
    int b = bb[k];
    const double* ga = g + 12 * t + 3 * a;
    const double* gb = g + 12 * t + 3 * b;
    double vlam = vols[t] * lam;
    double vc1 = vols[t] * c1[t];
    double dd = mu * gg[16 * t + 4 * a + b];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            int q = 9 * k + 3 * i + j;
            double val = (vlam * ga[i]) * gb[j] - (vc1 * gb[i]) * ga[j] + (i == j ? dd : 0.0);
            atomicAdd(out + direct[q], val);
            int m = mirror[q];
            if (m >= 0) atomicAdd(out + m, val);
        }
    }
}
"""

_FUSED_RESIDUAL_CUDA = r"""
extern "C" __global__ void residual(
    const int ne,
    const int* cells,
    const double* g,
    const double* vg,
    const double* vol,
    const double* u,
    const double mu,
    const double lam,
    double* det,
    double* en,
    double* invt,
    double* c1,
    double* force
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ne) return;
    const int* ids = cells + 4 * t;
    const double* G = g + 12 * t;
    const double* VG = vg + 12 * t;
    double F[9], C[9], P[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double v = 0.0;
            for (int a = 0; a < 4; a++) {
                v += u[3 * ids[a] + i] * G[3 * a + j];
            }
            F[3 * i + j] = v + (i == j ? 1.0 : 0.0);
        }
    }
    C[0] = F[4] * F[8] - F[5] * F[7];
    C[1] = F[5] * F[6] - F[3] * F[8];
    C[2] = F[3] * F[7] - F[4] * F[6];
    C[3] = F[2] * F[7] - F[1] * F[8];
    C[4] = F[0] * F[8] - F[2] * F[6];
    C[5] = F[1] * F[6] - F[0] * F[7];
    C[6] = F[1] * F[5] - F[2] * F[4];
    C[7] = F[2] * F[3] - F[0] * F[5];
    C[8] = F[0] * F[4] - F[1] * F[3];
    double J = F[0] * C[0] + F[1] * C[1] + F[2] * C[2];
    det[t] = J;
    if (!isfinite(J) || J <= 0.0) {
        en[t] = 0.0;
        c1[t] = 0.0;
        return;
    }
    double lj = log(J);
    double ce = lam * lj - mu;
    double safe = fabs(J) > 1.0e-30 ? J : 1.0;
    c1[t] = ce;
    double i1 = 0.0;
    for (int k = 0; k < 9; k++) {
        double a = C[k] / safe;
        invt[9 * t + k] = a;
        P[k] = mu * F[k] + ce * a;
        i1 += F[k] * F[k];
    }
    en[t] = vol[t] * (0.5 * mu * (i1 - 3.0) - mu * lj + 0.5 * lam * (lj * lj));
    for (int a = 0; a < 4; a++) {
        for (int i = 0; i < 3; i++) {
            double f = 0.0;
            for (int j = 0; j < 3; j++) {
                f += VG[3 * a + j] * P[3 * i + j];
            }
            atomicAdd(force + 3 * ids[a] + i, f);
        }
    }
}
"""


_DINV3_CUDA = r"""
extern "C" __global__ void dinv3(
    const int n_nodes,
    const double* d,
    const double* v,
    double* out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const double* dm = d + 9 * i;
    const double* vi = v + 3 * i;
    double* oi = out + 3 * i;
    oi[0] = dm[0] * vi[0] + dm[1] * vi[1] + dm[2] * vi[2];
    oi[1] = dm[3] * vi[0] + dm[4] * vi[1] + dm[5] * vi[2];
    oi[2] = dm[6] * vi[0] + dm[7] * vi[1] + dm[8] * vi[2];
}
"""

# Exact FP64 CUDA kernel: gather 3x3 nodal diagonal blocks directly from resident CSR K.data,
# check exact Sylvester SPD criterion (a00>0, c22>0, det>0, all finite), and compute exact
# analytic 3x3 inverse directly into inv_blks (zero host transfer when all blocks are SPD).
_CSR_DIAG3_INV_CUDA = r"""
extern "C" __global__ void csr_diag3_inv(
    const int n_nodes,
    const double* k_data,
    const int* slots,
    double* raw_blks,
    double* inv_blks,
    int* non_spd_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const int* sl = slots + 9 * i;
    double b[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int s = sl[k];
        b[k] = (s >= 0) ? k_data[s] : 0.0;
    }
    double a00 = b[0];
    double a11 = b[4];
    double a22 = b[8];
    double a01 = 0.5 * (b[1] + b[3]);
    double a02 = 0.5 * (b[2] + b[6]);
    double a12 = 0.5 * (b[5] + b[7]);
    double* rb = raw_blks + 9 * i;
    rb[0] = a00; rb[1] = a01; rb[2] = a02;
    rb[3] = a01; rb[4] = a11; rb[5] = a12;
    rb[6] = a02; rb[7] = a12; rb[8] = a22;

    double c00 = a11 * a22 - a12 * a12;
    double c01 = -(a01 * a22 - a12 * a02);
    double c02 = a01 * a12 - a11 * a02;
    double c11 = a00 * a22 - a02 * a02;
    double c12 = -(a00 * a12 - a01 * a02);
    double c22 = a00 * a11 - a01 * a01;
    double det = a00 * c00 + a01 * c01 + a02 * c02;

    bool ok = isfinite(a00) && isfinite(a11) && isfinite(a22)
           && isfinite(a01) && isfinite(a02) && isfinite(a12)
           && isfinite(det) && (a00 > 0.0) && (c22 > 0.0) && (det > 0.0);
    double* ib = inv_blks + 9 * i;
    if (!ok) {
        atomicExch(non_spd_flag, 1);
        #pragma unroll
        for (int k = 0; k < 9; ++k) ib[k] = 0.0;
        return;
    }
    double inv_det = 1.0 / det;
    ib[0] = c00 * inv_det; ib[1] = c01 * inv_det; ib[2] = c02 * inv_det;
    ib[3] = c01 * inv_det; ib[4] = c11 * inv_det; ib[5] = c12 * inv_det;
    ib[6] = c02 * inv_det; ib[7] = c12 * inv_det; ib[8] = c22 * inv_det;
}
"""

# Exact FP64 CUDA kernel: direct disjoint-aggregate Galerkin K_c = P0^T K P0 into dense (nc, nc)
# GPU buffer (zero cuSPARSE SpGEMM workspace; valid for any disjoint tentative P0 with width <= 6).
_GALERKIN_BLOCK_AGG_CUDA = r"""
extern "C" __global__ void galerkin_block_agg_fp64(
    const int n_dofs,
    const int nc,
    const int* indptr,
    const int* indices,
    const double* k_data,
    const double* q_node,
    const int* node_col_off,
    const int* node_col_k,
    double* kc_dense
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_dofs) return;
    int i = r / 3;
    int dr = r - 3 * i;
    int ci0 = node_col_off[i];
    int ki = node_col_k[i];
    const double* qi = q_node + (size_t)18 * (size_t)i + 6 * dr;

    int seen_cj0[4];
    int seen_kj[4];
    double acc[4][6];
    int n_seen = 0;

    int p0 = indptr[r];
    int p1 = indptr[r + 1];
    for (int p = p0; p < p1; ++p) {
        int c = indices[p];
        double val = k_data[p];
        if (val == 0.0) continue;
        int j = c / 3;
        int dc = c - 3 * j;
        int cj0 = node_col_off[j];
        int kj = node_col_k[j];
        const double* qj = q_node + (size_t)18 * (size_t)j + 6 * dc;

        int slot = -1;
        for (int s = 0; s < n_seen; ++s) {
            if (seen_cj0[s] == cj0) {
                slot = s;
                break;
            }
        }
        if (slot >= 0) {
            for (int b = 0; b < kj; ++b) {
                acc[slot][b] += val * qj[b];
            }
        } else if (n_seen < 4) {
            slot = n_seen++;
            seen_cj0[slot] = cj0;
            seen_kj[slot] = kj;
            for (int b = 0; b < kj; ++b) {
                acc[slot][b] = val * qj[b];
            }
        } else {
            for (int a = 0; a < ki; ++a) {
                double qia_val = qi[a] * val;
                double* row_dst = kc_dense + (size_t)(ci0 + a) * (size_t)nc + cj0;
                for (int b = 0; b < kj; ++b) {
                    atomicAdd(row_dst + b, qia_val * qj[b]);
                }
            }
        }
    }

    for (int s = 0; s < n_seen; ++s) {
        int cj0 = seen_cj0[s];
        int kj = seen_kj[s];
        for (int a = 0; a < ki; ++a) {
            double qia = qi[a];
            double* row_dst = kc_dense + (size_t)(ci0 + a) * (size_t)nc + cj0;
            for (int b = 0; b < kj; ++b) {
                atomicAdd(row_dst + b, qia * acc[s][b]);
            }
        }
    }
}
"""


def validate_gpu_variant(gpu_variant: str) -> str:
    """Validate optional GPU variant name (fail closed on unknown values)."""
    if not isinstance(gpu_variant, str) or gpu_variant not in GPU_VARIANT_CHOICES:
        raise ValueError(
            f"Unknown gpu_variant: {gpu_variant!r}. Expected one of {list(GPU_VARIANT_CHOICES)}."
        )
    return gpu_variant


def build_csr_diag3_slots(indptr: np.ndarray, indices: np.ndarray, n_dofs: int) -> np.ndarray:
    """Vectorized symbolic map: for each free node i and (r,c) in 3x3, CSR data index or -1."""
    if n_dofs < 0 or n_dofs % 3 != 0:
        raise ValueError(f"Expected non-negative n_dofs multiple of 3, got {n_dofs}")
    indptr_i = np.asarray(indptr, dtype=np.int64)
    indices_i = np.asarray(indices, dtype=np.int64)
    if indptr_i.ndim != 1 or indptr_i.size != n_dofs + 1:
        raise ValueError(f"indptr length mismatch: expected {n_dofs + 1}, got {indptr_i.size}")
    if int(indptr_i[-1]) != int(indices_i.size):
        raise ValueError(f"CSR indptr[-1]={int(indptr_i[-1])} != indices.size={int(indices_i.size)}")
    n_fn = n_dofs // 3
    slots = np.full((n_fn, 9), -1, dtype=np.int32)
    if indices_i.size == 0 or n_fn == 0:
        return np.ascontiguousarray(slots, dtype=np.int32)
    row_counts = np.diff(indptr_i)
    if np.any(row_counts < 0):
        raise ValueError("CSR indptr must be non-decreasing")
    rows = np.repeat(np.arange(n_dofs, dtype=np.int64), row_counts)
    node_r = rows // 3
    node_c = indices_i // 3
    mask = (node_r == node_c) & (indices_i >= 0) & (indices_i < n_dofs)
    if np.any(mask):
        pos = np.flatnonzero(mask)
        r_sub = rows[pos]
        c_sub = indices_i[pos]
        slots[node_r[pos], (r_sub % 3) * 3 + (c_sub % 3)] = pos.astype(np.int32)
    return np.ascontiguousarray(slots, dtype=np.int32)


def cpu_csr_diag3_inv_sylvester(
    k_csr: sparse.csr_matrix, slots: np.ndarray
) -> Tuple[np.ndarray, bool]:
    """Exact CPU reference mirror of _CSR_DIAG3_INV_CUDA (used for CPU tests and fallback)."""
    k_c = k_csr.tocsr()
    data = np.asarray(k_c.data, dtype=np.float64)
    n_fn = int(slots.shape[0])
    blks = np.zeros((n_fn, 9), dtype=np.float64)
    valid = slots >= 0
    blks[valid] = data[slots[valid]]
    b = blks.reshape(n_fn, 3, 3)
    b = 0.5 * (b + np.swapaxes(b, 1, 2))
    a00, a11, a22 = b[:, 0, 0], b[:, 1, 1], b[:, 2, 2]
    a01, a02, a12 = b[:, 0, 1], b[:, 0, 2], b[:, 1, 2]
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    ok_all = bool(
        np.all(np.isfinite(b))
        and np.all(np.isfinite(det))
        and np.all(a00 > 0.0)
        and np.all(c22 > 0.0)
        and np.all(det > 0.0)
    )
    if ok_all:
        inv_det = 1.0 / det
        inv = np.empty((n_fn, 3, 3), dtype=np.float64)
        inv[:, 0, 0] = c00 * inv_det
        inv[:, 0, 1] = c01 * inv_det
        inv[:, 0, 2] = c02 * inv_det
        inv[:, 1, 0] = c01 * inv_det
        inv[:, 1, 1] = c11 * inv_det
        inv[:, 1, 2] = c12 * inv_det
        inv[:, 2, 0] = c02 * inv_det
        inv[:, 2, 1] = c12 * inv_det
        inv[:, 2, 2] = c22 * inv_det
        return np.ascontiguousarray(inv, dtype=np.float64), True
    if not np.all(np.isfinite(b)):
        raise ValueError("nonfinite_diagonal_blocks")
    ev, vecs = np.linalg.eigh(b)
    if not np.all(np.isfinite(ev)):
        raise ValueError("nonfinite_diagonal_blocks")
    lam_max = float(np.max(np.abs(ev))) if ev.size else 1.0
    ev_fixed = np.maximum(np.abs(ev), 1.0e-6 * max(lam_max, 1.0e-300))
    b_spd = (vecs * ev_fixed[:, None, :]) @ np.swapaxes(vecs, 1, 2)
    return np.ascontiguousarray(np.linalg.inv(b_spd), dtype=np.float64), False


def pack_tentative_prolongator_blocks(
    p0: sparse.spmatrix,
    agg: np.ndarray,
    col_off: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack disjoint-aggregate tentative prolongator P0 into dense per-node (n_fn, 3, 6) blocks."""
    agg_i = np.asarray(agg, dtype=np.int64)
    col_off_i = np.asarray(col_off, dtype=np.int64)
    n_fn = int(agg_i.size)
    if int(p0.shape[0]) != 3 * n_fn:
        raise ValueError(f"P0 row count {p0.shape[0]} != 3 * n_fn ({3 * n_fn})")
    node_col_off = np.ascontiguousarray(col_off_i[agg_i], dtype=np.int32)
    node_col_k = np.ascontiguousarray(col_off_i[agg_i + 1] - col_off_i[agg_i], dtype=np.int32)
    if n_fn > 0 and (int(node_col_k.min()) < 1 or int(node_col_k.max()) > 6):
        raise ValueError(f"Expected per-aggregate width in [1, 6], got [{node_col_k.min()}, {node_col_k.max()}]")
    coo = p0.tocsr().tocoo()
    nodes = coo.row // 3
    d_idx = coo.row % 3
    local_c = coo.col - node_col_off[nodes]
    if local_c.size > 0 and (np.any(local_c < 0) or np.any(local_c >= node_col_k[nodes])):
        raise ValueError("prolongator_not_disjoint_block_aggregate")
    q_node = np.zeros((n_fn, 3, 6), dtype=np.float64)
    q_node[nodes, d_idx, local_c] = coo.data
    return np.ascontiguousarray(q_node, dtype=np.float64), node_col_off, node_col_k, int(p0.shape[1])


def cpu_galerkin_block_agg(
    k_csr: sparse.csr_matrix,
    q_node: np.ndarray,
    node_col_off: np.ndarray,
    node_col_k: np.ndarray,
    nc: int,
) -> np.ndarray:
    """Exact CPU reference mirror of _GALERKIN_BLOCK_AGG_CUDA + symmetrization."""
    k_c = k_csr.tocsr()
    n_dofs = int(k_c.shape[0])
    indptr = k_c.indptr
    indices = k_c.indices
    data = np.asarray(k_c.data, dtype=np.float64)
    kc = np.zeros((nc, nc), dtype=np.float64)
    for r in range(n_dofs):
        i = r // 3
        dr = r - 3 * i
        ci0 = int(node_col_off[i])
        ki = int(node_col_k[i])
        qi = q_node[i, dr, :ki]
        seen: Dict[int, Tuple[int, np.ndarray]] = {}
        for p in range(int(indptr[r]), int(indptr[r + 1])):
            val = float(data[p])
            if val == 0.0:
                continue
            c = int(indices[p])
            j = c // 3
            dc = c - 3 * j
            cj0 = int(node_col_off[j])
            kj = int(node_col_k[j])
            qj = q_node[j, dc, :kj]
            entry = seen.get(cj0)
            if entry is not None:
                acc_arr = entry[1]
                acc_arr += val * qj
            elif len(seen) < 4:
                seen[cj0] = (kj, (val * qj).copy())
            else:
                kc[ci0 : ci0 + ki, cj0 : cj0 + kj] += np.outer(qi * val, qj)
        for cj0, (kj, acc) in seen.items():
            kc[ci0 : ci0 + ki, cj0 : cj0 + kj] += np.outer(qi, acc)
    return np.ascontiguousarray(0.5 * (kc + kc.T), dtype=np.float64)


class _DeviceStateHandle:
    """Opaque device-resident (invt, c1) state handle avoiding per-eval D2H/H2D round-trips."""

    def __init__(self, invt_dev: Any, c1_dev: Any) -> None:
        self.invt_dev = invt_dev
        self.c1_dev = c1_dev
        self._host_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def as_host(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._host_cache is None:
            self._host_cache = (self.invt_dev.get(), self.c1_dev.get())
        return self._host_cache

    def __iter__(self):
        return iter(self.as_host())


class _GpuDiagHandle:
    """Device-resident 3x3 block-Jacobi inverse handle with Sylvester SPD check metadata."""

    blocks_spd_checked = True

    def __init__(self, d_dev: Any, n_fn: int, all_spd: bool) -> None:
        self.d_dev = d_dev
        self.n_fn = int(n_fn)
        self.shape = (self.n_fn, 3, 3)
        self.all_spd = bool(all_spd)


class _GpuVectorHandle:
    """Device-resident FP64 vector handle avoiding per-step v_rho host transfers."""

    def __init__(self, v_dev: Any) -> None:
        self.v_dev = v_dev


class _ResidentTangentProxy:
    """Lightweight tangent proxy keeping CSR K.data resident on GPU (zero K D2H)."""

    def __init__(self, shape: Tuple[int, int], nnz: int, matvec_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self.shape = shape
        self.nnz = int(nnz)
        self.data = None
        self._matvec_fn = matvec_fn

    def dot(self, v: np.ndarray) -> np.ndarray:
        return self._matvec_fn(v)


def _sparse_symmetry_ok(mat: sparse.spmatrix, tol: float = 1.0e-12) -> bool:
    """Exact sparse symmetry check without allocating a dense matrix temporary."""
    csr = mat.tocsr()
    if csr.nnz == 0:
        return True
    diff = (csr - csr.T).tocsr()
    if diff.nnz == 0:
        return True
    max_abs = float(np.max(np.abs(csr.data)))
    max_diff = float(np.max(np.abs(diff.data)))
    return math.isfinite(max_diff) and max_diff <= tol * max(max_abs, 1.0e-300)


def _coarse_matches_lu(coarse_mat: sparse.spmatrix, lu: Any, tol: float = 1.0e-9) -> bool:
    """Fast O(nnz) single-vector heuristic consistency probe for unshifted SuperLU factors.

    This is a preconditioner-only consistency heuristic (not a mathematical proof of matrix
    identity). Any mismatch falls back to exact ``(lu.L @ lu.U)[perm_r, :][:, perm_c]``
    reconstruction, while the outer Krylov solver and independent verifier always enforce the
    exact unshifted tangent residual ``||K x - b||_2 <= tol``.
    """
    n = int(coarse_mat.shape[0])
    if n == 0:
        return True
    v = np.random.default_rng(20270601).standard_normal(n)
    v /= max(float(np.linalg.norm(v)), 1.0e-300)
    try:
        w = lu.solve(coarse_mat @ v)
    except Exception:
        return False
    if not np.all(np.isfinite(w)):
        return False
    return float(np.linalg.norm(w - v)) <= tol


def validate_backend_name(backend: str) -> str:
    if not isinstance(backend, str) or backend not in BACKEND_CHOICES:
        raise ValueError(f"Unknown backend: {backend!r}. Available: {list(BACKEND_CHOICES)}")
    return backend


def estimate_gpu_memory_bytes(
    n_nodes: int,
    n_tets: int,
    n_free_dofs: int,
    *,
    csc_nnz: Optional[int] = None,
    fgmres_restart: int = 50,
) -> int:
    """Conservative device memory footprint estimate (bytes) derived from mesh dimensions.

    No hardcoded GPU VRAM tier is assumed; callers compare this estimate plus
    ``MIN_DEVICE_HEADROOM_BYTES`` against live ``memGetInfo()`` free bytes.
    """
    nnz = int(csc_nnz) if csc_nnz is not None else max(int(n_free_dofs) * 60, 1)
    tangent_bytes = 1280 * int(n_tets) + 16 * nnz + 8 * int(n_free_dofs)
    residual_bytes = 352 * int(n_tets) + 48 * int(n_nodes)
    hierarchy_krylov_bytes = (
        128 * int(n_free_dofs)
        + 8 * (2 * int(fgmres_restart) + 8) * int(n_free_dofs)
        + 64 * 1024 * 1024
    )
    return int(max(tangent_bytes + residual_bytes + hierarchy_krylov_bytes, 1))


def _import_cupy() -> Tuple[Any, Any, Any]:
    """Lazily import CuPy and required cupyx sparse/linalg symbols."""
    import cupy as cp  # type: ignore[import-not-found]
    from cupyx.scipy.linalg import solve_triangular  # type: ignore[import-not-found]
    from cupyx.scipy.sparse import csr_matrix  # type: ignore[import-not-found]

    return cp, csr_matrix, solve_triangular


def _is_oom_exception(exc: BaseException, cp: Any = None) -> bool:
    if isinstance(exc, (CudaOutOfMemoryError, MemoryError)):
        return True
    if cp is not None:
        oom_cls = getattr(getattr(getattr(cp, "cuda", None), "memory", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _current_rss_mib() -> Optional[float]:
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process().memory_info().rss) / float(1024 * 1024)
    except Exception:
        return None


def probe_cuda_availability(
    *,
    required_bytes: int = 0,
    headroom_bytes: int = MIN_DEVICE_HEADROOM_BYTES,
) -> CudaProbeResult:
    """Lazily probe CuPy and CUDA device health/free memory without mutating global state."""
    try:
        cp, _csr, _solve_tri = _import_cupy()
    except Exception as exc:
        return CudaProbeResult(
            available=False,
            reason=f"cupy_import_failed:{type(exc).__name__}:{exc}",
            estimated_required_bytes=int(required_bytes),
        )

    try:
        count = int(cp.cuda.runtime.getDeviceCount())
        if count <= 0:
            return CudaProbeResult(
                available=False,
                reason="no_cuda_device",
                cupy_version=str(getattr(cp, "__version__", "unknown")),
                estimated_required_bytes=int(required_bytes),
            )
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"unknown") if isinstance(props, dict) else getattr(props, "name", b"unknown")
        dev_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        rt_ver = int(cp.cuda.runtime.runtimeGetVersion())
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        free_b = int(free_b)
        total_b = int(total_b)
    except Exception as exc:
        return CudaProbeResult(
            available=False,
            reason=f"cuda_runtime_probe_failed:{type(exc).__name__}:{exc}",
            cupy_version=str(getattr(cp, "__version__", "unknown")),
            estimated_required_bytes=int(required_bytes),
        )

    need_b = int(required_bytes) + int(headroom_bytes)
    if free_b < need_b:
        mib = float(1024 * 1024)
        return CudaProbeResult(
            available=False,
            reason=(
                f"cuda_insufficient_free_memory:free={free_b / mib:.1f}MiB"
                f"<required_plus_headroom={need_b / mib:.1f}MiB"
            ),
            device_id=dev_id,
            device_name=dev_name,
            cuda_runtime_version=rt_ver,
            cupy_version=str(getattr(cp, "__version__", "unknown")),
            free_bytes=free_b,
            total_bytes=total_b,
            estimated_required_bytes=int(required_bytes),
        )

    return CudaProbeResult(
        available=True,
        reason="ok",
        device_id=dev_id,
        device_name=dev_name,
        cuda_runtime_version=rt_ver,
        cupy_version=str(getattr(cp, "__version__", "unknown")),
        free_bytes=free_b,
        total_bytes=total_b,
        estimated_required_bytes=int(required_bytes),
    )


def _to_gpu_csr(cp: Any, csr_ctor: Any, mat: Any) -> Any:
    """Upload a SciPy sparse matrix to GPU CSR, or reuse an already-resident GPU CSR zero-copy."""
    if isinstance(mat, csr_ctor):
        return mat
    csr = mat.tocsr()
    return csr_ctor(
        (
            cp.asarray(csr.data, dtype=cp.float64),
            cp.asarray(csr.indices, dtype=cp.int32),
            cp.asarray(csr.indptr, dtype=cp.int32),
        ),
        shape=csr.shape,
    )


class _FusedTangentDevice:
    """Per-solve exact FP64 GPU tangent assembler writing directly into resident GPU CSR slots."""

    def __init__(self, cp: Any, cache: Any, headroom_bytes: int) -> None:
        self.cp = cp
        n = int(cache.csc_nnz)
        n_tets = int(cache.n_tets)
        n_free = int(cache.n_free)
        free_b, _ = cp.cuda.runtime.memGetInfo()
        required = 1280 * n_tets + 16 * n + 8 * n_free
        if int(free_b) < required + int(headroom_bytes):
            raise CudaOutOfMemoryError(
                f"tangent_buffers_exceed_free_gpu_memory:free={free_b},required={required + headroom_bytes}"
            )
        csc = sparse.csc_matrix(
            (np.arange(n, dtype=np.int64), cache.csc_indices, cache.csc_indptr),
            shape=(n_free, n_free),
        )
        csr = csc.tocsr()
        self.csr_from_csc = csr.data.copy()
        to_csr = np.empty(n, dtype=np.int32)
        to_csr[csr.data] = np.arange(n, dtype=np.int32)

        es: List[np.ndarray] = []
        aa: List[np.ndarray] = []
        bb: List[np.ndarray] = []
        ds: List[np.ndarray] = []
        ms: List[np.ndarray] = []
        for a, b, diag, valid, i0, i1, i2, i3 in cache._pair_meta:
            idx = np.flatnonzero(valid).astype(np.int32)
            q = int(idx.size)
            es.append(idx)
            aa.append(np.full(q, a, dtype=np.int32))
            bb.append(np.full(q, b, dtype=np.int32))
            ds.append(to_csr[cache._all_slots[i0:i1]].reshape(q, 9))
            ms.append(
                np.full((q, 9), -1, dtype=np.int32)
                if diag
                else to_csr[cache._all_slots[i2:i3]].reshape(q, 9)
            )
        self.e = cp.asarray(np.ascontiguousarray(np.concatenate(es))) if es else cp.empty(0, dtype=cp.int32)
        self.aa = cp.asarray(np.ascontiguousarray(np.concatenate(aa))) if aa else cp.empty(0, dtype=cp.int32)
        self.bb = cp.asarray(np.ascontiguousarray(np.concatenate(bb))) if bb else cp.empty(0, dtype=cp.int32)
        self.ds = cp.asarray(np.ascontiguousarray(np.concatenate(ds))) if ds else cp.empty((0, 9), dtype=cp.int32)
        self.ms = cp.asarray(np.ascontiguousarray(np.concatenate(ms))) if ms else cp.empty((0, 9), dtype=cp.int32)
        self.grads = cp.asarray(cache.ref_grads, dtype=cp.float64)
        self.vols = cp.asarray(cache.ref_volumes, dtype=cp.float64)
        self.gg = cp.asarray(cache.dot_GG_vol, dtype=cp.float64)
        self.out = cp.zeros(n, dtype=cp.float64)
        self.csr_indptr_cpu = np.ascontiguousarray(csr.indptr, dtype=np.int32)
        self.csr_indices_cpu = np.ascontiguousarray(csr.indices, dtype=np.int32)
        self.indptr = cp.asarray(self.csr_indptr_cpu, dtype=cp.int32)
        self.indices = cp.asarray(self.csr_indices_cpu, dtype=cp.int32)
        self.kernel = cp.RawKernel(_FUSED_TANGENT_CUDA, "assemble", options=("--fmad=false",))

    def compute(self, f_inv_t: Any, c1_e: Any, mu: float, lam: float) -> Any:
        cp = self.cp
        g = cp.matmul(self.grads, f_inv_t.transpose(0, 2, 1))
        self.out.fill(0.0)
        n_pairs = int(self.e.size)
        if n_pairs > 0:
            self.kernel(
                ((n_pairs + 127) // 128,),
                (128,),
                (
                    np.int32(n_pairs),
                    self.e,
                    self.aa,
                    self.bb,
                    self.ds,
                    self.ms,
                    g,
                    self.vols,
                    c1_e,
                    self.gg,
                    np.float64(mu),
                    np.float64(lam),
                    self.out,
                ),
            )
        return self.out

    def close(self) -> None:
        for attr in ("e", "aa", "bb", "ds", "ms", "grads", "vols", "gg", "out", "indptr", "indices"):
            setattr(self, attr, None)


class _ResidualDevice:
    """Per-solve exact FP64 GPU neo-Hookean energy/force/state evaluator."""

    def __init__(self, cp: Any, cache: Any, headroom_bytes: int) -> None:
        self.cp = cp
        self.n = int(cache.n_tets)
        self.nd = int(cache.n_dofs)
        free_b, _ = cp.cuda.runtime.memGetInfo()
        required = 4 * 4 * self.n + 8 * (12 * 2 + 1 + 1 + 1 + 9 + 1) * self.n + 16 * self.nd
        if int(free_b) < required + int(headroom_bytes):
            raise CudaOutOfMemoryError(
                f"residual_buffers_exceed_free_gpu_memory:free={free_b},required={required + headroom_bytes}"
            )
        self.cells = cp.asarray(cache.cells, dtype=cp.int32)
        self.g = cp.asarray(cache.ref_grads, dtype=cp.float64)
        self.vg = cp.asarray(cache.ref_grads_vol, dtype=cp.float64)
        self.vol = cp.asarray(cache.ref_volumes, dtype=cp.float64)
        self.det = cp.empty(self.n, dtype=cp.float64)
        self.energy = cp.empty(self.n, dtype=cp.float64)
        self.invt = cp.empty((self.n, 3, 3), dtype=cp.float64)
        self.c1 = cp.empty(self.n, dtype=cp.float64)
        self.f = cp.empty(self.nd, dtype=cp.float64)
        self.kernel = cp.RawKernel(_FUSED_RESIDUAL_CUDA, "residual", options=("--fmad=false",))

    def evaluate(
        self, u_m: np.ndarray, mu: float, lam: float
    ) -> Tuple[float, np.ndarray, float, bool, Optional[Tuple[np.ndarray, np.ndarray]]]:
        cp = self.cp
        u = np.asarray(u_m, dtype=np.float64).reshape(-1)
        if u.size != self.nd:
            raise ValueError(f"wrong state size: {u.size} != {self.nd}")
        if not np.all(np.isfinite(u)):
            return float("nan"), np.full(self.nd, np.nan), float("nan"), False, None
        self.f.fill(0.0)
        self.kernel(
            ((self.n + 127) // 128,),
            (128,),
            (
                np.int32(self.n),
                self.cells,
                self.g,
                self.vg,
                self.vol,
                cp.asarray(u, dtype=cp.float64),
                np.float64(mu),
                np.float64(lam),
                self.det,
                self.energy,
                self.invt,
                self.c1,
                self.f,
            ),
        )
        min_j = float(cp.min(self.det))
        finite = bool(cp.all(cp.isfinite(self.det)))
        if not finite or min_j <= 0.0:
            return float("inf"), np.full(self.nd, np.nan), min_j, False, None
        energy = float(cp.sum(self.energy))
        force = self.f.get()
        ok = bool(np.isfinite(energy) and np.all(np.isfinite(force)))
        return energy, force, min_j, ok, (self.invt.get(), self.c1.get()) if ok else None

    def evaluate_device_state(
        self, u_m: np.ndarray, mu: float, lam: float
    ) -> Tuple[float, np.ndarray, float, bool, Optional[_DeviceStateHandle]]:
        """Same exact FP64 residual/energy/force evaluation, keeping (invt, c1) strictly on GPU."""
        cp = self.cp
        u = np.asarray(u_m, dtype=np.float64).reshape(-1)
        if u.size != self.nd:
            raise ValueError(f"wrong state size: {u.size} != {self.nd}")
        if not np.all(np.isfinite(u)):
            return float("nan"), np.full(self.nd, np.nan), float("nan"), False, None
        self.f.fill(0.0)
        self.kernel(
            ((self.n + 127) // 128,),
            (128,),
            (
                np.int32(self.n),
                self.cells,
                self.g,
                self.vg,
                self.vol,
                cp.asarray(u, dtype=cp.float64),
                np.float64(mu),
                np.float64(lam),
                self.det,
                self.energy,
                self.invt,
                self.c1,
                self.f,
            ),
        )
        min_j = float(cp.min(self.det))
        finite = bool(cp.all(cp.isfinite(self.det)))
        if not finite or min_j <= 0.0:
            return float("inf"), np.full(self.nd, np.nan), min_j, False, None
        energy = float(cp.sum(self.energy))
        force = self.f.get()
        ok = bool(np.isfinite(energy) and np.all(np.isfinite(force)))
        handle = _DeviceStateHandle(self.invt.copy(), self.c1.copy()) if ok else None
        return energy, force, min_j, ok, handle

    def close(self) -> None:
        for attr in ("cells", "g", "vg", "vol", "det", "energy", "invt", "c1", "f"):
            setattr(self, attr, None)


class _ResidentHierarchy:
    """Device-resident FP64 2/3-level V-cycle mirroring the frozen CPU hierarchy exactly."""

    def __init__(
        self,
        cp: Any,
        csr_ctor: Any,
        solve_triangular: Any,
        h: Any,
        a_mat: Any,
        headroom_bytes: int,
        dinv_kernel: Optional[Any] = None,
    ) -> None:
        self.cp = cp
        self.solve_triangular = solve_triangular
        self._dinv_kernel = (
            dinv_kernel
            if dinv_kernel is not None
            else cp.RawKernel(_DINV3_CUDA, "dinv3", options=("--fmad=false",))
        )
        self.a = _to_gpu_csr(cp, csr_ctor, a_mat)
        self.p = _to_gpu_csr(cp, csr_ctor, h.p0)
        self.pt = _to_gpu_csr(cp, csr_ctor, h.p0.T)
        self.d = cp.ascontiguousarray(cp.asarray(h.smoother.inv_blks, dtype=cp.float64))
        self._n_fn = int(h.smoother.inv_blks.shape[0])
        self._dinv_grid = ((self._n_fn + 255) // 256,)
        self.rho = float(h.smoother.rho_safe)
        self.degree = int(h.smoother.degree)
        self.frac = float(h.smoother.lam_min_frac)
        self.three = bool(h.p1 is not None and h.lu_c2 is not None)
        if self.three:
            self.kc = _to_gpu_csr(cp, csr_ctor, h.kc)
            self.p1 = _to_gpu_csr(cp, csr_ctor, h.p1)
            self.p1t = _to_gpu_csr(cp, csr_ctor, h.p1.T)
            self.d1 = cp.asarray(h.smoother1.inv_d, dtype=cp.float64) * float(h.smoother1.w)
        else:
            self.kc = None
            self.p1 = None
            self.p1t = None
            self.d1 = None

        # Use the exact symmetric coarse matrix directly when the heuristic 1-vector LU
        # consistency probe passes (indicating no SuperLU regularization shift); otherwise
        # recover the factored operator via inverse permutations of L @ U. Outer Krylov and
        # independent verification always enforce the exact unshifted tangent residual gate.
        lu = h.lu_c2 if self.three else h.lu_c
        coarse_candidate = h.kc2 if self.three else h.kc
        direct_coarse_ok = (
            coarse_candidate is not None
            and _sparse_symmetry_ok(coarse_candidate)
            and _coarse_matches_lu(coarse_candidate, lu)
        )
        self.used_direct_coarse = bool(direct_coarse_ok)
        if direct_coarse_ok:
            coarse = coarse_candidate
        else:
            coarse = (lu.L @ lu.U).tocsr()
            coarse = coarse[lu.perm_r, :][:, lu.perm_c]
            if not _sparse_symmetry_ok(coarse):
                raise CudaNumericalError("coarse_symmetry_violation")
        nc = int(coarse.shape[0])
        if nc > COARSE_DENSE_MAX_DOFS:
            raise CudaOutOfMemoryError(f"coarse_dense_memory_guard:nc={nc}>{COARSE_DENSE_MAX_DOFS}")
        free_b, _ = cp.cuda.runtime.memGetInfo()
        dense_need = 2 * 8 * nc * nc
        if int(free_b) < dense_need + int(headroom_bytes):
            raise CudaOutOfMemoryError(
                f"coarse_cholesky_exceeds_free_gpu_memory:free={free_b},required={dense_need + headroom_bytes}"
            )
        self.coarse_n = nc
        dense = cp.asarray(coarse.toarray(), dtype=cp.float64)
        self.l_chol = cp.linalg.cholesky(dense)
        cp.cuda.Stream.null.synchronize()

    def dinv(self, v: Any) -> Any:
        out = self.cp.empty_like(v)
        if self._n_fn > 0:
            self._dinv_kernel(
                self._dinv_grid,
                (256,),
                (np.int32(self._n_fn), self.d, v, out),
            )
        return out

    def sweep(self, r: Any, x: Any) -> Any:
        lm = self.rho
        ln = self.frac * self.rho
        theta = 0.5 * (lm + ln)
        delta = 0.5 * (lm - ln)
        if delta <= 0.0:
            return x + self.dinv(r - self.a @ x) / max(theta, 1.0e-12)
        sigma = theta / delta
        rho = 1.0 / sigma
        d = self.dinv(r - self.a @ x) / theta
        x = x + d
        for _ in range(self.degree - 1):
            rn = 1.0 / (2.0 * sigma - rho)
            d = (rn * rho) * d + (2.0 * rn / delta) * self.dinv(r - self.a @ x)
            x = x + d
            rho = rn
        return x

    def coarse(self, r: Any) -> Any:
        y = self.solve_triangular(self.l_chol, r, lower=True)
        return self.solve_triangular(self.l_chol.T, y, lower=False)

    def apply(self, r: Any) -> Any:
        x = self.sweep(r, self.cp.zeros_like(r))
        rc = self.pt @ (r - self.a @ x)
        if self.three:
            ec = self.d1 * rc
            ec = ec + self.p1 @ self.coarse(self.p1t @ (rc - self.kc @ ec))
            ec = ec + self.d1 * (rc - self.kc @ ec)
        else:
            ec = self.coarse(rc)
        return self.sweep(r, x + self.p @ ec)

    def close(self) -> None:
        for attr in ("a", "p", "pt", "d", "kc", "p1", "p1t", "d1", "l_chol"):
            setattr(self, attr, None)


class _GpuResidentPrecondHierarchy:
    """Device-resident 2-level FP64 hierarchy with GPU block-aggregate Galerkin & GPU Cholesky.

    Exposes the exact MultilevelHierarchy interface expected by mechanisms.py::_MultilevelLinear
    while keeping K, 3x3 block-Jacobi D^{-1}, Galerkin K_c, and Cholesky L_chol strictly on GPU.
    """

    def __init__(
        self,
        cp: Any,
        csr_ctor: Any,
        solve_triangular: Any,
        *,
        dinv_kernel: Any,
        galerkin_kernel: Any,
        headroom_bytes: int,
        n_fn: int,
        agg: np.ndarray,
        n_agg: int,
        radius: int,
    ) -> None:
        self.cp = cp
        self.csr_ctor = csr_ctor
        self.solve_triangular = solve_triangular
        self._dinv_kernel = dinv_kernel
        self._galerkin_kernel = galerkin_kernel
        self.headroom_bytes = int(headroom_bytes)
        self._n_fn = int(n_fn)
        self._grid = ((self._n_fn + 255) // 256,)
        self._dof_grid = ((3 * self._n_fn + 255) // 256,)
        self.agg = agg
        self.n_agg = int(n_agg)
        self.p0: Optional[sparse.csc_matrix] = None
        self.p1: Any = None
        self.kc: Any = None
        self.kc2: Any = None
        self.lu_c: Any = None
        self.lu_c2: Any = None
        self.a: Any = None
        self.p: Any = None
        self.pt: Any = None
        self.q_node_dev: Any = None
        self.node_col_off_dev: Any = None
        self.node_col_k_dev: Any = None
        self.kc_dense_dev: Any = None
        self.l_chol: Any = None
        self.d: Any = None
        self.rho: float = 2.0
        self.degree: int = 2
        self.frac: float = 0.20
        self.coarse_n: int = 0
        self.coarse_nnz: int = 0
        self.coarse_reg_count: int = 0
        self.smoother = type(
            "_GpuSmootherMeta",
            (),
            {"symmetric": True, "inv_blks": None, "rho_safe": 2.0},
        )()
        self.stats = H.HierarchyStats(
            n_levels=2,
            n_aggregates=int(n_agg),
            prolongator_smoothed=False,
            radius=int(radius),
        )

    def upload_prolongator(
        self,
        p0_cpu: sparse.csc_matrix,
        col_off: np.ndarray,
        h_agg: float,
    ) -> None:
        cp = self.cp
        self.p0 = p0_cpu
        p_csr = p0_cpu.tocsr()
        p_csr.sort_indices()
        pt_csr = p0_cpu.T.tocsr()
        pt_csr.sort_indices()
        self.p = self.csr_ctor(
            (
                cp.asarray(p_csr.data, dtype=cp.float64),
                cp.asarray(p_csr.indices, dtype=cp.int32),
                cp.asarray(p_csr.indptr, dtype=cp.int32),
            ),
            shape=p_csr.shape,
        )
        self.pt = self.csr_ctor(
            (
                cp.asarray(pt_csr.data, dtype=cp.float64),
                cp.asarray(pt_csr.indices, dtype=cp.int32),
                cp.asarray(pt_csr.indptr, dtype=cp.int32),
            ),
            shape=pt_csr.shape,
        )
        q_node, node_col_off, node_col_k, nc = pack_tentative_prolongator_blocks(p0_cpu, self.agg, col_off)
        self.q_node_dev = cp.asarray(q_node, dtype=cp.float64)
        self.node_col_off_dev = cp.asarray(node_col_off, dtype=cp.int32)
        self.node_col_k_dev = cp.asarray(node_col_k, dtype=cp.int32)
        self.coarse_n = int(nc)
        self.stats.prolongator_nnz = int(p0_cpu.nnz)
        self.stats.mean_aggregate_scale = float(h_agg)

    def refresh_galerkin_and_cholesky(
        self,
        a_dev: Any,
        k_nnz: int,
        stats_sink: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int]:
        cp = self.cp
        self.a = a_dev
        nc = int(self.coarse_n)
        if nc <= 0 or self.q_node_dev is None:
            raise CudaNumericalError("prolongator_not_uploaded")
        if nc > COARSE_DENSE_MAX_DOFS:
            raise CudaOutOfMemoryError(f"coarse_dense_guard:nc={nc}>{COARSE_DENSE_MAX_DOFS}")
        if self.kc_dense_dev is None or self.kc_dense_dev.shape != (nc, nc):
            free_b, _ = cp.cuda.runtime.memGetInfo()
            dense_need = 3 * 8 * nc * nc
            if int(free_b) < dense_need + self.headroom_bytes:
                raise CudaOutOfMemoryError(
                    f"coarse_cholesky_vram_guard:free={free_b},required={dense_need + self.headroom_bytes}"
                )
            self.kc_dense_dev = cp.empty((nc, nc), dtype=cp.float64)
        self.kc_dense_dev.fill(0.0)
        self._galerkin_kernel(
            self._dof_grid,
            (256,),
            (
                np.int32(3 * self._n_fn),
                np.int32(nc),
                a_dev.indptr,
                a_dev.indices,
                a_dev.data,
                self.q_node_dev,
                self.node_col_off_dev,
                self.node_col_k_dev,
                self.kc_dense_dev,
            ),
        )
        dense = 0.5 * (self.kc_dense_dev + self.kc_dense_dev.T)
        if not bool(cp.all(cp.isfinite(dense))):
            raise CudaNumericalError("nonfinite_gpu_coarse_galerkin")
        self.coarse_nnz = int(cp.count_nonzero(dense).get().item())
        try:
            l_chol = cp.linalg.cholesky(dense)
            if not bool(cp.all(cp.isfinite(l_chol))):
                raise ValueError("nonfinite_cholesky")
            self.l_chol = l_chol
        except Exception:
            self.coarse_reg_count += 1
            if stats_sink is not None:
                stats_sink["coarse_reg_count"] = int(stats_sink.get("coarse_reg_count", 0)) + 1
            diag_abs = cp.maximum(cp.abs(cp.diag(dense)), 1.0e-8)
            for eps in (1.0e-6, 1.0e-4, 1.0e-2):
                try:
                    reg = dense + cp.diag(eps * diag_abs)
                    l_try = cp.linalg.cholesky(reg)
                    if bool(cp.all(cp.isfinite(l_try))):
                        self.l_chol = l_try
                        break
                except Exception:
                    continue
            else:
                raise CudaNumericalError("gpu_coarse_cholesky_failed_even_regularized")

        self.stats.coarse_dofs = int(nc)
        self.stats.coarsest_dofs = int(nc)
        self.stats.coarse_nnz = int(self.coarse_nnz)
        self.stats.coarse_lu_nnz = int(self.coarse_nnz)
        self.stats.operator_complexity = (float(k_nnz) + float(self.coarse_nnz)) / max(float(k_nnz), 1.0)
        return self.coarse_n, self.coarse_nnz

    def set_fine_operator(self, _matvec: Any, inv_blks: Any = None, rho_safe: float = 0.0) -> None:
        if isinstance(inv_blks, _GpuDiagHandle):
            self.d = inv_blks.d_dev
            self.smoother.inv_blks = inv_blks
        elif inv_blks is not None:
            self.d = self.cp.ascontiguousarray(self.cp.asarray(inv_blks, dtype=self.cp.float64))
            self.smoother.inv_blks = inv_blks
        self.rho = float(max(rho_safe, 1.0e-12))
        self.smoother.rho_safe = self.rho

    def dinv(self, v: Any) -> Any:
        if self._n_fn <= 0:
            return v.copy()
        out = self.cp.empty_like(v)
        self._dinv_kernel(self._grid, (256,), (np.int32(self._n_fn), self.d, v, out))
        return out

    def sweep(self, r: Any, x: Any) -> Any:
        lm = self.rho
        ln = self.frac * self.rho
        theta = 0.5 * (lm + ln)
        delta = 0.5 * (lm - ln)
        if delta <= 0.0:
            return x + self.dinv(r - self.a @ x) / max(theta, 1.0e-12)
        sigma = theta / delta
        rho = 1.0 / sigma
        d = self.dinv(r - self.a @ x) / theta
        x = x + d
        for _ in range(self.degree - 1):
            rn = 1.0 / (2.0 * sigma - rho)
            d = (rn * rho) * d + (2.0 * rn / delta) * self.dinv(r - self.a @ x)
            x = x + d
            rho = rn
        return x

    def apply(self, r: Any) -> Any:
        if isinstance(r, np.ndarray):
            return self.apply(self.cp.asarray(r, dtype=self.cp.float64)).get()
        x = self.sweep(r, self.cp.zeros_like(r))
        rc = self.pt @ (r - self.a @ x)
        y = self.solve_triangular(self.l_chol, rc, lower=True)
        ec = self.solve_triangular(self.l_chol.T, y, lower=False)
        return self.sweep(r, x + self.p @ ec)

    def close(self) -> None:
        for attr in (
            "a",
            "p",
            "pt",
            "q_node_dev",
            "node_col_off_dev",
            "node_col_k_dev",
            "kc_dense_dev",
            "l_chol",
            "d",
        ):
            setattr(self, attr, None)


def _gpu_spectral_power(
    cp: Any,
    a_dev: Any,
    inv_blks: np.ndarray,
    *,
    seed: int = 12345,
    n_iters: int = 15,
    v0: Optional[np.ndarray] = None,
    dinv_kernel: Optional[Any] = None,
) -> Tuple[float, np.ndarray]:
    """Exact FP64 GPU power iteration for rho(D_blk^{-1} K), matching CPU smoothers.py."""
    n_fn = int(inv_blks.shape[0])
    n = 3 * n_fn
    if v0 is None:
        v = np.random.default_rng(int(seed)).standard_normal(n)
    else:
        v = np.array(v0, dtype=np.float64, copy=True)
    vn = float(np.linalg.norm(v))
    if not np.isfinite(vn) or vn <= 0.0:
        v = np.random.default_rng(int(seed)).standard_normal(n)
        vn = float(np.linalg.norm(v))
    x = cp.asarray(v / vn, dtype=cp.float64)
    d = cp.ascontiguousarray(cp.asarray(inv_blks, dtype=cp.float64))
    w = cp.empty_like(x)
    grid = ((n_fn + 255) // 256,)
    rho = 0.0
    for _ in range(int(n_iters)):
        ax = a_dev @ x
        if dinv_kernel is not None and n_fn > 0:
            dinv_kernel(grid, (256,), (np.int32(n_fn), d, ax, w))
        else:
            w = cp.einsum("nij,nj->ni", d, ax.reshape(-1, 3)).reshape(-1)
        wn = float(cp.linalg.norm(w))
        if not math.isfinite(wn) or wn <= 0.0:
            return 0.0, x.get()
        rho = max(rho, wn)
        x = w / wn
    return float(rho), x.get()


class CudaSolveSession:
    """Instance-local GPU state and injected callables for one multilevel solve.

    Holds zero global state. Every CUDA/memory failure raises a typed ``CudaBackendError``
    so callers enforce strict explicit-CUDA vs auto-fallback policies without silent masking.
    """

    def __init__(
        self,
        settings: SolverSettings,
        *,
        deadline: float,
        probe: CudaProbeResult,
        headroom_bytes: int = MIN_DEVICE_HEADROOM_BYTES,
        gpu_variant: str = DEFAULT_GPU_VARIANT,
    ) -> None:
        cp, csr_ctor, solve_triangular = _import_cupy()
        self.cp = cp
        self.csr_ctor = csr_ctor
        self.solve_triangular = solve_triangular
        self.settings = settings
        self.deadline = float(deadline)
        self.headroom_bytes = int(headroom_bytes)
        self.probe = probe
        self.gpu_variant = validate_gpu_variant(gpu_variant)
        self._is_resident_precond = self.gpu_variant == GPU_VARIANT_RESIDENT_PRECOND

        self._tangent_dev: Optional[_FusedTangentDevice] = None
        self._residual_dev: Optional[_ResidualDevice] = None
        self._kdevice: Any = None
        self._khost: Any = None
        self._khost_data: Any = None
        self._hier_host: Any = None
        self._lu_host: Any = None
        self._resident: Optional[_ResidentHierarchy] = None
        self._resident_precond_hier: Optional[_GpuResidentPrecondHierarchy] = None
        self._dinv_kernel = self.cp.RawKernel(_DINV3_CUDA, "dinv3", options=("--fmad=false",))
        self._diag3_kernel: Any = (
            self.cp.RawKernel(_CSR_DIAG3_INV_CUDA, "csr_diag3_inv", options=("--fmad=false",))
            if self._is_resident_precond
            else None
        )
        self._galerkin_kernel: Any = (
            self.cp.RawKernel(_GALERKIN_BLOCK_AGG_CUDA, "galerkin_block_agg_fp64", options=("--fmad=false",))
            if self._is_resident_precond
            else None
        )
        self._diag_slots_dev: Any = None
        self._diag_raw_blks_dev: Any = None
        self._diag_inv_blks_dev: Any = None
        self._diag_non_spd_flag: Any = None
        self._diag_n_fn: int = 0

        self.stats: Dict[str, Any] = {
            "variant": self.gpu_variant,
            "gpu_assembly": 0,
            "gpu_residual": 0,
            "gpu_diag_inv": 0,
            "gpu_diag_non_spd_repairs": 0,
            "gpu_rho": 0,
            "gpu_galerkin_build": 0,
            "gpu_galerkin_refresh": 0,
            "gpu_pcg": 0,
            "gpu_pcg_handoff": 0,
            "gpu_fgmres": 0,
            "gpu_fgmres_converged": 0,
            "gpu_build": 0,
            "gpu_refresh": 0,
            "resident_csr_reuse": 0,
            "direct_coarse_uploads": 0,
            "lu_reconstruct_fallbacks": 0,
            "k_d2h_copies": 0,
            "state_d2h_copies": 0,
            "gpu_topology_ms": 0.0,
            "gpu_assembly_ms": 0.0,
            "gpu_residual_setup_ms": 0.0,
            "gpu_residual_ms": 0.0,
            "gpu_diag_inv_ms": 0.0,
            "gpu_rho_ms": 0.0,
            "gpu_galerkin_ms": 0.0,
            "gpu_build_ms": 0.0,
            "gpu_refresh_ms": 0.0,
            "gpu_pcg_ms": 0.0,
            "gpu_fgmres_ms": 0.0,
            "gpu_peak_pool_mib": 0.0,
            "gpu_min_free_mib": None,
            "gpu_total_mib": (
                None if probe.total_bytes is None else float(probe.total_bytes) / float(1024 * 1024)
            ),
            "estimated_required_mib": (
                None
                if probe.estimated_required_bytes is None
                else float(probe.estimated_required_bytes) / float(1024 * 1024)
            ),
            "device_name": probe.device_name,
            "cuda_runtime_version": probe.cuda_runtime_version,
            "cupy_version": probe.cupy_version,
        }

    def _check_deadline(self, stage: str) -> None:
        if time.perf_counter() > self.deadline:
            raise CudaTimeoutError(f"gpu_timeout_exceeded:{stage}")

    def _record_mem(self) -> None:
        cp = self.cp
        try:
            free_b, _total_b = cp.cuda.runtime.memGetInfo()
            free_mib = float(free_b) / float(1024 * 1024)
            prev = self.stats["gpu_min_free_mib"]
            self.stats["gpu_min_free_mib"] = free_mib if prev is None else min(float(prev), free_mib)
            pool_mib = float(cp.get_default_memory_pool().total_bytes()) / float(1024 * 1024)
            self.stats["gpu_peak_pool_mib"] = max(float(self.stats["gpu_peak_pool_mib"]), pool_mib)
        except Exception:
            pass

    def _wrap_exc(self, stage: str, exc: BaseException) -> CudaBackendError:
        if isinstance(exc, CudaBackendError):
            return exc
        if _is_oom_exception(exc, self.cp):
            return CudaOutOfMemoryError(f"{stage}:{type(exc).__name__}:{exc}")
        return CudaDeviceRuntimeError(f"{stage}:{type(exc).__name__}:{exc}")

    def _is_resident_tangent(self, k: Any) -> bool:
        if isinstance(k, _ResidentTangentProxy):
            return k is self._khost and self._kdevice is not None
        return (
            k is self._khost
            and self._khost_data is not None
            and getattr(k, "data", None) is self._khost_data
            and self._kdevice is not None
        )

    def cache_factory(self, problem: ExplicitMeshProblem) -> Any:
        """Build an instance-local cache with GPU tangent and residual methods (no global patch)."""
        cache = fused_cache_factory(problem)
        session = self

        def _assemble_tangent(state_tuple: Any, mu: float, lam: float) -> Tuple[Any, bool]:
            session._check_deadline("gpu_assembly")
            cp = session.cp
            try:
                if session._tangent_dev is None:
                    t0 = time.perf_counter()
                    session._tangent_dev = _FusedTangentDevice(cp, cache, session.headroom_bytes)
                    d = session._tangent_dev
                    session._kdevice = session.csr_ctor(
                        (d.out, d.indices, d.indptr),
                        shape=(cache.n_free, cache.n_free),
                        copy=False,
                    )
                    if session._is_resident_precond:
                        slots_cpu = build_csr_diag3_slots(d.csr_indptr_cpu, d.csr_indices_cpu, int(cache.n_free))
                        session._diag_n_fn = int(slots_cpu.shape[0])
                        session._diag_slots_dev = cp.asarray(slots_cpu, dtype=cp.int32)
                        session._diag_raw_blks_dev = cp.empty((session._diag_n_fn, 3, 3), dtype=cp.float64)
                        session._diag_inv_blks_dev = cp.empty((session._diag_n_fn, 3, 3), dtype=cp.float64)
                        session._diag_non_spd_flag = cp.zeros(1, dtype=cp.int32)
                    cp.cuda.Stream.null.synchronize()
                    session.stats["gpu_topology_ms"] += (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                d = session._tangent_dev
                if isinstance(state_tuple, _DeviceStateHandle):
                    invt_dev, c1_dev = state_tuple.invt_dev, state_tuple.c1_dev
                else:
                    f_inv_t, c1_e = state_tuple
                    invt_dev = cp.asarray(f_inv_t, dtype=cp.float64)
                    c1_dev = cp.asarray(c1_e, dtype=cp.float64)
                v_dev = d.compute(invt_dev, c1_dev, mu, lam)

                if session._is_resident_precond:
                    if not bool(cp.all(cp.isfinite(v_dev))):
                        raise CudaNumericalError("nonfinite_gpu_tangent_matrix")
                    proxy = _ResidentTangentProxy(
                        shape=(int(cache.n_free), int(cache.n_free)),
                        nnz=int(cache.csc_nnz),
                        matvec_fn=lambda vec: (session._kdevice @ cp.asarray(vec, dtype=cp.float64)).get(),
                    )
                    session._khost = proxy
                    session._khost_data = None
                    cache._injected_counts["fused_assemble_tangent"] += 1
                    cache._injected_last_state = state_tuple
                    cache._injected_last_k = proxy
                    session.stats["gpu_assembly"] += 1
                    session.stats["gpu_assembly_ms"] += (time.perf_counter() - t1) * 1000.0
                    session._record_mem()
                    return proxy, True

                got = v_dev.get()
                session.stats["k_d2h_copies"] += 1
                data = np.empty_like(got)
                data[d.csr_from_csc] = got
                if not np.all(np.isfinite(data)):
                    raise CudaNumericalError("nonfinite_gpu_tangent_matrix")
                k = cache.k_csc
                k.data = data
                session._khost = k
                session._khost_data = k.data
                cache._injected_counts["fused_assemble_tangent"] += 1
                cache._injected_last_state = state_tuple
                cache._injected_last_k = k
                session.stats["gpu_assembly"] += 1
                session.stats["gpu_assembly_ms"] += (time.perf_counter() - t1) * 1000.0
                session._record_mem()
                return k, True
            except Exception as exc:
                raise session._wrap_exc("gpu_assembly", exc) from exc

        def _evaluate_residual(u_m: np.ndarray, mu: float, lam: float) -> Any:
            session._check_deadline("gpu_residual")
            t0 = time.perf_counter()
            try:
                if session._residual_dev is None:
                    ts = time.perf_counter()
                    session._residual_dev = _ResidualDevice(session.cp, cache, session.headroom_bytes)
                    session.stats["gpu_residual_setup_ms"] += (time.perf_counter() - ts) * 1000.0
                if session._is_resident_precond:
                    ans = session._residual_dev.evaluate_device_state(u_m, mu, lam)
                else:
                    ans = session._residual_dev.evaluate(u_m, mu, lam)
                    if ans[3]:
                        session.stats["state_d2h_copies"] += 1
                session.stats["gpu_residual"] += 1
                session.stats["gpu_residual_ms"] += (time.perf_counter() - t0) * 1000.0
                session._record_mem()
                return ans
            except Exception as exc:
                raise session._wrap_exc("gpu_residual", exc) from exc

        cache.assemble_tangent_from_state = _assemble_tangent
        cache.energy_and_force_with_state = _evaluate_residual
        return cache

    def gpu_diag_inverse(self, cache: Any, state: Any, mu: float, lam: float) -> Any:
        """Exact FP64 GPU 3x3 block-Jacobi inverse + Sylvester SPD check directly on resident K."""
        self._check_deadline("gpu_diag_inv")
        cp = self.cp
        t0 = time.perf_counter()
        try:
            if self._kdevice is None or self._diag_slots_dev is None or self._diag3_kernel is None:
                raise CudaRuntimeError("gpu_diag_inv_called_before_tangent_assembly")
            n_fn = self._diag_n_fn
            self._diag_non_spd_flag.fill(0)
            if n_fn > 0:
                grid = ((n_fn + 255) // 256,)
                self._diag3_kernel(
                    grid,
                    (256,),
                    (
                        np.int32(n_fn),
                        self._kdevice.data,
                        self._diag_slots_dev,
                        self._diag_raw_blks_dev,
                        self._diag_inv_blks_dev,
                        self._diag_non_spd_flag,
                    ),
                )
            non_spd = int(self._diag_non_spd_flag.get().item()) != 0
            all_spd = not non_spd
            if non_spd:
                self.stats["gpu_diag_non_spd_repairs"] += 1
                raw_cpu = self._diag_raw_blks_dev.get()
                if not np.all(np.isfinite(raw_cpu)):
                    raise CudaNumericalError("nonfinite_gpu_diag_blocks")
                ev, vecs = np.linalg.eigh(raw_cpu)
                if not np.all(np.isfinite(ev)):
                    raise CudaNumericalError("nonfinite_gpu_diag_blocks")
                lam_max = float(np.max(np.abs(ev))) if ev.size else 1.0
                ev_fixed = np.maximum(np.abs(ev), 1.0e-6 * max(lam_max, 1.0e-300))
                b_spd = (vecs * ev_fixed[:, None, :]) @ np.swapaxes(vecs, 1, 2)
                self._diag_inv_blks_dev = cp.ascontiguousarray(cp.asarray(np.linalg.inv(b_spd), dtype=cp.float64))
            self.stats["gpu_diag_inv"] += 1
            self.stats["gpu_diag_inv_ms"] += (time.perf_counter() - t0) * 1000.0
            self._record_mem()
            return _GpuDiagHandle(self._diag_inv_blks_dev, n_fn, all_spd)
        except Exception as exc:
            raise self._wrap_exc("gpu_diag_inv", exc) from exc

    def estimate_spectral_radius(
        self,
        matvec: Any,
        inv_blks: Any,
        seed: int = 12345,
        n_iters: int = 15,
        v0: Optional[Any] = None,
    ) -> Tuple[float, Any]:
        self._check_deadline("gpu_spectral_radius")
        t0 = time.perf_counter()
        k = getattr(matvec, "__self__", None)
        try:
            if not (sparse.issparse(k) or self._is_resident_tangent(k)):
                raise CudaRuntimeError("unsupported_nonsparse_operator_for_gpu_spectral_radius")
            if self._is_resident_tangent(k):
                a_dev = self._kdevice
            else:
                a_dev = _to_gpu_csr(self.cp, self.csr_ctor, k)

            if isinstance(inv_blks, _GpuDiagHandle):
                cp = self.cp
                n_fn = inv_blks.n_fn
                n = 3 * n_fn
                if isinstance(v0, _GpuVectorHandle) and v0.v_dev is not None and int(v0.v_dev.size) == n:
                    x = v0.v_dev
                    vn = float(cp.linalg.norm(x))
                    if not math.isfinite(vn) or vn <= 0.0:
                        v = np.random.default_rng(int(seed)).standard_normal(n)
                        x = cp.asarray(v / max(float(np.linalg.norm(v)), 1.0e-300), dtype=cp.float64)
                    else:
                        x = x / vn
                else:
                    if v0 is None:
                        v = np.random.default_rng(int(seed)).standard_normal(n)
                    else:
                        v = np.array(v0, dtype=np.float64, copy=True)
                    vn = float(np.linalg.norm(v))
                    if not math.isfinite(vn) or vn <= 0.0:
                        v = np.random.default_rng(int(seed)).standard_normal(n)
                        vn = float(np.linalg.norm(v))
                    x = cp.asarray(v / vn, dtype=cp.float64)
                d_dev = inv_blks.d_dev
                w = cp.empty_like(x)
                grid = ((n_fn + 255) // 256,)
                rho = 0.0
                for _ in range(int(n_iters)):
                    ax = a_dev @ x
                    if n_fn > 0:
                        self._dinv_kernel(grid, (256,), (np.int32(n_fn), d_dev, ax, w))
                    wn = float(cp.linalg.norm(w))
                    if not math.isfinite(wn) or wn <= 0.0:
                        rho = 0.0
                        break
                    rho = max(rho, wn)
                    x = w / wn
                ans: Tuple[float, Any] = (float(rho), _GpuVectorHandle(x))
            else:
                ans = _gpu_spectral_power(
                    self.cp,
                    a_dev,
                    inv_blks,
                    seed=seed,
                    n_iters=n_iters,
                    v0=v0.v_dev.get() if isinstance(v0, _GpuVectorHandle) else v0,
                    dinv_kernel=self._dinv_kernel,
                )
            self.stats["gpu_rho"] += 1
            self.stats["gpu_rho_ms"] += (time.perf_counter() - t0) * 1000.0
            self._record_mem()
            return ans
        except Exception as exc:
            raise self._wrap_exc("gpu_spectral_radius", exc) from exc

    def build_gpu_hierarchy(
        self,
        k_obj: Any,
        coords_free: np.ndarray,
        agg: np.ndarray,
        n_agg: int,
        inv_blks: Any,
        rho_safe: float,
        spd: bool,
        cfg: Dict[str, Any],
        ctx: Any,
    ) -> _GpuResidentPrecondHierarchy:
        """Build 2-level GPU-resident hierarchy (tentative P0 + GPU block-aggregate Galerkin + Cholesky)."""
        self._check_deadline("gpu_hierarchy_build")
        t0 = time.perf_counter()
        try:
            if not self._is_resident_tangent(k_obj) or self._kdevice is None:
                raise CudaRuntimeError("gpu_hierarchy_build_requires_resident_tangent")
            if bool(cfg.get("prolongator_smoothing", False)) and spd:
                raise CudaRuntimeError("resident_precond_requires_unsmoothed_tentative_prolongator")
            p0, _r_blocks, col_off, h_agg = H.build_tentative_prolongator(coords_free, agg, n_agg)
            if self._resident_precond_hier is None:
                self._resident_precond_hier = _GpuResidentPrecondHierarchy(
                    self.cp,
                    self.csr_ctor,
                    self.solve_triangular,
                    dinv_kernel=self._dinv_kernel,
                    galerkin_kernel=self._galerkin_kernel,
                    headroom_bytes=self.headroom_bytes,
                    n_fn=int(coords_free.shape[0]),
                    agg=agg,
                    n_agg=int(n_agg),
                    radius=int(cfg.get("radius", 2)),
                )
            h = self._resident_precond_hier
            h.upload_prolongator(p0, col_off, h_agg)
            h.refresh_galerkin_and_cholesky(self._kdevice, int(k_obj.nnz), stats_sink=ctx.counters)
            h.set_fine_operator(k_obj.dot, inv_blks, rho_safe)
            self.stats["gpu_galerkin_build"] += 1
            self.stats["gpu_build"] += 1
            self.stats["resident_csr_reuse"] += 1
            self.stats["direct_coarse_uploads"] += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["gpu_galerkin_ms"] += dt_ms
            self.stats["gpu_build_ms"] += dt_ms
            self._record_mem()
            return h
        except Exception as exc:
            raise self._wrap_exc("gpu_hierarchy_build", exc) from exc

    def refresh_gpu_galerkin(self, h: Any, k_obj: Any, ctx: Any) -> None:
        """Level-2 refresh: reuse P0 on GPU, recompute exact GPU Galerkin K_c and GPU Cholesky."""
        self._check_deadline("gpu_galerkin_refresh")
        t0 = time.perf_counter()
        try:
            if not isinstance(h, _GpuResidentPrecondHierarchy) or not self._is_resident_tangent(k_obj):
                raise CudaRuntimeError("gpu_galerkin_refresh_requires_resident_hierarchy")
            h.refresh_galerkin_and_cholesky(self._kdevice, int(k_obj.nnz), stats_sink=ctx.counters)
            self.stats["gpu_galerkin_refresh"] += 1
            self.stats["gpu_build"] += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["gpu_galerkin_ms"] += dt_ms
            self.stats["gpu_build_ms"] += dt_ms
            self._record_mem()
        except Exception as exc:
            raise self._wrap_exc("gpu_galerkin_refresh", exc) from exc

    def _prepare_resident_hierarchy(self, h: Any, k: Any) -> Tuple[Any, bool]:
        if isinstance(h, _GpuResidentPrecondHierarchy):
            direct_device = self._is_resident_tangent(k)
            if not direct_device or self._kdevice is None:
                raise CudaRuntimeError("resident_precond_hierarchy_missing_device_tangent")
            start = time.perf_counter()
            h.a = self._kdevice
            inv_blks = h.smoother.inv_blks
            if isinstance(inv_blks, _GpuDiagHandle):
                h.d = inv_blks.d_dev
            h.rho = float(h.smoother.rho_safe)
            self.stats["gpu_refresh"] += 1
            self.stats["gpu_refresh_ms"] += (time.perf_counter() - start) * 1000.0
            return h, True
        if h.p0 is None:
            raise CudaRuntimeError("missing_prolongator")
        lu = h.lu_c2 if h.p1 is not None and h.lu_c2 is not None else h.lu_c
        if lu is None:
            raise CudaRuntimeError("missing_coarse_factor")
        direct_device = self._is_resident_tangent(k)
        start = time.perf_counter()
        if h is not self._hier_host or lu is not self._lu_host or self._resident is None:
            if self._resident is not None:
                self._resident.close()
                self._resident = None
            a_source = self._kdevice if direct_device else k
            if direct_device:
                self.stats["resident_csr_reuse"] += 1
            self._resident = _ResidentHierarchy(
                self.cp,
                self.csr_ctor,
                self.solve_triangular,
                h,
                a_source,
                self.headroom_bytes,
                dinv_kernel=self._dinv_kernel,
            )
            if self._resident.used_direct_coarse:
                self.stats["direct_coarse_uploads"] += 1
            else:
                self.stats["lu_reconstruct_fallbacks"] += 1
            self._hier_host = h
            self._lu_host = lu
            self.stats["gpu_build"] += 1
            self.stats["gpu_build_ms"] += (time.perf_counter() - start) * 1000.0
        else:
            g = self._resident
            g.a = self._kdevice if direct_device else _to_gpu_csr(self.cp, self.csr_ctor, k)
            g.d = self.cp.ascontiguousarray(self.cp.asarray(h.smoother.inv_blks, dtype=self.cp.float64))
            g.rho = float(h.smoother.rho_safe)
            self.stats["gpu_refresh"] += 1
            self.cp.cuda.Stream.null.synchronize()
            self.stats["gpu_refresh_ms"] += (time.perf_counter() - start) * 1000.0
        return self._resident, direct_device

    def safeguarded_pcg(
        self,
        matvec: Any,
        precond: Any,
        rhs: np.ndarray,
        *,
        rtol: float,
        atol: float,
        maxiter: int = 60,
        x0: Optional[np.ndarray] = None,
    ) -> KrylovResult:
        self._check_deadline("gpu_pcg")
        cp = self.cp
        t0 = time.perf_counter()
        h = getattr(precond, "__self__", None)
        k = getattr(matvec, "__self__", None)
        try:
            is_proxy = isinstance(k, _ResidentTangentProxy) and self._is_resident_tangent(k)
            if x0 is not None or not (sparse.issparse(k) or is_proxy) or h is None or not hasattr(h, "p0"):
                raise CudaRuntimeError("unsupported_operator_or_initial_guess_for_gpu_pcg")
            g, _direct = self._prepare_resident_hierarchy(h, k)
            b = cp.asarray(rhs, dtype=cp.float64)
            x = cp.zeros_like(b)
            r = b.copy()
            bn = float(cp.linalg.norm(b))
            tol = max(float(rtol) * bn, float(atol))
            hist: List[float] = [bn]
            it = 0
            ok = False
            non_spd = False
            why: Optional[str] = None

            if bn <= tol:
                ok = True
            else:
                z = g.apply(r)
                rz = float(cp.dot(r, z))
                if not math.isfinite(rz) or rz <= 0.0:
                    non_spd = True
                    why = "nonpositive_rz"
                else:
                    p = z.copy()
                    for it in range(1, int(maxiter) + 1):
                        if (it & 7) == 0:
                            self._check_deadline("gpu_pcg_iter")
                        ap = g.a @ p
                        pap = float(cp.dot(p, ap))
                        an = float(cp.linalg.norm(ap))
                        pn = float(cp.linalg.norm(p))
                        if not math.isfinite(pap) or pap <= 1.0e-14 * max(an * pn, 1.0e-300):
                            non_spd = True
                            why = "nonpositive_curvature"
                            break
                        alpha = rz / pap
                        x += alpha * p
                        r -= alpha * ap
                        rn = float(cp.linalg.norm(r))
                        hist.append(rn)
                        if not math.isfinite(rn):
                            non_spd = True
                            why = "nonfinite_residual"
                            break
                        if rn <= tol:
                            ok = True
                            break
                        z = g.apply(r)
                        rz2 = float(cp.dot(r, z))
                        if not math.isfinite(rz2) or rz2 <= 0.0:
                            non_spd = True
                            why = "nonpositive_rz"
                            break
                        p = z + (rz2 / rz) * p
                        rz = rz2

            if is_proxy:
                # Exact FP64 true-residual check on the exact assembled resident GPU CSR tangent.
                true_res = float(cp.linalg.norm(g.a @ x - b))
                xh = x.get()
            else:
                xh = x.get()
                # Independent CPU true-residual check on the exact tangent (no relaxed gate).
                true_res = float(np.linalg.norm(matvec(xh) - rhs))
            if not (ok and not non_spd and math.isfinite(true_res) and true_res <= tol):
                if math.isfinite(true_res) and np.all(np.isfinite(xh)):
                    self.stats["gpu_pcg_handoff"] += 1
                    self.stats["gpu_pcg_ms"] += (time.perf_counter() - t0) * 1000.0
                    self._record_mem()
                    return KrylovResult(
                        x=xh,
                        iters=it,
                        converged=False,
                        non_spd=non_spd,
                        residual_norm=true_res,
                        rhs_norm=bn,
                        residual_history=hist,
                        aborted_reason=why or "maxiter_or_true_gate",
                    )
                raise CudaNumericalError("nonfinite_gpu_pcg_direction")

            self.stats["gpu_pcg"] += 1
            self.stats["gpu_pcg_ms"] += (time.perf_counter() - t0) * 1000.0
            self._record_mem()
            return KrylovResult(
                x=xh,
                iters=it,
                converged=True,
                non_spd=False,
                residual_norm=true_res,
                rhs_norm=bn,
                residual_history=hist,
            )
        except Exception as exc:
            raise self._wrap_exc("gpu_pcg", exc) from exc

    def right_fgmres(
        self,
        matvec: Any,
        precond: Any,
        rhs: np.ndarray,
        *,
        rtol: float,
        atol: float,
        restart: int = 50,
        maxiter: int = 8,
        x0: Optional[np.ndarray] = None,
    ) -> KrylovResult:
        """Exact FP64 GPU right-FGMRES (CGS2 Arnoldi, device-resident basis, CPU true-residual check)."""
        self._check_deadline("gpu_fgmres")
        cp = self.cp
        t0 = time.perf_counter()
        h = getattr(precond, "__self__", None)
        k = getattr(matvec, "__self__", None)
        try:
            is_proxy = isinstance(k, _ResidentTangentProxy) and self._is_resident_tangent(k)
            if not (sparse.issparse(k) or is_proxy) or h is None or not hasattr(h, "p0"):
                raise CudaRuntimeError("unsupported_operator_for_gpu_fgmres")
            g, _direct = self._prepare_resident_hierarchy(h, k)
            n = int(len(rhs))
            m = min(int(restart), n)
            free_b, _ = cp.cuda.runtime.memGetInfo()
            basis_bytes = 8 * (2 * m + 1) * n
            if int(free_b) < basis_bytes + self.headroom_bytes:
                raise CudaOutOfMemoryError(
                    f"fgmres_basis_exceeds_free_gpu_memory:free={free_b},required={basis_bytes + self.headroom_bytes}"
                )
            b = cp.asarray(rhs, dtype=cp.float64)
            x = cp.zeros_like(b) if x0 is None else cp.asarray(x0, dtype=cp.float64).copy()
            bn = float(cp.linalg.norm(b))
            tol = max(float(rtol) * bn, float(atol))
            r = b - g.a @ x
            beta = float(cp.linalg.norm(r))
            hist: List[float] = [beta]
            total = 0
            ok = beta <= tol
            aborted: Optional[str] = None

            for _cycle in range(int(maxiter)):
                if ok:
                    break
                if not math.isfinite(beta):
                    aborted = "nonfinite_residual"
                    break
                v_basis = cp.empty((m + 1, n), dtype=cp.float64)
                z_basis = cp.empty((m, n), dtype=cp.float64)
                h_mat = np.zeros((m + 1, m), dtype=np.float64)
                gc = np.zeros(m + 1, dtype=np.float64)
                cs = np.zeros(m, dtype=np.float64)
                sn = np.zeros(m, dtype=np.float64)
                v_basis[0] = r / beta
                gc[0] = beta
                done = 0
                try:
                    for j in range(m):
                        self._check_deadline("gpu_fgmres_iter")
                        z = g.apply(v_basis[j])
                        z_basis[j] = z
                        w = g.a @ z
                        total += 1
                        basis = v_basis[: j + 1]
                        h1 = basis @ w
                        w = w - h1 @ basis
                        h2 = basis @ w
                        w = w - h2 @ basis
                        h_mat[: j + 1, j] = (h1 + h2).get()
                        wn = float(cp.linalg.norm(w))
                        if not math.isfinite(wn):
                            aborted = "nonfinite_matvec"
                            break
                        h_mat[j + 1, j] = wn
                        if wn > 0.0:
                            v_basis[j + 1] = w / wn
                        for i in range(j):
                            tmp = cs[i] * h_mat[i, j] + sn[i] * h_mat[i + 1, j]
                            h_mat[i + 1, j] = -sn[i] * h_mat[i, j] + cs[i] * h_mat[i + 1, j]
                            h_mat[i, j] = tmp
                        denom = float(np.hypot(h_mat[j, j], h_mat[j + 1, j]))
                        cs[j] = h_mat[j, j] / denom if denom > 0.0 else 1.0
                        sn[j] = h_mat[j + 1, j] / denom if denom > 0.0 else 0.0
                        h_mat[j, j] = cs[j] * h_mat[j, j] + sn[j] * h_mat[j + 1, j]
                        h_mat[j + 1, j] = 0.0
                        gc[j + 1] = -sn[j] * gc[j]
                        gc[j] = cs[j] * gc[j]
                        done = j + 1
                        hist.append(abs(float(gc[j + 1])))
                        if abs(float(gc[j + 1])) <= tol or wn == 0.0:
                            break
                    if aborted or done == 0:
                        break
                    y = np.zeros(done, dtype=np.float64)
                    for i in range(done - 1, -1, -1):
                        y[i] = (
                            (gc[i] - float(h_mat[i, i + 1 : done] @ y[i + 1 :])) / h_mat[i, i]
                            if h_mat[i, i] != 0.0
                            else 0.0
                        )
                    x += cp.asarray(y, dtype=cp.float64) @ z_basis[:done]
                    r = b - g.a @ x
                    beta = float(cp.linalg.norm(r))
                    hist.append(beta)
                    ok = beta <= tol
                finally:
                    del v_basis, z_basis

            if is_proxy:
                true_res = float(cp.linalg.norm(g.a @ x - b))
                xh = x.get()
            else:
                xh = x.get()
                true_res = float(np.linalg.norm(matvec(xh) - rhs))
            if not (math.isfinite(true_res) and np.all(np.isfinite(xh))):
                raise CudaNumericalError("nonfinite_gpu_fgmres_direction")
            ok = bool(ok and true_res <= tol)
            self.stats["gpu_fgmres"] += 1
            self.stats["gpu_fgmres_converged"] += int(ok)
            self.stats["gpu_fgmres_ms"] += (time.perf_counter() - t0) * 1000.0
            self._record_mem()
            return KrylovResult(
                x=xh,
                iters=total,
                converged=ok,
                residual_norm=true_res,
                rhs_norm=bn,
                residual_history=hist,
                aborted_reason=None if ok else (aborted or "maxiter"),
            )
        except Exception as exc:
            raise self._wrap_exc("gpu_fgmres", exc) from exc

    def close(self) -> None:
        """Release all per-solve device references and reclaim unused pool blocks."""
        if self._resident_precond_hier is not None:
            self._resident_precond_hier.close()
            self._resident_precond_hier = None
        if self._resident is not None:
            self._resident.close()
            self._resident = None
        if self._tangent_dev is not None:
            self._tangent_dev.close()
            self._tangent_dev = None
        if self._residual_dev is not None:
            self._residual_dev.close()
            self._residual_dev = None
        self._diag_slots_dev = None
        self._diag_raw_blks_dev = None
        self._diag_inv_blks_dev = None
        self._diag_non_spd_flag = None
        self._kdevice = None
        self._khost = None
        self._khost_data = None
        self._hier_host = None
        self._lu_host = None
        try:
            self.cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def _failed_output(
    problem: ExplicitMeshProblem,
    *,
    method_name: str,
    failure_reason: str,
    timed_out: bool = False,
    memory_exceeded: bool = False,
    wall_ms: float = 0.0,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> SolverOutput:
    n_states = int(len(problem.load_schedule))
    n_nodes = int(problem.coordinates_m.shape[0])
    return SolverOutput(
        method=method_name,
        reported_converged=False,
        u_m=np.zeros((n_states, n_nodes, 3), dtype=np.float64),
        reaction_forces_n=np.zeros((n_states, n_nodes, 3), dtype=np.float64),
        total_iters=0,
        total_cutbacks=0,
        total_substeps=0,
        total_ls_evals=0,
        rejected_initial_guesses=0,
        setup_ms=0.0,
        assembly_ms=0.0,
        linear_solve_ms=0.0,
        residual_ls_ms=0.0,
        total_wall_ms=float(wall_ms),
        failure_reason=failure_reason,
        timed_out=bool(timed_out),
        memory_exceeded=bool(memory_exceeded),
        extra_meta=dict(extra_meta or {}),
    )


def _run_gpu_multilevel(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method: str,
    deadline: float,
    probe: CudaProbeResult,
    force_multilevel: bool,
    gpu_variant: str = DEFAULT_GPU_VARIANT,
    _resident_precond_min_free_dofs: int = RESIDENT_PRECOND_MIN_FREE_DOFS,
) -> Tuple[SolverOutput, Dict[str, Any]]:
    """Run one multilevel solve using explicit per-solve GPU injection (no global patch)."""
    t_start = time.perf_counter()
    requested_variant = validate_gpu_variant(gpu_variant)
    n_free_dofs = int(3 * np.count_nonzero(~np.asarray(problem.clamped_nodes, dtype=np.bool_)))
    if requested_variant == GPU_VARIANT_RESIDENT_PRECOND and n_free_dofs < int(_resident_precond_min_free_dofs):
        effective_variant = GPU_VARIANT_NAME
        dispatch_reason = f"below_min_free_dofs:{n_free_dofs}<{int(_resident_precond_min_free_dofs)}"
    elif requested_variant == GPU_VARIANT_RESIDENT_PRECOND:
        effective_variant = GPU_VARIANT_RESIDENT_PRECOND
        dispatch_reason = f"resident_precond_active:{n_free_dofs}>={int(_resident_precond_min_free_dofs)}"
    else:
        effective_variant = GPU_VARIANT_NAME
        dispatch_reason = "default_spectral_resident"

    session = CudaSolveSession(settings, deadline=deadline, probe=probe, gpu_variant=effective_variant)
    use_rp = effective_variant == GPU_VARIANT_RESIDENT_PRECOND
    diag_fn = session.gpu_diag_inverse if use_rp else injected_diag_inverse
    hier_builder = session.build_gpu_hierarchy if use_rp else None
    gal_refresher = session.refresh_gpu_galerkin if use_rp else None
    try:
        if method == "adaptive_p1_injected":
            decision = select_route(
                problem,
                settings,
                policy=POLICY_ALG,
                force_route=ROUTE_V06_MULTILEVEL if force_multilevel else None,
            )
            selector_ms = float(decision.selector_ms)
            cfg = dict(V07_MULTILEVEL_CONFIG)
            cfg["mf_selector"] = False
            cfg["cost_ref"] = GPU_GALERKIN_COST_REF
            out = _solve_v06_impl(
                problem,
                settings,
                method_name=f"{V07_MULTILEVEL_DELEGATE_NAME}_cuda_{effective_variant}",
                config=cfg,
                cache_factory=session.cache_factory,
                diag_inverse=diag_fn,
                spectral_radius=session.estimate_spectral_radius,
                pcg_solver=session.safeguarded_pcg,
                fgmres_solver=session.right_fgmres,
                hierarchy_builder=hier_builder,
                galerkin_refresher=gal_refresher,
            )
            measured_ms = (time.perf_counter() - t_start) * 1000.0
            total_ms = max(measured_ms, float(out.total_wall_ms))
            extra: Dict[str, Any] = dict(out.extra_meta or {})
            extra["route_decision"] = decision.to_dict()
            extra["delegated_method"] = out.method
            extra["initial_route"] = decision.route
            extra["delegated_route"] = ROUTE_V06_MULTILEVEL
            extra["selector_ms"] = selector_ms
            extra["candidate_wall_ms"] = total_ms
            extra["runtime_fallback"] = False
            counts = dict(extra.get("p1_kernel_calls", {}))
            extra["p1_kernel_calls"] = counts
            extra["p1_kernels"] = [
                name
                for name in ("fused_assemble_tangent", "csc_diag_block_gather")
                if counts.get(name, 0) > 0
            ]
            extra["kernel_injection"] = f"per_solve_explicit_cuda_{effective_variant}"
            extra["requested_gpu_variant"] = requested_variant
            extra["effective_gpu_variant"] = effective_variant
            extra["resident_precond_dispatch_reason"] = dispatch_reason
            out.method = f"{V08_P1_INJECTED_METHOD}_cuda"
            out.extra_meta = extra
            out.setup_ms = float(out.setup_ms) + selector_ms
            out.total_wall_ms = total_ms
        elif method == "v06_multilevel":
            cfg = dict(FROZEN_V06_CONFIG)
            cfg["regime_selector"] = False
            cfg["mf_selector"] = False
            cfg["cost_ref"] = GPU_GALERKIN_COST_REF
            out = _solve_v06_impl(
                problem,
                settings,
                method_name=f"{FROZEN_V06_CANDIDATE_NAME}_cuda_{effective_variant}",
                config=cfg,
                cache_factory=session.cache_factory,
                diag_inverse=diag_fn,
                spectral_radius=session.estimate_spectral_radius,
                pcg_solver=session.safeguarded_pcg,
                fgmres_solver=session.right_fgmres,
                hierarchy_builder=hier_builder,
                galerkin_refresher=gal_refresher,
            )
            extra = dict(out.extra_meta or {})
            extra["kernel_injection"] = f"per_solve_explicit_cuda_{effective_variant}"
            extra["requested_gpu_variant"] = requested_variant
            extra["effective_gpu_variant"] = effective_variant
            extra["resident_precond_dispatch_reason"] = dispatch_reason
            out.extra_meta = extra
        else:
            raise CudaUnavailableError(f"cuda_unsupported_for_method:{method}")

        if float(out.total_wall_ms) > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
            out.timed_out = True
            out.reported_converged = False
            reason = f"candidate_timeout_exceeded:{out.total_wall_ms:.1f}ms"
            out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"

        telemetry = dict(session.stats)
        telemetry["requested_gpu_variant"] = requested_variant
        telemetry["effective_gpu_variant"] = effective_variant
        telemetry["resident_precond_dispatch_reason"] = dispatch_reason
        return out, telemetry
    finally:
        session.close()


def _attach_backend_meta(
    out: SolverOutput,
    *,
    requested_backend: str,
    active_backend: str,
    attempted_backends: List[str],
    route_reason: str,
    fallback_occurred: bool,
    fallback_reason: Optional[str],
    fallback_policy: str,
    probe: Optional[CudaProbeResult] = None,
    gpu_telemetry: Optional[Dict[str, Any]] = None,
    gpu_attempt_wall_ms: Optional[float] = None,
    gpu_remaining_budget_s: Optional[float] = None,
    backend_probe_ms: Optional[float] = None,
    backend_call_wall_ms: Optional[float] = None,
) -> SolverOutput:
    extra = dict(out.extra_meta or {})
    extra["requested_backend"] = requested_backend
    extra["active_backend"] = active_backend
    extra["attempted_backends"] = list(attempted_backends)
    extra["backend_route_reason"] = route_reason
    extra["gpu_fallback_occurred"] = bool(fallback_occurred)
    extra["gpu_fallback_reason"] = fallback_reason
    extra["gpu_fallback_policy"] = fallback_policy
    if probe is not None:
        extra["cuda_probe"] = probe.to_dict()
    if gpu_telemetry is not None:
        extra["gpu_telemetry"] = dict(gpu_telemetry)
    if gpu_attempt_wall_ms is not None:
        extra["gpu_attempt_wall_ms"] = float(gpu_attempt_wall_ms)
    if gpu_remaining_budget_s is not None:
        extra["gpu_remaining_budget_s"] = float(gpu_remaining_budget_s)
    if backend_probe_ms is not None:
        extra["backend_probe_ms"] = float(backend_probe_ms)
    if backend_call_wall_ms is not None:
        extra["backend_call_wall_ms"] = float(backend_call_wall_ms)
    out.extra_meta = extra
    return out


def _apply_post_solve_resource_guards(
    out: SolverOutput,
    *,
    t_start: float,
    settings: SolverSettings,
    rss_fn: Callable[[], Optional[float]],
) -> float:
    """Enforce soft wall-time and host RSS caps across the full backend call."""
    call_wall_ms = (time.perf_counter() - t_start) * 1000.0
    if call_wall_ms > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
        out.timed_out = True
        out.reported_converged = False
        reason = f"backend_timeout_exceeded:{call_wall_ms:.1f}ms>{float(settings.timeout_s) * 1000.0:.1f}ms"
        out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"
    rss_after = rss_fn()
    if rss_after is not None and rss_after > float(settings.memory_cap_mb) and not bool(out.memory_exceeded):
        out.memory_exceeded = True
        out.reported_converged = False
        reason = f"host_rss_cap_exceeded:{rss_after:.1f}MiB>{float(settings.memory_cap_mb):.1f}MiB"
        out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"
    return call_wall_ms


def solve_with_backend(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method: str,
    backend: str,
    cpu_runner: Callable[[ExplicitMeshProblem, SolverSettings, str], SolverOutput],
    gpu_variant: str = DEFAULT_GPU_VARIANT,
    _probe_fn: Optional[Callable[..., CudaProbeResult]] = None,
    _gpu_runner: Optional[Callable[..., Tuple[SolverOutput, Dict[str, Any]]]] = None,
    _rss_fn: Optional[Callable[[], Optional[float]]] = None,
    _auto_min_free_dofs: int = GPU_AUTO_MIN_FREE_DOFS,
    _resident_precond_min_free_dofs: int = RESIDENT_PRECOND_MIN_FREE_DOFS,
) -> SolverOutput:
    """Dispatch a validated problem across ``cpu``, ``cuda``, or conservative ``auto``."""
    backend = validate_backend_name(backend)
    gpu_variant = validate_gpu_variant(gpu_variant)
    probe_fn = probe_cuda_availability if _probe_fn is None else _probe_fn
    if _gpu_runner is None:

        def gpu_runner(prob: ExplicitMeshProblem, cfg: SolverSettings, **kw: Any) -> Tuple[SolverOutput, Dict[str, Any]]:
            return _run_gpu_multilevel(
                prob,
                cfg,
                gpu_variant=gpu_variant,
                _resident_precond_min_free_dofs=_resident_precond_min_free_dofs,
                **kw,
            )

    else:
        gpu_runner = _gpu_runner
    rss_fn = _current_rss_mib if _rss_fn is None else _rss_fn

    if backend == "cpu":
        out = cpu_runner(problem, settings, method)
        return _attach_backend_meta(
            out,
            requested_backend="cpu",
            active_backend="cpu",
            attempted_backends=["cpu"],
            route_reason="explicit_cpu",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy="disabled_cpu_only",
        )

    n_nodes = int(problem.coordinates_m.shape[0])
    n_tets = int(problem.tetra_cells.shape[0])
    n_free_dofs = int(3 * np.count_nonzero(~np.asarray(problem.clamped_nodes, dtype=np.bool_)))
    est_bytes = estimate_gpu_memory_bytes(n_nodes, n_tets, n_free_dofs)

    if backend == "cuda":
        if method not in GPU_SUPPORTED_METHODS:
            raise CudaUnavailableError(
                f"cuda_unsupported_for_method:{method};supported={list(GPU_SUPPORTED_METHODS)}"
            )
        t_start = time.perf_counter()
        deadline = t_start + float(settings.timeout_s)
        probe = probe_fn(required_bytes=est_bytes, headroom_bytes=MIN_DEVICE_HEADROOM_BYTES)
        probe_ms = (time.perf_counter() - t_start) * 1000.0
        if not probe.available:
            if "insufficient_free_memory" in probe.reason:
                raise CudaOutOfMemoryError(probe.reason)
            raise CudaUnavailableError(probe.reason)

        if time.perf_counter() > deadline:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_cuda",
                    failure_reason=f"gpu_timeout_during_probe:{elapsed_ms:.1f}ms",
                    timed_out=True,
                    wall_ms=elapsed_ms,
                ),
                requested_backend="cuda",
                active_backend="cuda",
                attempted_backends=["cuda"],
                route_reason="explicit_cuda_timeout",
                fallback_occurred=False,
                fallback_reason=None,
                fallback_policy="explicit_cuda_no_fallback",
                probe=probe,
                gpu_attempt_wall_ms=elapsed_ms,
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=elapsed_ms,
            )

        rss_now = rss_fn()
        if rss_now is not None and rss_now > float(settings.memory_cap_mb):
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_cuda",
                    failure_reason=f"host_rss_cap_exceeded:{rss_now:.1f}MiB>{settings.memory_cap_mb:.1f}MiB",
                    memory_exceeded=True,
                    wall_ms=elapsed_ms,
                ),
                requested_backend="cuda",
                active_backend="cuda",
                attempted_backends=["cuda"],
                route_reason="explicit_cuda_host_rss_exceeded",
                fallback_occurred=False,
                fallback_reason=None,
                fallback_policy="explicit_cuda_no_fallback",
                probe=probe,
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=elapsed_ms,
            )

        try:
            out, gpu_telemetry = gpu_runner(
                problem,
                settings,
                method=method,
                deadline=deadline,
                probe=probe,
                force_multilevel=True,
            )
        except CudaTimeoutError as exc:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_cuda",
                    failure_reason=str(exc),
                    timed_out=True,
                    wall_ms=elapsed_ms,
                ),
                requested_backend="cuda",
                active_backend="cuda",
                attempted_backends=["cuda"],
                route_reason="explicit_cuda_timeout",
                fallback_occurred=False,
                fallback_reason=None,
                fallback_policy="explicit_cuda_no_fallback",
                probe=probe,
                gpu_attempt_wall_ms=elapsed_ms,
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=elapsed_ms,
            )

        # No fake GPU claim: explicit CUDA solves with nonzero iterations must execute real GPU kernels.
        if (
            out.reported_converged
            and out.total_iters > 0
            and (int(gpu_telemetry.get("gpu_assembly", 0)) <= 0 or int(gpu_telemetry.get("gpu_residual", 0)) <= 0)
        ):
            raise CudaFakeExecutionError(
                f"cuda_no_gpu_kernels_executed:assembly={gpu_telemetry.get('gpu_assembly', 0)},"
                f"residual={gpu_telemetry.get('gpu_residual', 0)}"
            )

        call_wall_ms = _apply_post_solve_resource_guards(out, t_start=t_start, settings=settings, rss_fn=rss_fn)
        return _attach_backend_meta(
            out,
            requested_backend="cuda",
            active_backend="cuda",
            attempted_backends=["cuda"],
            route_reason="explicit_cuda",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy="explicit_cuda_no_fallback",
            probe=probe,
            gpu_telemetry=gpu_telemetry,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=call_wall_ms,
        )

    # backend == "auto": deterministic, conservatively validated routing with budgeted CPU fallback
    # restricted strictly to AUTO_FALLBACK_EXCEPTIONS (OOM / CUDA device runtime faults).
    fallback_policy = "auto_defined_device_fault_only_with_remaining_budget"
    if method not in GPU_SUPPORTED_METHODS:
        out = cpu_runner(problem, settings, method)
        return _attach_backend_meta(
            out,
            requested_backend="auto",
            active_backend="cpu",
            attempted_backends=["cpu"],
            route_reason=f"auto_cpu_method_unsupported:{method}",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy=fallback_policy,
        )

    if n_free_dofs < int(_auto_min_free_dofs) or n_tets <= 0:
        out = cpu_runner(problem, settings, method)
        return _attach_backend_meta(
            out,
            requested_backend="auto",
            active_backend="cpu",
            attempted_backends=["cpu"],
            route_reason=f"auto_cpu_below_min_dof_threshold:{n_free_dofs}<{int(_auto_min_free_dofs)}",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy=fallback_policy,
        )

    t_start = time.perf_counter()
    deadline = t_start + float(settings.timeout_s)
    probe = probe_fn(required_bytes=est_bytes, headroom_bytes=MIN_DEVICE_HEADROOM_BYTES)
    probe_ms = (time.perf_counter() - t_start) * 1000.0
    if not probe.available:
        elapsed_s = time.perf_counter() - t_start
        remaining_s = float(settings.timeout_s) - elapsed_s
        if remaining_s <= 0.0:
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_auto",
                    failure_reason=f"auto_timeout_during_probe:{probe_ms:.1f}ms",
                    timed_out=True,
                    wall_ms=probe_ms,
                ),
                requested_backend="auto",
                active_backend="cpu",
                attempted_backends=["cpu"],
                route_reason=f"auto_cpu_cuda_preflight_declined_timeout:{probe.reason}",
                fallback_occurred=False,
                fallback_reason="timeout_budget_exhausted",
                fallback_policy=fallback_policy,
                probe=probe,
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=probe_ms,
            )
        cpu_cfg = dataclasses.replace(
            settings,
            timeout_s=float(remaining_s),
            timeout_penalty_s=float(max(remaining_s, float(settings.timeout_penalty_s))),
        )
        out = cpu_runner(problem, cpu_cfg, method)
        call_wall_ms = _apply_post_solve_resource_guards(out, t_start=t_start, settings=settings, rss_fn=rss_fn)
        return _attach_backend_meta(
            out,
            requested_backend="auto",
            active_backend="cpu",
            attempted_backends=["cpu"],
            route_reason=f"auto_cpu_cuda_preflight_declined:{probe.reason}",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy=fallback_policy,
            probe=probe,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=call_wall_ms,
        )

    if time.perf_counter() > deadline:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return _attach_backend_meta(
            _failed_output(
                problem,
                method_name=f"{method}_cuda",
                failure_reason=f"gpu_timeout_during_probe:{elapsed_ms:.1f}ms",
                timed_out=True,
                wall_ms=elapsed_ms,
            ),
            requested_backend="auto",
            active_backend="cuda",
            attempted_backends=["cuda"],
            route_reason="auto_cuda_timeout_no_fallback",
            fallback_occurred=False,
            fallback_reason="timeout_budget_exhausted",
            fallback_policy=fallback_policy,
            probe=probe,
            gpu_attempt_wall_ms=elapsed_ms,
            gpu_remaining_budget_s=0.0,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=elapsed_ms,
        )

    rss_pre = rss_fn()
    if rss_pre is not None and rss_pre > float(settings.memory_cap_mb):
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return _attach_backend_meta(
            _failed_output(
                problem,
                method_name=f"{method}_cuda",
                failure_reason=f"host_rss_cap_exceeded:{rss_pre:.1f}MiB>{settings.memory_cap_mb:.1f}MiB",
                memory_exceeded=True,
                wall_ms=elapsed_ms,
            ),
            requested_backend="auto",
            active_backend="cuda",
            attempted_backends=["cuda"],
            route_reason="auto_cuda_host_rss_exceeded",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy=fallback_policy,
            probe=probe,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=elapsed_ms,
        )

    try:
        out, gpu_telemetry = gpu_runner(
            problem,
            settings,
            method=method,
            deadline=deadline,
            probe=probe,
            force_multilevel=(n_free_dofs < GPU_AUTO_MIN_FREE_DOFS),
        )
        if (
            out.reported_converged
            and out.total_iters > 0
            and (int(gpu_telemetry.get("gpu_assembly", 0)) <= 0 or int(gpu_telemetry.get("gpu_residual", 0)) <= 0)
        ):
            raise CudaFakeExecutionError("cuda_no_gpu_kernels_executed")
        # Preserve GPU numerical non-convergence honestly (never silently mask with CPU fallback).
        call_wall_ms = _apply_post_solve_resource_guards(out, t_start=t_start, settings=settings, rss_fn=rss_fn)
        return _attach_backend_meta(
            out,
            requested_backend="auto",
            active_backend="cuda",
            attempted_backends=["cuda"],
            route_reason="auto_cuda_validated",
            fallback_occurred=False,
            fallback_reason=None,
            fallback_policy=fallback_policy,
            probe=probe,
            gpu_telemetry=gpu_telemetry,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=call_wall_ms,
        )
    except CudaTimeoutError as exc:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return _attach_backend_meta(
            _failed_output(
                problem,
                method_name=f"{method}_cuda",
                failure_reason=f"gpu_timeout_no_fallback:{exc}",
                timed_out=True,
                wall_ms=elapsed_ms,
            ),
            requested_backend="auto",
            active_backend="cuda",
            attempted_backends=["cuda"],
            route_reason="auto_cuda_timeout_no_fallback",
            fallback_occurred=False,
            fallback_reason="timeout_budget_exhausted",
            fallback_policy=fallback_policy,
            probe=probe,
            gpu_attempt_wall_ms=elapsed_ms,
            gpu_remaining_budget_s=0.0,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=elapsed_ms,
        )
    except (CudaNumericalError, CudaFakeExecutionError):
        # Never mask numerical non-finiteness or missing GPU kernel execution with CPU fallback.
        raise
    except AUTO_FALLBACK_EXCEPTIONS as exc:
        elapsed_s = time.perf_counter() - t_start
        gpu_attempt_ms = elapsed_s * 1000.0
        remaining_s = float(settings.timeout_s) - elapsed_s
        min_needed_s = AUTO_FALLBACK_MIN_REMAINING_FRACTION * float(settings.timeout_s)
        fallback_reason = f"{type(exc).__name__}:{exc}"

        rss_now = rss_fn()
        if rss_now is not None and rss_now > float(settings.memory_cap_mb):
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_cuda",
                    failure_reason=(
                        f"gpu_failed_host_rss_cap_exceeded:{rss_now:.1f}MiB>{settings.memory_cap_mb:.1f}MiB;"
                        f"{fallback_reason}"
                    ),
                    memory_exceeded=True,
                    wall_ms=gpu_attempt_ms,
                ),
                requested_backend="auto",
                active_backend="cuda",
                attempted_backends=["cuda"],
                route_reason="auto_cuda_failed_host_rss_exceeded",
                fallback_occurred=False,
                fallback_reason=fallback_reason,
                fallback_policy=fallback_policy,
                probe=probe,
                gpu_attempt_wall_ms=gpu_attempt_ms,
                gpu_remaining_budget_s=max(0.0, remaining_s),
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=gpu_attempt_ms,
            )

        if remaining_s <= 0.0 or remaining_s < min_needed_s:
            return _attach_backend_meta(
                _failed_output(
                    problem,
                    method_name=f"{method}_cuda",
                    failure_reason=(
                        f"gpu_failed_insufficient_remaining_budget:"
                        f"remaining={max(0.0, remaining_s):.2f}s<min={min_needed_s:.2f}s;{fallback_reason}"
                    ),
                    timed_out=True,
                    wall_ms=gpu_attempt_ms,
                ),
                requested_backend="auto",
                active_backend="cuda",
                attempted_backends=["cuda"],
                route_reason="auto_cuda_failed_insufficient_time_budget",
                fallback_occurred=False,
                fallback_reason=fallback_reason,
                fallback_policy=fallback_policy,
                probe=probe,
                gpu_attempt_wall_ms=gpu_attempt_ms,
                gpu_remaining_budget_s=max(0.0, remaining_s),
                backend_probe_ms=probe_ms,
                backend_call_wall_ms=gpu_attempt_ms,
            )

        cpu_settings = dataclasses.replace(
            settings,
            timeout_s=float(remaining_s),
            timeout_penalty_s=float(max(remaining_s, float(settings.timeout_penalty_s))),
        )
        cpu_out = cpu_runner(problem, cpu_settings, method)
        total_ms = max((time.perf_counter() - t_start) * 1000.0, gpu_attempt_ms + float(cpu_out.total_wall_ms))
        cpu_out.total_wall_ms = total_ms
        call_wall_ms = _apply_post_solve_resource_guards(cpu_out, t_start=t_start, settings=settings, rss_fn=rss_fn)

        return _attach_backend_meta(
            cpu_out,
            requested_backend="auto",
            active_backend="cpu",
            attempted_backends=["cuda", "cpu"],
            route_reason="auto_cuda_runtime_fallback_to_cpu",
            fallback_occurred=True,
            fallback_reason=fallback_reason,
            fallback_policy=fallback_policy,
            probe=probe,
            gpu_attempt_wall_ms=gpu_attempt_ms,
            gpu_remaining_budget_s=remaining_s,
            backend_probe_ms=probe_ms,
            backend_call_wall_ms=call_wall_ms,
        )
