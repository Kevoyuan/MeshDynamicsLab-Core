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
from ..multilevel_research.candidate import FROZEN_V06_CANDIDATE_NAME, FROZEN_V06_CONFIG
from ..multilevel_research.krylov import KrylovResult
from ..multilevel_research.mechanisms import _solve_v06_impl

DEFAULT_BACKEND = "cpu"
BACKEND_CHOICES: Tuple[str, ...] = ("cpu", "cuda", "auto")
GPU_SUPPORTED_METHODS: Tuple[str, ...] = ("adaptive_p1_injected", "v06_multilevel")
GPU_VARIANT_NAME = "spectral_resident"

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
        self.indptr = cp.asarray(csr.indptr, dtype=cp.int32)
        self.indices = cp.asarray(csr.indices, dtype=cp.int32)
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
    ) -> None:
        cp, csr_ctor, solve_triangular = _import_cupy()
        self.cp = cp
        self.csr_ctor = csr_ctor
        self.solve_triangular = solve_triangular
        self.settings = settings
        self.deadline = float(deadline)
        self.headroom_bytes = int(headroom_bytes)
        self.probe = probe

        self._tangent_dev: Optional[_FusedTangentDevice] = None
        self._residual_dev: Optional[_ResidualDevice] = None
        self._kdevice: Any = None
        self._khost: Any = None
        self._khost_data: Any = None
        self._hier_host: Any = None
        self._lu_host: Any = None
        self._resident: Optional[_ResidentHierarchy] = None
        self._dinv_kernel = self.cp.RawKernel(_DINV3_CUDA, "dinv3", options=("--fmad=false",))

        self.stats: Dict[str, Any] = {
            "variant": GPU_VARIANT_NAME,
            "gpu_assembly": 0,
            "gpu_residual": 0,
            "gpu_rho": 0,
            "gpu_pcg": 0,
            "gpu_pcg_handoff": 0,
            "gpu_fgmres": 0,
            "gpu_fgmres_converged": 0,
            "gpu_build": 0,
            "gpu_refresh": 0,
            "resident_csr_reuse": 0,
            "direct_coarse_uploads": 0,
            "lu_reconstruct_fallbacks": 0,
            "gpu_topology_ms": 0.0,
            "gpu_assembly_ms": 0.0,
            "gpu_residual_setup_ms": 0.0,
            "gpu_residual_ms": 0.0,
            "gpu_rho_ms": 0.0,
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
                    cp.cuda.Stream.null.synchronize()
                    session.stats["gpu_topology_ms"] += (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                d = session._tangent_dev
                f_inv_t, c1_e = state_tuple
                v_dev = d.compute(
                    cp.asarray(f_inv_t, dtype=cp.float64),
                    cp.asarray(c1_e, dtype=cp.float64),
                    mu,
                    lam,
                )
                got = v_dev.get()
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
                ans = session._residual_dev.evaluate(u_m, mu, lam)
                session.stats["gpu_residual"] += 1
                session.stats["gpu_residual_ms"] += (time.perf_counter() - t0) * 1000.0
                session._record_mem()
                return ans
            except Exception as exc:
                raise session._wrap_exc("gpu_residual", exc) from exc

        cache.assemble_tangent_from_state = _assemble_tangent
        cache.energy_and_force_with_state = _evaluate_residual
        return cache

    def estimate_spectral_radius(
        self,
        matvec: Any,
        inv_blks: np.ndarray,
        seed: int = 12345,
        n_iters: int = 15,
        v0: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        self._check_deadline("gpu_spectral_radius")
        t0 = time.perf_counter()
        k = getattr(matvec, "__self__", None)
        try:
            if not sparse.issparse(k):
                raise CudaRuntimeError("unsupported_nonsparse_operator_for_gpu_spectral_radius")
            if self._is_resident_tangent(k):
                a_dev = self._kdevice
            else:
                a_dev = _to_gpu_csr(self.cp, self.csr_ctor, k)
            ans = _gpu_spectral_power(
                self.cp,
                a_dev,
                inv_blks,
                seed=seed,
                n_iters=n_iters,
                v0=v0,
                dinv_kernel=self._dinv_kernel,
            )
            self.stats["gpu_rho"] += 1
            self.stats["gpu_rho_ms"] += (time.perf_counter() - t0) * 1000.0
            self._record_mem()
            return ans
        except Exception as exc:
            raise self._wrap_exc("gpu_spectral_radius", exc) from exc

    def _prepare_resident_hierarchy(self, h: Any, k: Any) -> Tuple[_ResidentHierarchy, bool]:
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
            if x0 is not None or not sparse.issparse(k) or h is None or not hasattr(h, "p0"):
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
            if not sparse.issparse(k) or h is None or not hasattr(h, "p0"):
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
        if self._resident is not None:
            self._resident.close()
            self._resident = None
        if self._tangent_dev is not None:
            self._tangent_dev.close()
            self._tangent_dev = None
        if self._residual_dev is not None:
            self._residual_dev.close()
            self._residual_dev = None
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
) -> Tuple[SolverOutput, Dict[str, Any]]:
    """Run one multilevel solve using explicit per-solve GPU injection (no global patch)."""
    t_start = time.perf_counter()
    session = CudaSolveSession(settings, deadline=deadline, probe=probe)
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
                method_name=f"{V07_MULTILEVEL_DELEGATE_NAME}_cuda_{GPU_VARIANT_NAME}",
                config=cfg,
                cache_factory=session.cache_factory,
                diag_inverse=injected_diag_inverse,
                spectral_radius=session.estimate_spectral_radius,
                pcg_solver=session.safeguarded_pcg,
                fgmres_solver=session.right_fgmres,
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
            extra["kernel_injection"] = f"per_solve_explicit_cuda_{GPU_VARIANT_NAME}"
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
                method_name=f"{FROZEN_V06_CANDIDATE_NAME}_cuda_{GPU_VARIANT_NAME}",
                config=cfg,
                cache_factory=session.cache_factory,
                diag_inverse=injected_diag_inverse,
                spectral_radius=session.estimate_spectral_radius,
                pcg_solver=session.safeguarded_pcg,
                fgmres_solver=session.right_fgmres,
            )
            extra = dict(out.extra_meta or {})
            extra["kernel_injection"] = f"per_solve_explicit_cuda_{GPU_VARIANT_NAME}"
            out.extra_meta = extra
        else:
            raise CudaUnavailableError(f"cuda_unsupported_for_method:{method}")

        if float(out.total_wall_ms) > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
            out.timed_out = True
            out.reported_converged = False
            reason = f"candidate_timeout_exceeded:{out.total_wall_ms:.1f}ms"
            out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"

        telemetry = dict(session.stats)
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
    _probe_fn: Optional[Callable[..., CudaProbeResult]] = None,
    _gpu_runner: Optional[Callable[..., Tuple[SolverOutput, Dict[str, Any]]]] = None,
    _rss_fn: Optional[Callable[[], Optional[float]]] = None,
    _auto_min_free_dofs: int = GPU_AUTO_MIN_FREE_DOFS,
) -> SolverOutput:
    """Dispatch a validated problem across ``cpu``, ``cuda``, or conservative ``auto``."""
    backend = validate_backend_name(backend)
    probe_fn = probe_cuda_availability if _probe_fn is None else _probe_fn
    gpu_runner = _run_gpu_multilevel if _gpu_runner is None else _gpu_runner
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
