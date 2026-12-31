"""Safeguarded Krylov solvers for v0.6 (exact unshifted operator, SPD-guarded PCG + right FGMRES).

The operator passed in is ALWAYS the exact assembled/matrix-free tangent action K(u)v.
Preconditioners may be shifted, stale, or regularized; the returned iterate always
minimizes the TRUE unpreconditioned residual.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

Matvec = Callable[[np.ndarray], np.ndarray]


@dataclass
class KrylovResult:
    x: np.ndarray
    iters: int
    converged: bool
    non_spd: bool = False
    residual_norm: float = float("nan")
    rhs_norm: float = float("nan")
    residual_history: List[float] = field(default_factory=list)
    aborted_reason: Optional[str] = None


def safeguarded_pcg(
    matvec: Matvec,
    precond: Matvec,
    rhs: np.ndarray,
    *,
    rtol: float,
    atol: float,
    maxiter: int = 60,
    x0: Optional[np.ndarray] = None,
) -> KrylovResult:
    """Preconditioned CG with strict curvature safeguards.

    Aborts immediately (non_spd=True) on r^T z <= 0 or p^T K p <= 0 or any nonfinite value.
    """
    n = rhs.shape[0]
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    r = rhs - matvec(x) if x0 is not None else rhs.copy()
    bnorm = float(np.linalg.norm(rhs))
    tol = max(rtol * bnorm, atol)
    hist: List[float] = []
    if bnorm <= tol:
        return KrylovResult(x=x, iters=0, converged=True, residual_norm=float(np.linalg.norm(r)), rhs_norm=bnorm)
    rnorm = float(np.linalg.norm(r))
    hist.append(rnorm)
    if not np.isfinite(rnorm):
        return KrylovResult(x=x, iters=0, converged=False, non_spd=True, residual_norm=rnorm, rhs_norm=bnorm,
                            aborted_reason="nonfinite_initial_residual")
    z = precond(r)
    rz = float(np.dot(r, z))
    if not np.isfinite(rz) or rz <= 0.0:
        return KrylovResult(x=x, iters=0, converged=False, non_spd=True, residual_norm=rnorm, rhs_norm=bnorm,
                            residual_history=hist, aborted_reason="nonpositive_rz")
    p = z.copy()
    for it in range(1, maxiter + 1):
        ap = matvec(p)
        pap = float(np.dot(p, ap))
        anorm = float(np.linalg.norm(ap))
        pnorm = float(np.linalg.norm(p))
        if (not np.isfinite(pap)) or pap <= 1.0e-14 * max(pnorm * anorm, 1.0e-300):
            return KrylovResult(x=x, iters=it, converged=False, non_spd=True, residual_norm=rnorm, rhs_norm=bnorm,
                                residual_history=hist, aborted_reason="nonpositive_curvature")
        alpha = rz / pap
        x += alpha * p
        r -= alpha * ap
        rnorm = float(np.linalg.norm(r))
        hist.append(rnorm)
        if not np.isfinite(rnorm):
            return KrylovResult(x=x, iters=it, converged=False, non_spd=True, residual_norm=rnorm, rhs_norm=bnorm,
                                residual_history=hist, aborted_reason="nonfinite_residual")
        if rnorm <= tol:
            return KrylovResult(x=x, iters=it, converged=True, residual_norm=rnorm, rhs_norm=bnorm,
                                residual_history=hist)
        z = precond(r)
        rz_new = float(np.dot(r, z))
        if (not np.isfinite(rz_new)) or rz_new <= 0.0:
            return KrylovResult(x=x, iters=it, converged=False, non_spd=True, residual_norm=rnorm, rhs_norm=bnorm,
                                residual_history=hist, aborted_reason="nonpositive_rz")
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return KrylovResult(x=x, iters=maxiter, converged=False, residual_norm=rnorm, rhs_norm=bnorm,
                        residual_history=hist, aborted_reason="maxiter")


def right_fgmres(
    matvec: Matvec,
    precond: Matvec,
    rhs: np.ndarray,
    *,
    rtol: float,
    atol: float,
    restart: int = 50,
    maxiter: int = 8,
    x0: Optional[np.ndarray] = None,
) -> KrylovResult:
    """Right-preconditioned flexible GMRES with re-orthogonalized modified Gram-Schmidt.

    Convergence is measured on the TRUE unpreconditioned residual ||b - A x||_2, so a shifted or
    stale preconditioner can never distort the achieved accuracy.
    """
    n = rhs.shape[0]
    x = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    bnorm = float(np.linalg.norm(rhs))
    tol = max(rtol * bnorm, atol)
    hist: List[float] = []
    if bnorm <= tol:
        return KrylovResult(x=x, iters=0, converged=True, residual_norm=bnorm, rhs_norm=bnorm)

    r = rhs - matvec(x) if x0 is not None else rhs.copy()
    beta = float(np.linalg.norm(r))
    hist.append(beta)
    if not np.isfinite(beta):
        return KrylovResult(x=x, iters=0, converged=False, residual_norm=beta, rhs_norm=bnorm,
                            aborted_reason="nonfinite_initial_residual")

    total_iters = 0
    m = int(min(restart, n))
    for _cycle in range(int(maxiter)):
        V = np.zeros((m + 1, n), dtype=np.float64)
        Z = np.zeros((m, n), dtype=np.float64)
        H = np.zeros((m + 1, m), dtype=np.float64)
        V[0] = r / beta
        g = np.zeros(m + 1, dtype=np.float64)
        g[0] = beta
        cs = np.zeros(m, dtype=np.float64)
        sn = np.zeros(m, dtype=np.float64)
        k_done = 0
        for j in range(m):
            z = precond(V[j])
            Z[j] = z
            w = matvec(z)
            total_iters += 1
            if not np.all(np.isfinite(w)):
                return KrylovResult(x=x, iters=total_iters, converged=False, residual_norm=beta, rhs_norm=bnorm,
                                    residual_history=hist, aborted_reason="nonfinite_matvec")
            wnorm0 = float(np.linalg.norm(w))
            for i in range(j + 1):
                hij = float(np.dot(w, V[i]))
                H[i, j] += hij
                w -= hij * V[i]
            wnorm1 = float(np.linalg.norm(w))
            if wnorm1 < 0.1 * wnorm0:  # re-orthogonalize when cancellation is severe
                for i in range(j + 1):
                    dh = float(np.dot(w, V[i]))
                    H[i, j] += dh
                    w -= dh * V[i]
                wnorm1 = float(np.linalg.norm(w))
            H[j + 1, j] = wnorm1
            if wnorm1 > 0.0:
                V[j + 1] = w / wnorm1
            # apply previous Givens rotations
            for i in range(j):
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            denom = float(np.hypot(H[j, j], H[j + 1, j]))
            if denom <= 0.0:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = H[j, j] / denom
                sn[j] = H[j + 1, j] / denom
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            k_done = j + 1
            res = abs(float(g[j + 1]))
            hist.append(res)
            if res <= tol:
                break
        # back substitution
        y = np.zeros(k_done, dtype=np.float64)
        for i in range(k_done - 1, -1, -1):
            s = g[i]
            for c in range(i + 1, k_done):
                s -= H[i, c] * y[c]
            y[i] = s / H[i, i] if H[i, i] != 0.0 else 0.0
        x += y @ Z[:k_done]
        r = rhs - matvec(x)
        beta = float(np.linalg.norm(r))
        hist.append(beta)
        if not np.isfinite(beta):
            return KrylovResult(x=x, iters=total_iters, converged=False, residual_norm=beta, rhs_norm=bnorm,
                                residual_history=hist, aborted_reason="nonfinite_residual")
        if beta <= tol:
            return KrylovResult(x=x, iters=total_iters, converged=True, residual_norm=beta, rhs_norm=bnorm,
                                residual_history=hist)
    return KrylovResult(x=x, iters=total_iters, converged=False, residual_norm=beta, rhs_norm=bnorm,
                        residual_history=hist, aborted_reason="maxiter")


def solve_linear_guarded(
    matvec: Matvec,
    precond: Matvec,
    rhs: np.ndarray,
    *,
    rtol: float,
    atol: float,
    is_spd_candidate: bool,
    maxiter_pcg: int = 60,
    restart: int = 50,
    maxiter_fgmres: int = 8,
    restart_large: int = 250,
    stats: Optional[dict] = None,
) -> KrylovResult:
    """Solve A x = b exactly; use PCG only when SPD-verified and hand off to FGMRES otherwise."""
    st = stats if stats is not None else {}
    st.setdefault("pcg_iters", 0)
    st.setdefault("fgmres_iters", 0)
    st.setdefault("indefinite_handoffs", 0)
    if is_spd_candidate:
        res = safeguarded_pcg(matvec, precond, rhs, rtol=rtol, atol=atol, maxiter=maxiter_pcg)
        st["pcg_iters"] += int(res.iters)
        if res.converged and not res.non_spd:
            return res
        if res.non_spd:
            st["indefinite_handoffs"] += 1
        x0 = res.x if np.all(np.isfinite(res.x)) else None
    else:
        x0 = None
    res2 = right_fgmres(
        matvec, precond, rhs, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter_fgmres, x0=x0
    )
    st["fgmres_iters"] += int(res2.iters)
    if res2.converged:
        return res2
    # Restarted GMRES can stagnate on indefinite tangents; escalate the restart length once.
    n = int(rhs.shape[0])
    big = min(n, int(restart_large))
    if big > int(restart):
        x0b = res2.x if np.all(np.isfinite(res2.x)) else None
        res3 = right_fgmres(
            matvec, precond, rhs, rtol=rtol, atol=atol, restart=big,
            maxiter=max(2, int(maxiter_fgmres) // 2), x0=x0b,
        )
        st["fgmres_iters"] += int(res3.iters)
        if res3.converged or res3.residual_norm < res2.residual_norm:
            return res3
    return res2
