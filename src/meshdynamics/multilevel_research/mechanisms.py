"""v0.6 H1 solver mechanisms: elasticity-aware multilevel Newton-Krylov.

Physics, contract, convergence tests, line search and load continuation are IDENTICAL to the
frozen v0.5 driver (imported untouched); only the linear-algebra regime changes.

Mechanisms
----------
A1/A2/A3 : smoothed-aggregation multilevel preconditioner (exact Galerkin coarse solve) with
           block-Chebyshev / additive-Schwarz / light-ILU smoothing, hierarchy rebuilt every
           Newton step (structural baseline, no reuse).
B        : hierarchy-aware adaptive refresh (drift + Krylov-contraction + algebraic cost model),
           algebraic regime selector (direct LU + L-BFGS vs multilevel), and exact
           matrix-free vs assembled SpMV break-even selector.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_cache import ReorderedMeshCache, compute_node_graph_csr
from ..general_mesh_research.g1_mechanisms import (
    DIRECT_LU_MAX_DOFS,
    _ew_forcing,
    _is_state_converged,
    _predict_quadratic,
)
from ..nonlinear_fem import lame_parameters
from ..solver_research.candidate import BALANCE_ABS_TOL_N, _lbfgs_two_loop

from . import hierarchy as H
from . import smoothers as S
from .krylov import right_fgmres, safeguarded_pcg, solve_linear_guarded

V06_VERSION = "0.6.0-h1"

DEFAULT_CONFIG: Dict[str, Any] = {
    "smoother": "cheb",            # cheb | schwarz | light_ilu
    "radius": 2,
    "refresh_policy": "adaptive",  # adaptive | always
    "regime_selector": True,
    "mf_selector": True,
    "deformed_rbm": True,
    "prolongator_smoothing": True,
    "drift_threshold": 0.15,
    "krylov": "guarded",           # guarded | fgmres
    "max_krylov": 120,
    "coarse_max_dofs": 2800,
    "cost_c2": 8.0,
    "cost_c3": 4.0,
    "cost_ref": 1.0,
    "rho_iters_cold": 15,
    "rho_iters_warm": 8,
    "rho_safety": 1.08,
    "direct_fill_factor": 6.0,
    "cost_spmv_ns_per_nnz": 0.75,
    "cost_mf_us_per_tet": 0.29,
    "cost_asm_us_per_tet": 2.0,
    "mf_mv_per_cycle": 4,
    "drift_iter_tolerance": 1.25,
    "schwarz_block_nodes": 48,
    "ilu_drop_tol": 5.0e-3,
    "ilu_fill_factor": 5.0,
    # Mechanism C (strictly gated; docs/v06_h0_execution.md section 5). Default OFF.
    "coarse_nl": False,
    "coarse_nl_max_steps": 2,
    "coarse_nl_max_backtrack": 4,
    "coarse_nl_min_reduction": 0.15,
}


def rcm_bandwidth(cache: ReorderedMeshCache) -> int:
    """Half-bandwidth of the RCM-ordered free-DOF sparsity pattern (pattern only, no values)."""
    indptr = cache.csc_indptr
    indices = cache.csc_indices
    if indptr is None or indices is None or indices.size == 0:
        return 0
    cols = np.repeat(np.arange(cache.n_free, dtype=np.int64), np.diff(indptr))
    return int(np.max(np.abs(indices.astype(np.int64) - cols)))


def select_regime(cache: ReorderedMeshCache, cfg: Dict[str, Any], settings: SolverSettings) -> Dict[str, Any]:
    """Algebraic regime selector (graph features + memory cap; no case IDs, no fixed DOF routing)."""
    b_rcm = rcm_bandwidth(cache)
    nnz_lu_proj = 0.45 * float(cache.n_free) * float(max(b_rcm, 1))
    mb_lu = 24.0e-6 * nnz_lu_proj
    direct_ok = (cache.n_free < DIRECT_LU_MAX_DOFS) and (mb_lu < 0.18 * float(settings.memory_cap_mb))
    multilevel_cheaper = nnz_lu_proj > float(cfg["direct_fill_factor"]) * float(cache.csc_nnz)
    regime = "direct_lbfgs" if (direct_ok and not multilevel_cheaper) else "multilevel"
    return {
        "regime": regime,
        "rcm_bandwidth": int(b_rcm),
        "projected_lu_nnz": float(nnz_lu_proj),
        "projected_lu_mb": float(mb_lu),
        "direct_memory_ok": bool(direct_ok),
        "multilevel_cheaper": bool(multilevel_cheaper),
    }


class _Ctx:
    """Shared per-solve context (cache, material, config, timers, counters)."""

    def __init__(
        self,
        cache: ReorderedMeshCache,
        problem: ExplicitMeshProblem,
        mu: float,
        lam: float,
        settings: SolverSettings,
        cfg: Dict[str, Any],
        *,
        diag_inverse: Optional[Callable[..., Any]] = None,
        spectral_radius: Optional[Callable[..., Tuple[float, Any]]] = None,
        pcg_solver: Optional[Callable[..., Any]] = None,
        fgmres_solver: Optional[Callable[..., Any]] = None,
        hierarchy_builder: Optional[Callable[..., Any]] = None,
        galerkin_refresher: Optional[Callable[..., None]] = None,
    ) -> None:
        # Optional per-solve injection points (v0.8 engineering preview / GPU backend).
        # None keeps the frozen CPU behaviour at every call site without global mutation.
        self.diag_inverse = diag_inverse
        self.spectral_radius = spectral_radius
        self.pcg_solver = pcg_solver
        self.fgmres_solver = fgmres_solver
        self.hierarchy_builder = hierarchy_builder
        self.galerkin_refresher = galerkin_refresher
        self.cache = cache
        self.mu = mu
        self.lam = lam
        self.settings = settings
        self.cfg = cfg
        self.adj = compute_node_graph_csr(cache.n_nodes, cache.cells, cache.free_nodes)
        self.coords_ref = np.asarray(problem.coordinates_m[cache.free_nodes], dtype=np.float64)
        self.asm_ms = 0.0
        self.timers: Dict[str, float] = {
            "setup_graph_ms": 0.0,
            "setup_hierarchy_ms": 0.0,
            "prolongator_ms": 0.0,
            "galerkin_ms": 0.0,
            "coarse_factor_ms": 0.0,
            "coarse_solve_ms": 0.0,
            "smoother_setup_ms": 0.0,
            "smoother_apply_ms": 0.0,
            "matvec_ms": 0.0,
            "krylov_ortho_ms": 0.0,
            "coarse_nl_ms": 0.0,
        }
        self.counters: Dict[str, Any] = {
            "krylov_iters_total": 0,
            "pcg_iters": 0,
            "fgmres_iters": 0,
            "indefinite_handoffs": 0,
            "coarse_reg_count": 0,
            "prolongator_refreshes": 0,
            "coarse_refreshes": 0,
            "smoother_refreshes": 0,
            "tangent_assemblies": 0,
            "mf_steps_used": 0,
            "coarse_nl_attempts": 0,
            "coarse_nl_accepts": 0,
            "fallback_direct_count": 0,
            "factorizations": 0,
            "factor_reuses": 0,
            "hierarchy_builds": 0,
        }


def _free_coords(ctx: _Ctx, u_free: np.ndarray) -> np.ndarray:
    return ctx.coords_ref + u_free.reshape(-1, 3)


class _MultilevelLinear:
    """Elasticity-aware multilevel preconditioner with adaptive hierarchy refresh."""

    def __init__(self, ctx: _Ctx) -> None:
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.hier: Optional[H.MultilevelHierarchy] = None
        self.agg: Optional[np.ndarray] = None
        self.n_agg = 0
        self.coords_at_build: Optional[np.ndarray] = None
        self.h_agg = 1.0
        self.k_ref = 0
        self.excess_iters = 0.0
        self.cost_threshold = 1.0e9
        self.kappa_prev: Optional[float] = None
        self.kappa_2: Optional[float] = None
        self.force_refresh = True
        self.force_kc = False
        self.drift_pending = False
        self.k_last = 0
        self.kappa_ref: Optional[float] = None
        self.radius_used = int(self.cfg["radius"])
        self.v_rho: Optional[np.ndarray] = None
        self.est_kit = 999
        self.n_levels = 0
        self.stats_snapshot: Dict[str, Any] = {}

    def notify_cutback(self) -> None:
        self.force_refresh = True
        self.kappa_prev = None
        self.kappa_2 = None

    def coarse_correction(self, r_f: np.ndarray) -> Optional[np.ndarray]:
        """Mechanism C: one coarse-space Galerkin correction du = P (Kc^-1 P^T r).

        Uses ONLY the cached hierarchy: no fine tangent assembly and no fine Krylov work. Returns
        None when no hierarchy exists yet, in which case the caller must fall back to fine Newton.
        The returned direction is a proposal only; the caller guards it on the exact fine energy.
        """
        h = self.hier
        if h is None or h.p0 is None:
            return None
        t0 = time.perf_counter()
        rc = h.p0.T @ r_f
        if h.p1 is None or h.lu_c2 is None:
            if h.lu_c is None:
                return None
            ec = h.lu_c.solve(rc)
        else:
            ec = h._apply_level1(rc)
        du = h.p0 @ ec
        self.ctx.timers["coarse_solve_ms"] += (time.perf_counter() - t0) * 1000.0
        return du

    def _needs_p_refresh(self, coords_now: np.ndarray) -> bool:
        """Level-1 trigger: rebuild prolongator P(X+u) (+ Galerkin + coarse LU)."""
        if self.hier is None or self.force_refresh:
            return True
        if self.cfg["refresh_policy"] == "always":
            return True
        if self.coords_at_build is not None:
            drift = float(np.max(np.linalg.norm(coords_now - self.coords_at_build, axis=1)))
            if drift > float(self.cfg["drift_threshold"]) * self.h_agg:
                self.drift_pending = True
        if self.kappa_2 is not None and self.kappa_2 > 0.72:
            return True
        if self.drift_pending and self.kappa_ref is not None and (
            self.kappa_2 is not None
            and self.kappa_2 > float(self.cfg["drift_iter_tolerance"]) * self.kappa_ref
        ):
            return True
        return False

    def _needs_kc_refresh(self) -> bool:
        """Level-2 trigger: rebuild Galerkin K_c + coarse LU only (prolongator reused)."""
        if self.force_kc:
            return True
        if self.cfg["refresh_policy"] == "always":
            return False
        return self.excess_iters > self.cost_threshold

    def _build(self, k_csc: sparse.csc_matrix, coords_now: np.ndarray, inv_blks: np.ndarray,
               rho_safe: float, spd: bool) -> None:
        ctx = self.ctx
        cache = ctx.cache
        t0 = time.perf_counter()
        if self.agg is None:
            # Adaptive aggregation radius: smallest radius whose coarse space stays within the
            # bounded coarse size (6 rigid-body DOFs per aggregate is the exact upper bound).
            n_c_max = int(self.cfg["coarse_max_dofs"])
            r_try = int(self.cfg["radius"])
            while True:
                self.agg, self.n_agg = H.aggregate_free_nodes(ctx.adj, radius=r_try)
                if 6 * self.n_agg <= n_c_max or r_try >= 5:
                    break
                r_try += 1
            self.radius_used = r_try
            ctx.timers["setup_graph_ms"] += (time.perf_counter() - t0) * 1000.0
        use_coords = coords_now if self.cfg["deformed_rbm"] else ctx.coords_ref
        omega = 4.0 / (3.0 * max(rho_safe, 1.0))

        def _factory(mat: sparse.csc_matrix, mv: Any) -> Any:
            kind = self.cfg["smoother"]
            if kind == "cheb":
                return S.BlockChebyshevSmoother(mv, inv_blks, rho_safe)
            if kind == "schwarz":
                return S.AdditiveSchwarzSmoother(
                    mat, ctx.adj, matvec=mv, node_block_size=int(self.cfg["schwarz_block_nodes"])
                )
            if kind == "light_ilu":
                return S.LightILUSmoother(
                    mat, matvec=mv, drop_tol=float(self.cfg["ilu_drop_tol"]),
                    fill_factor=float(self.cfg["ilu_fill_factor"]),
                )
            raise ValueError(f"unknown smoother {kind}")

        t1 = time.perf_counter()
        hierarchy_builder = getattr(ctx, "hierarchy_builder", None)
        if hierarchy_builder is not None:
            self.hier = hierarchy_builder(
                k_csc,
                use_coords,
                self.agg,
                self.n_agg,
                inv_blks,
                rho_safe,
                spd,
                self.cfg,
                ctx,
            )
        else:
            self.hier = H.MultilevelHierarchy.build(
                k_csc,
                use_coords,
                self.agg,
                self.n_agg,
                inv_blks,
                smoother_factory=_factory,
                omega=omega,
                allow_prolongator_smoothing=bool(self.cfg["prolongator_smoothing"]) and spd,
                n_c_max=int(self.cfg["coarse_max_dofs"]),
                radius=int(self.cfg["radius"]),
                adj_csr=ctx.adj,
                stats_sink=ctx.counters,
            )
        ctx.timers["setup_hierarchy_ms"] += (time.perf_counter() - t1) * 1000.0
        self.hier.set_fine_operator(k_csc.dot, inv_blks, rho_safe)
        self.coords_at_build = np.array(coords_now, dtype=np.float64, copy=True)
        self.h_agg = max(float(self.hier.stats.mean_aggregate_scale), 1.0e-12)
        self.force_refresh = False
        self.force_kc = False
        self.drift_pending = False
        self.k_last = 0
        self.k_ref = 0
        self.kappa_ref = None
        self.excess_iters = 0.0
        self.kappa_prev = None
        self.kappa_2 = None
        nnz_lu_c = float(self.hier.stats.coarse_lu_nnz)
        nnz_k = float(max(k_csc.nnz, 1))
        self.cost_threshold = float(self.cfg["cost_ref"]) * (
            float(self.cfg["cost_c2"]) + float(self.cfg["cost_c3"]) * nnz_lu_c / nnz_k
        )
        ctx.counters["hierarchy_builds"] += 1
        ctx.counters["prolongator_refreshes"] += 1
        ctx.counters["coarse_refreshes"] += 1
        ctx.counters["coarse_reg_count"] = int(self.hier.stats.extra.get("coarse_reg_count", 0)) + int(
            ctx.counters["coarse_reg_count"]
        )
        self.n_levels = int(self.hier.stats.n_levels)
        self.stats_snapshot = {
            "n_aggregates": int(self.hier.stats.n_aggregates),
            "coarse_dofs": int(self.hier.stats.coarse_dofs),
            "coarse_nnz": int(self.hier.stats.coarse_nnz),
            "coarse_lu_nnz": int(self.hier.stats.coarse_lu_nnz),
            "coarsest_dofs": int(self.hier.stats.coarsest_dofs),
            "operator_complexity": float(self.hier.stats.operator_complexity),
            "prolongator_nnz": int(self.hier.stats.prolongator_nnz),
        }

    def _refresh_galerkin(self, k_csc: sparse.csc_matrix) -> None:
        """Level-2 refresh: reuse the prolongator, rebuild K_c = P^T K P and the coarse LU."""
        ctx = self.ctx
        h = self.hier
        t0 = time.perf_counter()
        galerkin_refresher = getattr(ctx, "galerkin_refresher", None)
        if galerkin_refresher is not None:
            galerkin_refresher(h, k_csc, ctx)
        else:
            kc = H.galerkin_coarse(k_csc, h.p0)
            if h.p1 is not None and h.kc2 is not None:
                kc2 = H.galerkin_coarse(kc, h.p1)
                lu2, ok2, nnz2 = H.factor_coarse(kc2, ctx.counters)
                if not ok2:
                    raise RuntimeError("coarsest factorization failed on Galerkin refresh")
                h.kc2 = kc2
                h.lu_c2 = lu2
                h.stats.extra["coarsest_lu_nnz"] = int(nnz2)
                h.stats.coarse_lu_nnz = int(nnz2)
                h.stats.coarsest_dofs = int(kc2.shape[0])
            else:
                lu, ok, nnz = H.factor_coarse(kc, ctx.counters)
                if not ok:
                    raise RuntimeError("coarse factorization failed on Galerkin refresh")
                h.lu_c = lu
                h.stats.coarse_lu_nnz = int(nnz)
                h.stats.coarsest_dofs = int(kc.shape[0])
            h.kc = kc
            h.stats.coarse_dofs = int(kc.shape[0])
            h.stats.coarse_nnz = int(kc.nnz)
        ctx.timers["galerkin_ms"] += (time.perf_counter() - t0) * 1000.0
        ctx.counters["coarse_refreshes"] += 1
        self.force_kc = False
        self.excess_iters = 0.0
        self.k_ref = max(self.k_ref, 1)
        nnz_lu_c = float(h.stats.coarse_lu_nnz)
        nnz_k = float(max(k_csc.nnz, 1))
        self.cost_threshold = float(self.cfg["cost_ref"]) * (
            float(self.cfg["cost_c2"]) + float(self.cfg["cost_c3"]) * nnz_lu_c / nnz_k
        )

    def solve(self, r_f: np.ndarray, state: Any, coords_now: np.ndarray, eta: float, assemble: Any = None):
        ctx = self.ctx
        cache = ctx.cache
        cfg = self.cfg
        rhs = -r_f
        bnorm = float(np.linalg.norm(rhs))
        if bnorm <= 0.0:
            return np.zeros_like(rhs), True, {"iters": 0}

        need_p = self._needs_p_refresh(coords_now)
        need_kc = (not need_p) and self._needs_kc_refresh()
        need_any = need_p or need_kc
        # Exact matrix-free vs assembled-CSC break-even (algebraic cost model, deterministic):
        # counts EVERY matvec the solve would need, including smoother sweeps and the
        # spectral-radius estimate, not just the Krylov matvecs.
        nnz_k = float(cache.csc_nnz)
        n_tets = float(cache.n_tets)
        t_spmv = float(cfg["cost_spmv_ns_per_nnz"]) * 1.0e-6 * nnz_k
        t_mf = float(cfg["cost_mf_us_per_tet"]) * 1.0e-3 * n_tets
        t_asm = float(cfg["cost_asm_us_per_tet"]) * 1.0e-3 * n_tets
        n_mv = float(self.est_kit) * (1.0 + float(cfg["mf_mv_per_cycle"])) + float(cfg["rho_iters_warm"])
        use_mf = (
            bool(cfg["mf_selector"])
            and (not need_any)
            and self.hier is not None
            and self.est_kit <= 6
            and (n_mv * t_mf < 0.85 * (t_asm + n_mv * t_spmv))
        )
        t0 = time.perf_counter()
        if use_mf:
            matvec = cache.make_matrix_free_matvec(state, ctx.mu, ctx.lam)
            k_csc = None
            ctx.counters["mf_steps_used"] += 1
        else:
            k_csc, ok_a = assemble() if assemble is not None else cache.assemble_tangent_from_state(state, ctx.mu, ctx.lam)
            if not ok_a:
                return None, False, {"reason": "tangent_failed"}
            matvec = k_csc.dot

        diag_inverse = getattr(ctx, "diag_inverse", None)
        inv_blks = (
            S.fast_block_jacobi_inv if diag_inverse is None else diag_inverse
        )(cache, state, ctx.mu, ctx.lam)
        if getattr(inv_blks, "blocks_spd_checked", False):
            spd = bool(inv_blks.all_spd)
        else:
            spd = S.blocks_spd_ok(inv_blks)
            if not spd:
                try:
                    inv_blks = S.repair_blocks_spd(inv_blks)
                except Exception:
                    pass
        n_it = int(cfg["rho_iters_cold"]) if (need_p or self.v_rho is None) else int(cfg["rho_iters_warm"])
        spectral_fn = getattr(ctx, "spectral_radius", None)
        rho, v = (
            S.estimate_spectral_radius if spectral_fn is None else spectral_fn
        )(matvec, inv_blks, n_iters=n_it, v0=self.v_rho)
        self.v_rho = v
        rho_safe = float(cfg["rho_safety"]) * max(rho, 1.0e-12)
        ctx.timers["matvec_ms"] += (time.perf_counter() - t0) * 1000.0

        if need_p:
            if k_csc is None:
                k_csc, ok_a = assemble() if assemble is not None else cache.assemble_tangent_from_state(state, ctx.mu, ctx.lam)
                if not ok_a:
                    return None, False, {"reason": "tangent_failed"}
                matvec = k_csc.dot
            try:
                self._build(k_csc, coords_now, inv_blks, rho_safe, spd)
            except Exception as exc:
                return None, False, {"reason": f"hierarchy_failed:{type(exc).__name__}:{exc}"}
        elif need_kc:
            if k_csc is None:
                k_csc, ok_a = assemble() if assemble is not None else cache.assemble_tangent_from_state(state, ctx.mu, ctx.lam)
                if not ok_a:
                    return None, False, {"reason": "tangent_failed"}
                matvec = k_csc.dot
            try:
                self._refresh_galerkin(k_csc)
            except Exception as exc:
                return None, False, {"reason": f"galerkin_refresh_failed:{type(exc).__name__}:{exc}"}
            self.hier.set_fine_operator(matvec, inv_blks, rho_safe)
            ctx.counters["smoother_refreshes"] += 1
        else:
            self.hier.set_fine_operator(matvec, inv_blks, rho_safe)
            ctx.counters["smoother_refreshes"] += 1

        precond = self.hier.apply
        is_spd_candidate = bool(spd) and bool(getattr(self.hier.smoother, "symmetric", False))
        if cfg["krylov"] == "fgmres":
            is_spd_candidate = False

        pcg_fn = getattr(ctx, "pcg_solver", None)
        if pcg_fn is None:
            pcg_fn = safeguarded_pcg
        fgmres_fn = getattr(ctx, "fgmres_solver", None)
        if fgmres_fn is None:
            fgmres_fn = right_fgmres

        def _run() -> Any:
            if is_spd_candidate:
                res = pcg_fn(
                    matvec, precond, rhs, rtol=eta, atol=1.0e-12 * bnorm, maxiter=int(cfg["max_krylov"])
                )
                ctx.counters["pcg_iters"] += int(res.iters)
                if res.converged and not res.non_spd:
                    return res
                if res.non_spd:
                    ctx.counters["indefinite_handoffs"] += 1
                x0 = res.x if np.all(np.isfinite(res.x)) else None
            else:
                x0 = None
            res2 = fgmres_fn(
                matvec, precond, rhs, rtol=eta, atol=1.0e-12 * bnorm,
                restart=50, maxiter=8, x0=x0,
            )
            ctx.counters["fgmres_iters"] += int(res2.iters)
            if res2.converged:
                return res2
            big = min(int(rhs.shape[0]), 250)
            if big > 50:
                x0b = res2.x if np.all(np.isfinite(res2.x)) else None
                res3 = fgmres_fn(
                    matvec, precond, rhs, rtol=eta, atol=1.0e-12 * bnorm,
                    restart=big, maxiter=4, x0=x0b,
                )
                ctx.counters["fgmres_iters"] += int(res3.iters)
                if res3.converged or res3.residual_norm < res2.residual_norm:
                    return res3
            return res2

        t_k = time.perf_counter()
        res = _run()
        ctx.timers["matvec_ms"] += 0.0
        self._krylov_ms = (time.perf_counter() - t_k) * 1000.0

        if not res.converged and not need_p:
            # Stale hierarchy: force one full refresh and retry before declaring failure.
            self.force_refresh = True
            return self.solve(r_f, state, coords_now, eta, assemble)

        ctx.counters["krylov_iters_total"] += int(res.iters)
        k_it = int(res.iters)
        self.k_last = k_it
        kappa = (float(res.residual_norm) / max(bnorm, 1.0e-300)) ** (1.0 / max(k_it, 1))
        self.kappa_2 = math.sqrt(max(kappa * self.kappa_prev, 1.0e-30)) if self.kappa_prev is not None else kappa
        self.kappa_prev = kappa
        if self.kappa_ref is None:
            self.kappa_ref = kappa
            self.k_ref = k_it
        else:
            k_exp = math.log(max(eta, 1.0e-16)) / math.log(max(self.kappa_ref, 1.0e-12))
            self.excess_iters += max(0.0, float(k_it) - max(k_exp, 1.0))
        if kappa < 1.0:
            self.est_kit = int(max(1.0, math.ceil(math.log(max(eta, 1.0e-16)) / math.log(max(kappa, 1.0e-12)))))
        else:
            self.est_kit = 999
        if not res.converged:
            return None, False, {"reason": "krylov_not_converged", "iters": k_it}
        if not np.all(np.isfinite(res.x)):
            return None, False, {"reason": "krylov_nonfinite"}
        return res.x, True, {"iters": k_it, "kappa": kappa}


class _DirectLULinear:
    """Direct COLAMD LU + cross-step L-BFGS carryover (small-regime algebraic branch)."""

    def __init__(self, ctx: _Ctx) -> None:
        self.ctx = ctx
        self.lu: Optional[Any] = None
        self.uses = 0
        self.work_ratio = 15.0
        self.lu_nnz = 0
        self.hist_s: List[np.ndarray] = []
        self.hist_y: List[np.ndarray] = []
        self.hist_rho: List[float] = []
        self.u_last_conv: Optional[np.ndarray] = None
        self.f_int_last_conv: Optional[np.ndarray] = None
        self.reuse_in_step = 0
        self.prev_contr: Optional[float] = None
        self.diag_pivot_thresh = 0.01

    def notify_cutback(self) -> None:
        self.lu = None
        self.uses = 0
        self.hist_s.clear()
        self.hist_y.clear()
        self.hist_rho.clear()

    def _factor(self, k_csc: sparse.csc_matrix) -> bool:
        ctx = self.ctx
        t0 = time.perf_counter()
        lu = None
        for thresh in (self.diag_pivot_thresh, 1.0):
            try:
                lu = splu(k_csc, permc_spec="COLAMD", diag_pivot_thresh=thresh)
                break
            except Exception:
                lu = None
        if lu is None:
            return False
        ctx.counters["factorizations"] += 1
        self.lu = lu
        self.lu_nnz = int(lu.nnz)
        self.uses = 0
        self.reuse_in_step = 0
        self.prev_contr = None
        self.hist_s.clear()
        self.hist_y.clear()
        self.hist_rho.clear()
        n_free = float(max(ctx.cache.n_free, 1))
        front_w = float(self.lu_nnz) / n_free
        alg_ratio = (0.30 * float(self.lu_nnz) * front_w + 1200.0 * float(ctx.cache.n_tets)) / max(
            2.0 * float(self.lu_nnz) + 300.0 * float(ctx.cache.n_tets), 1.0
        )
        self.work_ratio = max(alg_ratio, 4.0)
        ctx.timers["coarse_factor_ms"] += (time.perf_counter() - t0) * 1000.0
        return True

    def solve(self, r_f: np.ndarray, state: Any, coords_now: np.ndarray, eta: float, assemble: Any = None):
        ctx = self.ctx
        rhs = -r_f
        used_reused = False
        need_factor = self.lu is None
        du = None
        if not need_factor and len(self.hist_s) > 0:
            du = _lbfgs_two_loop(r_f, self.hist_s, self.hist_y, self.hist_rho, self.lu.solve)
            if (not np.all(np.isfinite(du))) or float(np.dot(r_f, du)) >= 0.0:
                need_factor = True
                du = None
            else:
                ctx.counters["factor_reuses"] += 1
                self.uses += 1
                used_reused = True
        elif not need_factor:
            du = self.lu.solve(rhs)
            ctx.counters["factor_reuses"] += 1
            self.uses += 1
            used_reused = True
        if need_factor:
            k_csc, ok_a = assemble() if assemble is not None else (None, False)
            if not ok_a:
                return None, False, {"reason": "tangent_failed"}
            if not self._factor(k_csc):
                return None, False, {"reason": "factor_failed"}
            try:
                du = self.lu.solve(rhs)
            except Exception:
                return None, False, {"reason": "solve_failed"}
            used_reused = False
        if not np.all(np.isfinite(du)):
            return None, False, {"reason": "solve_nonfinite"}
        return du, True, {"iters": 0, "used_reused": used_reused}

    def record_step(self, s_vec: np.ndarray, y_vec: np.ndarray, contr: float, alpha: float,
                    min_j: float, converged: bool, r_abs: float, target_tol: float) -> None:
        sy = float(np.dot(s_vec, y_vec))
        ss = float(np.dot(s_vec, s_vec))
        curv_ok = sy > 1.0e-16 * max(ss, 1.0e-30)
        if curv_ok:
            self.hist_s.append(s_vec)
            self.hist_y.append(y_vec)
            self.hist_rho.append(1.0 / sy)
            while len(self.hist_s) > 16:
                self.hist_s.pop(0)
                self.hist_y.pop(0)
                self.hist_rho.pop(0)
        if converged:
            return
        need_refactor = False
        if min_j <= 0.05 or alpha < 0.5 or (not curv_ok):
            need_refactor = True
        elif self.prev_contr is not None:
            g_contr = math.sqrt(max(contr * self.prev_contr, 1.0e-30))
            if g_contr >= 0.88:
                need_refactor = True
            elif g_contr > 0.30:
                k_rem = math.log(max(r_abs / max(target_tol, 1.0e-30), 1.0)) / max(-math.log(g_contr), 1.0e-6)
                if (k_rem > self.work_ratio) and (k_rem > 4.0):
                    need_refactor = True
        self.prev_contr = contr
        if need_refactor:
            self.lu = None
            self.uses = 0
            self.prev_contr = None
            self.reuse_in_step = 0
            self.hist_s.clear()
            self.hist_y.clear()
            self.hist_rho.clear()

    def note_converged(self, u: np.ndarray, f_int: np.ndarray) -> None:
        self.u_last_conv = u.copy()
        self.f_int_last_conv = f_int.copy()


def _solve_v06_impl(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method_name: str,
    config: Optional[Dict[str, Any]] = None,
    cache_factory: Optional[Callable[[ExplicitMeshProblem], Any]] = None,
    diag_inverse: Optional[Callable[..., Any]] = None,
    spectral_radius: Optional[Callable[..., Tuple[float, Any]]] = None,
    pcg_solver: Optional[Callable[..., Any]] = None,
    fgmres_solver: Optional[Callable[..., Any]] = None,
    hierarchy_builder: Optional[Callable[..., Any]] = None,
    galerkin_refresher: Optional[Callable[..., None]] = None,
) -> SolverOutput:
    t_total = time.perf_counter()
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    # Optional per-solve injection points (v0.8 engineering preview). Both default to None,
    # which reproduces the frozen v0.6 construction and smoother call exactly.
    cache = (
        cache_factory(problem)
        if cache_factory is not None
        else ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=True)
    )
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_free = cache.n_free
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)

    ctx = _Ctx(
        cache,
        problem,
        mu,
        lam,
        settings,
        cfg,
        diag_inverse=diag_inverse,
        spectral_radius=spectral_radius,
        pcg_solver=pcg_solver,
        fgmres_solver=fgmres_solver,
        hierarchy_builder=hierarchy_builder,
        galerkin_refresher=galerkin_refresher,
    )
    sel = select_regime(cache, cfg, settings)
    if not cfg["regime_selector"]:
        sel["regime"] = "multilevel"
        sel["regime_selector_disabled"] = True
    active_regime = sel["regime"]
    lin: Any = _DirectLULinear(ctx) if active_regime == "direct_lbfgs" else _MultilevelLinear(ctx)

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    def _assemble(st: Any):
        t_a = time.perf_counter()
        k_csc, ok_a = cache.assemble_tangent_from_state(st, mu, lam)
        ctx.asm_ms += (time.perf_counter() - t_a) * 1000.0
        if ok_a:
            ctx.counters["tangent_assemblies"] += 1
        return k_csc, ok_a

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, solve_ms
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)
        target_tol = max(float(settings.abs_tol_n), float(settings.rel_tol) * f_scale)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        if u_ok:
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((cache.n_nodes, 3)), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0
        r_prev_abs: Optional[float] = None

        if active_regime == "direct_lbfgs" and getattr(lin, "u_last_conv", None) is not None:
            sp = u[free] - lin.u_last_conv[free]
            yp = f_int[free] - lin.f_int_last_conv[free]
            sy = float(np.dot(sp, yp))
            ss = float(np.dot(sp, sp))
            if sy > 1.0e-16 * max(ss, 1.0e-30):
                lin.hist_s.append(sp)
                lin.hist_y.append(yp)
                lin.hist_rho.append(1.0 / sy)
                while len(lin.hist_s) > 16:
                    lin.hist_s.pop(0)
                    lin.hist_y.pop(0)
                    lin.hist_rho.pop(0)

        if bool(cfg.get("coarse_nl", False)) and active_regime == "multilevel":
            n_cnl = 0
            while n_cnl < int(cfg.get("coarse_nl_max_steps", 2)):
                if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                    break
                t_c = time.perf_counter()
                du_c = lin.coarse_correction(r_f)
                if du_c is None or not np.all(np.isfinite(du_c)):
                    break
                ctx.counters["coarse_nl_attempts"] += 1
                n_cnl += 1
                alpha_c = 1.0
                ok_cnl = False
                for _ in range(int(cfg.get("coarse_nl_max_backtrack", 4))):
                    u_try = u.copy()
                    u_try[free] = u[free] + alpha_c * du_c
                    e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                    if ok_l and j_t > settings.min_j_accept and st_t is not None:
                        pi_t = e_t - float(np.dot(f_f, u_try[free]))
                        r_t = float(np.linalg.norm(f_t[free] - f_f))
                        if pi_t < pi_val and r_t <= (
                            1.0 - float(cfg.get("coarse_nl_min_reduction", 0.15))
                        ) * r_abs:
                            u, pi_val, f_int, min_j, st = u_try, pi_t, f_t, j_t, st_t
                            r_f = f_t[free] - f_f
                            r_abs = r_t
                            r_rel = r_t / f_scale
                            ok_cnl = True
                            ctx.counters["coarse_nl_accepts"] += 1
                            break
                    alpha_c *= 0.5
                ctx.timers["coarse_nl_ms"] += (time.perf_counter() - t_c) * 1000.0
                if not ok_cnl:
                    break

        def _asm_now():
            return _assemble(st)

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break

            t_s = time.perf_counter()
            coords_now = _free_coords(ctx, u[free])
            eta = _ew_forcing(r_abs, r_prev_abs, f_scale, settings)
            du_f, ok_s, info = lin.solve(r_f, st, coords_now, eta, _asm_now)
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            if not ok_s or du_f is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, (
                    f"linear_solve_failed:{info.get('reason', 'unknown')}"
                )

            slope = float(np.dot(r_f, du_f))
            used_reused = bool(info.get("used_reused", False))
            if used_reused and slope >= 0.0:
                lin.notify_cutback()
                t_s = time.perf_counter()
                du_f, ok_s, info = lin.solve(r_f, st, coords_now, eta, _asm_now)
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                if not ok_s or du_f is None:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                used_reused = False

            def _line_search(direction: np.ndarray, dir_slope: float):
                nonlocal total_ls
                alpha_l = 1.0
                for _ in range(settings.max_line_search):
                    total_ls += 1
                    u_try = u.copy()
                    u_try[free] = u[free] + alpha_l * direction
                    e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                    if ok_l and j_t > settings.min_j_accept and st_t is not None:
                        pi_t = e_t - float(np.dot(f_f, u_try[free]))
                        r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                        if (
                            ((dir_slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha_l * dir_slope))
                            or (r_t_abs < (1.0 - 1.0e-4 * alpha_l) * r_abs)
                            or (r_t_abs <= settings.abs_tol_n)
                            or (r_t_abs / f_scale <= settings.rel_tol)
                        ):
                            return True, u_try, pi_t, f_t, j_t, st_t, alpha_l
                    alpha_l *= 0.5
                return False, None, 0.0, None, 0.0, None, 0.0

            accepted, u_best, pi_best, f_best, j_best, st_best, alpha = _line_search(du_f, slope)
            if not accepted and used_reused:
                lin.notify_cutback()
                t_s = time.perf_counter()
                du_f, ok_s, info = lin.solve(r_f, st, coords_now, eta, _asm_now)
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                if not ok_s or du_f is None:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                accepted, u_best, pi_best, f_best, j_best, st_best, alpha = _line_search(du_f, slope)
                used_reused = False

            if not accepted or u_best is None or f_best is None or st_best is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            s_vec = u_best[free] - u[free]
            r_prev_f = r_f
            r_prev_abs = r_abs
            u, pi_val, f_int, min_j, st = u_best, pi_best, f_best, j_best, st_best
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale

            conv_now = _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            if active_regime == "direct_lbfgs":
                y_vec = r_f - r_prev_f
                contr = r_abs / max(r_prev_abs, 1.0e-30)
                lin.record_step(s_vec, y_vec, contr, alpha, min_j, conv_now, r_abs, target_tol)
                if conv_now:
                    lin.note_converged(u, f_int)
            if conv_now:
                break

        conv = bool(
            _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, (
            None if conv else "max_iter_exhausted"
        )

    def _advance(g_lo, g_hi, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_quadratic(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        lin.notify_cutback()
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_p1: Optional[np.ndarray] = None
    u_p2: Optional[np.ndarray] = None
    g_p = float(gammas[0])
    g_p1 = g_p
    g_p2 = g_p
    for k in range(1, n_states):
        gk = float(gammas[k])
        conv, uk, rk, itk, err = _advance(g_p, gk, u_p, u_p1, g_p1, u_p2, g_p2, 0)
        u_out[k] = uk
        react_out[k] = rk
        total_iters += itk
        step_iters.append(itk)
        if not conv:
            all_conv = False
            fail_reason = f"inc_{k}:{err}"
            break
        u_p2, g_p2 = u_p1, g_p1
        u_p1, g_p1 = u_p, g_p
        u_p, g_p = uk, gk

    total_ms = (time.perf_counter() - t_total) * 1000.0
    snap = getattr(lin, "stats_snapshot", {}) if isinstance(lin, _MultilevelLinear) else {}
    extra: Dict[str, Any] = {
        "v06_version": V06_VERSION,
        "mechanism": method_name,
        "active_regime": (
            "multilevel_pcg" if active_regime == "multilevel" else "direct_lbfgs"
        ),
        "regime_selection": sel,
        "config": {k: v for k, v in cfg.items()},
        "n_free_dofs": int(n_free),
        "csc_nnz": int(cache.csc_nnz),
        "rcm_bandwidth": int(sel["rcm_bandwidth"]),
        "n_levels": int(getattr(lin, "n_levels", 0)),
        "aggregation_radius": int(getattr(lin, "radius_used", 0)),
        "grid_complexity": 1.0,
    }
    extra.update(snap)
    extra.update(ctx.counters)
    if hasattr(cache, "_injected_counts"):
        extra["p1_kernel_calls"] = dict(cache._injected_counts)
    extra.update({k: float(v) for k, v in ctx.timers.items()})
    if isinstance(lin, _MultilevelLinear) and lin.hier is not None:
        extra["grid_complexity"] = float(1 + lin.hier.stats.coarse_dofs / max(float(n_free), 1.0))
    return SolverOutput(
        method=method_name,
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=total_cutbacks,
        total_substeps=total_substeps,
        total_ls_evals=total_ls,
        rejected_initial_guesses=rejected_inits,
        setup_ms=float(setup_ms),
        assembly_ms=float(ctx.asm_ms),
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float(total_ms),
        failure_reason=fail_reason,
        step_iters=step_iters,
        extra_meta=extra,
    )


def _cfg(**over: Any) -> Dict[str, Any]:
    c = dict(DEFAULT_CONFIG)
    c.update(over)
    return c


def solve_v06_mech_a1_cheb(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism A1: SA multilevel + block-Chebyshev, hierarchy rebuilt every Newton step."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_mech_a1_sa_cheb",
        config=_cfg(refresh_policy="always", regime_selector=False, mf_selector=False),
    )


def solve_v06_mech_a2_schwarz(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism A2: SA multilevel + overlapping additive Schwarz smoother."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_mech_a2_sa_schwarz",
        config=_cfg(smoother="schwarz", refresh_policy="always", regime_selector=False, mf_selector=False),
    )


def solve_v06_mech_a3_light_ilu(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism A3: SA multilevel + lightweight RCM-spilu smoother (FGMRES)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_mech_a3_sa_light_ilu",
        config=_cfg(smoother="light_ilu", krylov="fgmres", refresh_policy="always",
                    regime_selector=False, mf_selector=False),
    )


def solve_v06_mech_b_adaptive(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism B: adaptive hierarchy refresh + algebraic regime selector + MF/SpMV selector."""
    return _solve_v06_impl(problem, settings, method_name="v06_mech_b_adaptive_ml", config=_cfg())


def solve_v06_mech_c_guarded_ml_nl(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism C: the frozen candidate configuration plus guarded coarse-space nonlinear
    correction (prolongator_smoothing matches the frozen candidate so the comparison is
    single-factor)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_mech_c_guarded_ml_nl",
        config=_cfg(coarse_nl=True, prolongator_smoothing=False)
    )


def solve_v06_abl_no_deformed_rbm(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation: prolongator built from STATIC reference coordinates (no deformed RBM update)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_abl_no_deformed_rbm", config=_cfg(deformed_rbm=False)
    )


def solve_v06_abl_unsmoothed_p(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation: unsmoothed tentative prolongator P0 (pure aggregation)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_abl_unsmoothed_p", config=_cfg(prolongator_smoothing=False)
    )


def solve_v06_abl_no_regime_selector(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation: multilevel at every size (regime selector disabled)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_abl_no_regime_selector", config=_cfg(regime_selector=False)
    )


def solve_v06_abl_no_mf_selector(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation: always assemble CSC (matrix-free break-even selector disabled)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_abl_no_mf_selector", config=_cfg(mf_selector=False)
    )


def solve_v06_abl_fixed_refresh(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation: naive fixed refresh (rebuild P + Galerkin + coarse LU every Newton step)."""
    return _solve_v06_impl(
        problem, settings, method_name="v06_abl_fixed_refresh", config=_cfg(refresh_policy="always")
    )


V06_CUSTOM_SOLVER_SPECS: Dict[str, str] = {
    "v06_mech_a1_sa_cheb": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a1_cheb",
    "v06_mech_a2_sa_schwarz": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a2_schwarz",
    "v06_mech_a3_sa_light_ilu": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a3_light_ilu",
    "v06_mech_b_adaptive_ml": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_b_adaptive",
    "v06_mech_c_guarded_ml_nl": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_c_guarded_ml_nl",
    "v06_abl_no_deformed_rbm": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_deformed_rbm",
    "v06_abl_unsmoothed_p": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_unsmoothed_p",
    "v06_abl_no_regime_selector": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_regime_selector",
    "v06_abl_no_mf_selector": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_mf_selector",
    "v06_abl_fixed_refresh": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_fixed_refresh",
}
