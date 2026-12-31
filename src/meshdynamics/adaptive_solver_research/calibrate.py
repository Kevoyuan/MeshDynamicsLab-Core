"""Offline H1-dev calibration of the v0.7 P0 cost model (development only, never H2).

Targets:
  * direct path  -> frozen v0.5 (g1_frozen_candidate) timings, only below 24k free DOFs
                    (at/above 24k v0.5 itself switches to ILU+GMRES and is NOT a direct LU).
  * multilevel   -> ONLY v0.6 trials whose recorded active_regime is a real multilevel regime.
                    v0.6 trials that internally ran its re-implemented direct clone are
                    explicitly EXCLUDED and never labelled multilevel.

Fitting is deliberately small (2 direct constants, 1 multilevel constant) with a
leave-one-case-out check; no overparameterised NNLS on a 15-case dev set.

Usage:
  python -m meshdynamics.adaptive_solver_research.calibrate --out artifacts/adaptive_solver_v07/p0_cost_calibration.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares, nnls

from ..general_mesh_research.contract import ExplicitMeshProblem
from .cost_model import (
    DEFAULT_CALIBRATION,
    CostCalibration,
    phi_poisson,
    predicted_ratio,
    predict_v05_ms,
    predict_v06_ms,
)
from .features import HARD_NO_FINE_DIRECT_DOFS, extract_problem_features

V05_DEV_DIR = Path("artifacts/general_mesh_v05/dev")
V06_DEV_DIR = Path("artifacts/multilevel_solver_v06/dev_suite")
H1_TRIALS = (
    Path("artifacts/multilevel_solver_v06/h1_final_v05dev.json"),
    Path("artifacts/multilevel_solver_v06/h1_final_v06suite.json"),
)
FORBIDDEN_H2_TOKENS = ("multilevel_solver_v06/final", "v06_multilevel_final")
MULTILEVEL_REGIME_PREFIX = "multilevel"


def _assert_not_h2(path: Path) -> None:
    s = str(path).replace("\\", "/")
    for tok in FORBIDDEN_H2_TOKENS:
        if tok in s:
            raise RuntimeError(f"H2 hygiene violation: refusing to read {s}")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_cases(manifest_dir: Path) -> List[Dict[str, Any]]:
    _assert_not_h2(manifest_dir)
    manifest = json.loads((manifest_dir / "dev_manifest.json").read_text())
    out = []
    for e in manifest["cases"]:
        out.append(
            {
                "case_id": e["case_id"],
                "tier": e["tier"],
                "input_npz": manifest_dir / e["input_npz_relpath"],
                "input_sha256": e["input_npz_sha256"],
                "n_free_dofs": int(e["quality_report"]["n_free_dofs"]),
                "n_tets": int(e["quality_report"]["n_tets"]),
            }
        )
    return out


def _median_method_ms(trials: List[Dict[str, Any]], method: str, case_id: str) -> Optional[float]:
    vals = [
        float(t["solver_wall_ms"])
        for t in trials
        if t.get("method") == method and t.get("case_id") == case_id and t.get("passed_checker")
    ]
    if not vals:
        return None
    return float(np.median(vals))


def _multilevel_ms(trials: List[Dict[str, Any]], case_id: str) -> Optional[float]:
    """Median v0.6 wall time ONLY over trials that really ran a multilevel regime."""
    vals = []
    for t in trials:
        if t.get("method") != "v06_frozen_candidate" or t.get("case_id") != case_id:
            continue
        if not t.get("passed_checker"):
            continue
        em = t.get("extra_meta") or {}
        regime = str(em.get("active_regime") or "")
        if not regime.startswith(MULTILEVEL_REGIME_PREFIX):
            continue
        vals.append(float(t["solver_wall_ms"]))
    if not vals:
        return None
    return float(np.median(vals))


def _fit_direct(rows: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Deterministic bounded log-space fit (relative error) of the two direct-path constants.

    Log space keeps the fit scale-fair across 1k-20k cases; linear NNLS was dominated by the
    largest cases and gave a much worse leave-one-case-out error on the same data.
    """
    a = np.array(
        [[r["S"] * r["n"] * r["B_rms"] ** 2, r["S"] * r["E"]] for r in rows], dtype=np.float64
    )
    b = np.array([r["ms"] for r in rows], dtype=np.float64)

    def _res(p: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(a @ p, 1.0e-30)) - np.log(b)

    p0 = np.array([1.0e-7, 1.0e-2], dtype=np.float64)
    sol = least_squares(_res, p0, bounds=(0.0, np.inf), x_scale=np.array([1.0e-7, 1.0e-2]))
    return float(sol.x[0]), float(sol.x[1])


def _fit_multilevel(rows: List[Dict[str, Any]], c_nu: float) -> float:
    a = np.array(
        [[r["S"] * r["E"] * phi_poisson(r["gamma_nu"], c_nu)] for r in rows], dtype=np.float64
    )
    b = np.array([r["ms"] for r in rows], dtype=np.float64)
    sol, _ = nnls(a, b)
    return float(sol[0])


def _loo_direct(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        train = [x for j, x in enumerate(rows) if j != i]
        kd, ke = _fit_direct(train)
        pred = r["S"] * (kd * r["n"] * r["B_rms"] ** 2 + ke * r["E"])
        out.append({"case": r["case"], "measured_ms": r["ms"], "loo_pred_ms": pred, "ratio": pred / r["ms"]})
    return out


def _loo_multilevel(rows: List[Dict[str, Any]], c_nu: float) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        train = [x for j, x in enumerate(rows) if j != i]
        km = _fit_multilevel(train, c_nu)
        pred = km * r["S"] * r["E"] * phi_poisson(r["gamma_nu"], c_nu)
        out.append({"case": r["case"], "measured_ms": r["ms"], "loo_pred_ms": pred, "ratio": pred / r["ms"]})
    return out


def build_calibration(repo_root: Path = Path(".")) -> Dict[str, Any]:
    trials: List[Dict[str, Any]] = []
    trial_sources: Dict[str, str] = {}
    for p in H1_TRIALS:
        _assert_not_h2(p)
        fp = repo_root / p
        d = json.loads(fp.read_text())
        trials.extend(d.get("raw_trials") or [])
        trial_sources[str(p)] = _sha256_file(fp)

    cases: Dict[str, Dict[str, Any]] = {}
    for mdir in (V05_DEV_DIR, V06_DEV_DIR):
        for c in _load_manifest_cases(repo_root / mdir):
            cases[c["case_id"]] = c

    direct_rows: List[Dict[str, Any]] = []
    ml_rows: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    feature_rows: Dict[str, Any] = {}

    for cid, c in sorted(cases.items()):
        prob = ExplicitMeshProblem.load_npz(c["input_npz"])
        feats = extract_problem_features(prob, force_graph=True)
        feature_rows[cid] = feats.to_dict()
        base = {
            "case": cid,
            "S": float(feats.n_load_steps),
            "n": float(feats.n_free_dofs),
            "E": float(feats.n_tets),
            "B_rms": float(feats.b_rms_dofs),
            "B_max": float(feats.b_max_dofs),
            "gamma_nu": float(feats.gamma_nu),
            "alpha_geom": float(feats.alpha_geom),
            "eta_load": float(feats.eta_load),
        }
        v05_ms = _median_method_ms(trials, "g1_frozen_candidate", cid)
        ml_ms = _multilevel_ms(trials, cid)
        if v05_ms is not None and feats.n_free_dofs < HARD_NO_FINE_DIRECT_DOFS:
            direct_rows.append({**base, "ms": v05_ms, "source": "v05_g1_frozen_candidate"})
        elif v05_ms is not None:
            excluded.append({"case": cid, "reason": "v05_at_or_above_24k_is_ilu_gmres_not_direct_lu"})
        if ml_ms is not None:
            ml_rows.append({**base, "ms": ml_ms, "source": "v06_frozen_candidate_active_regime_multilevel"})
        else:
            excluded.append({"case": cid, "reason": "no_true_multilevel_trial_v06_ran_direct_clone"})

    c_nu = float(DEFAULT_CALIBRATION.c_nu)
    k_d, k_e = _fit_direct(direct_rows)
    k_m = _fit_multilevel(ml_rows, c_nu)

    cal = CostCalibration(
        k_direct_band=k_d,
        k_direct_elem=k_e,
        k_multilevel_elem=k_m,
        c_nu=c_nu,
        tau_margin=DEFAULT_CALIBRATION.tau_margin,
        t_selector_prior_ms=DEFAULT_CALIBRATION.t_selector_prior_ms,
        rule_theta=DEFAULT_CALIBRATION.rule_theta,
        probe_band_lo=DEFAULT_CALIBRATION.probe_band_lo,
        probe_band_hi=DEFAULT_CALIBRATION.probe_band_hi,
        probe_dof_lo=DEFAULT_CALIBRATION.probe_dof_lo,
        probe_work_cap=DEFAULT_CALIBRATION.probe_work_cap,
    )

    loo_d = _loo_direct(direct_rows)
    loo_m = _loo_multilevel(ml_rows, c_nu)

    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = np.array([x["ratio"] for x in rows], dtype=np.float64)
        return {
            "n": int(r.size),
            "median_ratio": float(np.median(r)),
            "min_ratio": float(np.min(r)),
            "max_ratio": float(np.max(r)),
            "max_abs_rel_err": float(np.max(np.abs(r - 1.0))),
        }

    # Sensitivity of dev route decisions to the weakly supported Poisson prior.
    sens = {}
    for c_nu_alt in (0.0, c_nu, 0.20):
        cal_alt = CostCalibration(**{**cal.to_dict(), "c_nu": float(c_nu_alt)})
        routes = {}
        for cid, fr in feature_rows.items():
            class _F:  # lightweight shim for offline ratio evaluation
                n_load_steps = fr["n_load_steps"]
                n_free_dofs = fr["n_free_dofs"]
                n_tets = fr["n_tets"]
                b_rms_dofs = fr["b_rms_dofs"]
                gamma_nu = fr["gamma_nu"]
            r = predicted_ratio(_F(), cal_alt)
            routes[cid] = "v06_multilevel" if r < cal_alt.tau_margin else "v05_direct_lbfgs"
        sens[f"c_nu={c_nu_alt}"] = routes

    payload = {
        "schema_version": "adaptive_solver_v07_p0_calibration_1.0.0",
        "scope": "H1 development only; no H2 holdout access; not a performance claim",
        "parameters": cal.to_dict(),
        "calibration_id": cal.calibration_id,
        "embedded_default_matches": bool(cal.to_dict() == DEFAULT_CALIBRATION.to_dict()),
        "fit_support": {
            "direct_cases": len(direct_rows),
            "multilevel_cases": len(ml_rows),
            "direct_case_ids": [r["case"] for r in direct_rows],
            "multilevel_case_ids": [r["case"] for r in ml_rows],
            "multilevel_source_rule": "v06 trials with extra_meta.active_regime starting with 'multilevel'",
            "excluded": excluded,
            "direct_n_range": [min(r["n"] for r in direct_rows), max(r["n"] for r in direct_rows)],
            "multilevel_n_range": [min(r["n"] for r in ml_rows), max(r["n"] for r in ml_rows)],
            "multilevel_gamma_nu_values": sorted({round(r["gamma_nu"], 6) for r in ml_rows}),
            "c_nu_support": "single nu=0.42 dev case pair; weak prior, sensitivity logged below",
            "eta_load_used_in_model": False,
            "eta_load_note": "computed and logged but coefficient fixed at 0 (no dev support to fit it)",
        },
        "leave_one_case_out": {"direct": loo_d, "multilevel": loo_m},
        "loo_summary": {"direct": _stats(loo_d), "multilevel": _stats(loo_m)},
        "c_nu_sensitivity_routes": sens,
        "dev_features": feature_rows,
        "source_artifact_sha256": trial_sources,
    }
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline H1-dev calibration for v0.7 P0 cost model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args(argv)
    payload = build_calibration(Path(args.repo_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({k: payload[k] for k in ("parameters", "calibration_id", "loo_summary")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
