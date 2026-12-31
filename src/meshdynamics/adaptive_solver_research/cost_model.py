"""Deterministic offline-fitted algebraic cost model for v0.7 P0 routing.

Deliberately small: two direct-path constants, one multilevel constant, and fixed physics
priors. No case IDs, seeds, references, or runtime timing. Fit support and uncertainty are
recorded by calibrate.py in artifacts/adaptive_solver_v07/p0_cost_calibration.json.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from .features import ProblemFeatures


@dataclass(frozen=True)
class CostCalibration:
    """Frozen cost-model constants (ms units)."""

    k_direct_band: float          # ms per (load step * free DOF * B_rms^2)
    k_direct_elem: float          # ms per (load step * tetrahedron)
    k_multilevel_elem: float      # ms per (load step * tetrahedron * phi)
    c_nu: float                   # Poisson-locking multiplier on max(gamma_nu - 1.5, 0)
    tau_margin: float             # require predicted (v06+selector)/v05 below this to switch
    t_selector_prior_ms: float    # conservative constant selector-overhead allowance
    rule_theta: float             # rule_bw_profile threshold on 0.45*n*B_rms/m_K
    probe_band_lo: float
    probe_band_hi: float
    probe_dof_lo: int
    probe_work_cap: int           # algebraic work units (graph nnz + free nodes), NOT timing

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def calibration_id(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Frozen constants. Updated ONLY from the offline H1-dev calibration (calibrate.py) and
# re-verified by tests against artifacts/adaptive_solver_v07/p0_cost_calibration.json.
DEFAULT_CALIBRATION = CostCalibration(
    k_direct_band=1.5812316839296743e-07,
    k_direct_elem=0.006040034873997502,
    k_multilevel_elem=0.01949598163252453,
    c_nu=0.10,
    tau_margin=0.90,
    t_selector_prior_ms=25.0,
    rule_theta=6.0,
    probe_band_lo=0.80,
    probe_band_hi=1.15,
    probe_dof_lo=6000,
    probe_work_cap=2_000_000,
)


def phi_poisson(gamma_nu: float, c_nu: float) -> float:
    """Multilevel cost inflation from Poisson locking (direct LU is nu-invariant)."""
    return 1.0 + float(c_nu) * max(float(gamma_nu) - 1.5, 0.0)


def predict_v05_ms(f: ProblemFeatures, cal: CostCalibration) -> float:
    """Predicted v0.5 direct LU + L-BFGS trajectory wall time (ms)."""
    return float(f.n_load_steps) * (
        float(cal.k_direct_band) * float(f.n_free_dofs) * float(f.b_rms_dofs) ** 2
        + float(cal.k_direct_elem) * float(f.n_tets)
    )


def predict_v06_ms(f: ProblemFeatures, cal: CostCalibration) -> float:
    """Predicted frozen v0.6 multilevel trajectory wall time (ms)."""
    return float(cal.k_multilevel_elem) * float(f.n_load_steps) * float(f.n_tets) * phi_poisson(
        f.gamma_nu, cal.c_nu
    )


def coarse_lu_cost_ms(n_agg: int, b_coarse_dofs: float, f: ProblemFeatures, cal: CostCalibration) -> float:
    """Conservative coarse-factorisation surcharge, charged once per load step.

    Prior: same LU kernel constant as the fine direct path, applied to the aggregated graph
    (6 DOFs per aggregate). Deliberately generous so the probe can only make the multilevel
    route LESS attractive, never more.
    """
    n_c = 6.0 * float(n_agg)
    return float(f.n_load_steps) * float(cal.k_direct_band) * n_c * float(b_coarse_dofs) ** 2


def predicted_ratio(f: ProblemFeatures, cal: CostCalibration, extra_v06_ms: float = 0.0) -> float:
    """R = (T_v06 + extra + T_selector_prior) / T_v05 (dimensionless)."""
    t5 = predict_v05_ms(f, cal)
    if not (t5 > 0.0):
        return float("inf")
    t6 = predict_v06_ms(f, cal) + float(extra_v06_ms) + float(cal.t_selector_prior_ms)
    return t6 / t5


def rule_ratio(f: ProblemFeatures) -> float:
    """Cheap baseline statistic: projected LU nnz over assembled matrix nnz."""
    if f.m_k_nnz <= 0.0:
        return 0.0
    return 0.45 * float(f.n_free_dofs) * float(f.b_rms_dofs) / float(f.m_k_nnz)


def calibration_from_dict(d: Dict[str, Any]) -> CostCalibration:
    allowed = set(CostCalibration.__dataclass_fields__.keys())
    unknown = set(d.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown calibration key(s): {sorted(unknown)}")
    return CostCalibration(**{k: d[k] for k in allowed})


def load_calibration_artifact(path: str) -> Optional[CostCalibration]:
    """Load a calibration artifact (offline/audit use only; runtime never reads files)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except OSError:
        return None
    params = payload.get("parameters")
    if not isinstance(params, dict):
        return None
    return calibration_from_dict(params)
