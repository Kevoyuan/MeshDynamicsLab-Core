"""Reproducible configuration dataclasses with explicit SI units and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from .schema import SI_UNITS, SchemaValidationError


@dataclass(frozen=True)
class DataConfig:
    num_train: int = 48
    num_val: int = 12
    num_test: int = 12
    num_ood: int = 12
    num_steps: int = 48
    dt_s: float = 0.0011
    cfl_safety_factor: float = 0.45
    discretizations: List[List[int]] = field(default_factory=lambda: [[4, 2, 2], [5, 2, 2]])
    ood_discretizations: List[List[int]] = field(default_factory=lambda: [[6, 2, 2]])
    beam_length_range_m: Tuple[float, float] = (0.55, 0.65)
    beam_width_range_m: Tuple[float, float] = (0.14, 0.16)
    beam_height_range_m: Tuple[float, float] = (0.14, 0.16)
    youngs_modulus_range_pa: Tuple[float, float] = (300000.0, 550000.0)
    ood_youngs_modulus_range_pa: Tuple[float, float] = (620000.0, 820000.0)
    poissons_ratio_range: Tuple[float, float] = (0.25, 0.35)
    density_range_kg_m3: Tuple[float, float] = (980.0, 1220.0)
    damping_alpha_range_s_inv: Tuple[float, float] = (0.5, 2.5)
    peak_force_range_n: Tuple[float, float] = (6.0, 16.0)
    ood_peak_force_range_n: Tuple[float, float] = (18.0, 26.0)
    pulse_fraction_range: Tuple[float, float] = (0.28, 0.58)
    axial_fraction_range: Tuple[float, float] = (-0.15, 0.15)
    lateral_fraction_range: Tuple[float, float] = (-0.25, 0.25)

    def validate(self) -> None:
        if self.num_train < 1 or self.num_val < 1 or self.num_test < 1:
            raise ValueError("num_train, num_val, and num_test must be >= 1.")
        if self.num_ood < 0:
            raise ValueError("num_ood must be >= 0.")
        if self.num_steps < 2:
            raise ValueError("num_steps must be >= 2.")
        if self.dt_s <= 0.0:
            raise ValueError("dt_s must be > 0.")
        if not (0.0 < self.cfl_safety_factor < 1.0):
            raise ValueError("cfl_safety_factor must be in (0, 1).")
        if not self.discretizations:
            raise ValueError("discretizations must be non-empty.")
        for disc in list(self.discretizations) + list(self.ood_discretizations):
            if len(disc) != 3 or any(int(c) < 1 for c in disc):
                raise ValueError(f"Invalid discretization {disc}; expected 3 positive ints.")
        _check_range("beam_length_range_m", self.beam_length_range_m, positive=True)
        _check_range("beam_width_range_m", self.beam_width_range_m, positive=True)
        _check_range("beam_height_range_m", self.beam_height_range_m, positive=True)
        _check_range("youngs_modulus_range_pa", self.youngs_modulus_range_pa, positive=True)
        _check_range("ood_youngs_modulus_range_pa", self.ood_youngs_modulus_range_pa, positive=True)
        _check_range("poissons_ratio_range", self.poissons_ratio_range, positive=False)
        if not (-0.5 < self.poissons_ratio_range[0] and self.poissons_ratio_range[1] < 0.49):
            raise ValueError("poissons_ratio_range must lie strictly inside (-0.5, 0.49).")
        _check_range("density_range_kg_m3", self.density_range_kg_m3, positive=True)
        _check_range("damping_alpha_range_s_inv", self.damping_alpha_range_s_inv, positive=False)
        if self.damping_alpha_range_s_inv[0] < 0.0:
            raise ValueError("damping_alpha_range_s_inv must be >= 0.")
        _check_range("peak_force_range_n", self.peak_force_range_n, positive=True)
        _check_range("ood_peak_force_range_n", self.ood_peak_force_range_n, positive=True)
        _check_range("pulse_fraction_range", self.pulse_fraction_range, positive=True)
        if self.pulse_fraction_range[1] > 1.0:
            raise ValueError("pulse_fraction_range upper bound must be <= 1.0.")


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 48
    num_message_passing_steps: int = 4
    mlp_hidden_layers: int = 2
    node_mlp_hidden_dim: int = 48
    aggregation: str = "sum"

    def validate(self) -> None:
        if self.hidden_dim < 4 or self.node_mlp_hidden_dim < 4:
            raise ValueError("hidden_dim and node_mlp_hidden_dim must be >= 4.")
        if self.num_message_passing_steps < 1:
            raise ValueError("num_message_passing_steps must be >= 1.")
        if self.mlp_hidden_layers < 1:
            raise ValueError("mlp_hidden_layers must be >= 1.")
        if self.aggregation not in ("sum", "mean"):
            raise ValueError("aggregation must be 'sum' or 'mean'.")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 25
    batch_size: int = 1
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    rollout_horizon_train: int = 3
    input_noise_scale: float = 0.01
    disp_loss_weight: float = 0.25
    select_metric: str = "val_rollout_disp_rmse_m"
    scheduler_patience: int = 6
    scheduler_factor: float = 0.5

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be > 0.")
        if self.rollout_horizon_train < 1:
            raise ValueError("rollout_horizon_train must be >= 1.")
        if self.input_noise_scale < 0.0:
            raise ValueError("input_noise_scale must be >= 0.")
        if self.disp_loss_weight < 0.0:
            raise ValueError("disp_loss_weight must be >= 0.")
        if self.select_metric not in (
            "val_rollout_disp_rmse_m",
            "val_one_step_accel_rmse_m_s2",
        ):
            raise ValueError(f"Unsupported select_metric: {self.select_metric}")


@dataclass(frozen=True)
class EvalConfig:
    rollout_steps: int = 48
    nonfinite_threshold: float = 1000.0
    export_vtu: bool = True
    include_hic15_demo: bool = True
    benchmark_warmup: int = 2
    benchmark_repeats: int = 5

    def validate(self) -> None:
        if self.rollout_steps < 2:
            raise ValueError("rollout_steps must be >= 2.")
        if self.nonfinite_threshold <= 0.0:
            raise ValueError("nonfinite_threshold must be > 0.")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    seed: int
    num_threads: int
    units: Dict[str, str]
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    eval: EvalConfig

    def validate(self) -> None:
        if not self.experiment_name or "/" in self.experiment_name or "\\" in self.experiment_name:
            raise ValueError("experiment_name must be a non-empty identifier without path separators.")
        if self.num_threads < 1:
            raise ValueError("num_threads must be >= 1.")
        if self.units != SI_UNITS:
            raise SchemaValidationError(f"Config units must match SI_UNITS={SI_UNITS}, got {self.units}.")
        self.data.validate()
        self.model.validate()
        self.training.validate()
        self.eval.validate()
        if self.eval.rollout_steps > self.data.num_steps:
            raise ValueError("eval.rollout_steps cannot exceed data.num_steps.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _check_range(name: str, pair: Tuple[float, float], positive: bool) -> None:
    if len(pair) != 2:
        raise ValueError(f"{name} must have length 2.")
    lo, hi = float(pair[0]), float(pair[1])
    if lo > hi:
        raise ValueError(f"{name} lower bound {lo} exceeds upper bound {hi}.")
    if positive and lo <= 0.0:
        raise ValueError(f"{name} must be strictly positive.")


def _as_tuple2(values: Any) -> Tuple[float, float]:
    return (float(values[0]), float(values[1]))


def load_config(path: Union[str, Path]) -> ExperimentConfig:
    """Load and validate an experiment config from JSON (or TOML if tomllib/tomli is installed)."""
    p = Path(path)
    raw: Dict[str, Any]
    if p.suffix.lower() == ".toml":
        try:
            import tomllib  # type: ignore[import-not-found]
        except ImportError:
            try:
                import tomli as tomllib  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("Reading TOML configs requires Python 3.11+ or tomli.") from exc
        with p.open("rb") as f:
            raw = tomllib.load(f)
    else:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)

    d = dict(raw["data"])
    for key in (
        "beam_length_range_m",
        "beam_width_range_m",
        "beam_height_range_m",
        "youngs_modulus_range_pa",
        "ood_youngs_modulus_range_pa",
        "poissons_ratio_range",
        "density_range_kg_m3",
        "damping_alpha_range_s_inv",
        "peak_force_range_n",
        "ood_peak_force_range_n",
        "pulse_fraction_range",
        "axial_fraction_range",
        "lateral_fraction_range",
    ):
        if key in d:
            d[key] = _as_tuple2(d[key])

    cfg = ExperimentConfig(
        experiment_name=str(raw["experiment_name"]),
        seed=int(raw["seed"]),
        num_threads=int(raw.get("num_threads", 2)),
        units=dict(raw.get("units", SI_UNITS)),
        data=DataConfig(**d),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        eval=EvalConfig(**raw.get("eval", {})),
    )
    cfg.validate()
    return cfg


def save_config(cfg: ExperimentConfig, path: Union[str, Path]) -> None:
    """Save a validated experiment config as portable JSON."""
    cfg.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2, sort_keys=False)
