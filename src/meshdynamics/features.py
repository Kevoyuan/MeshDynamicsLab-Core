"""Graph feature construction and train-only feature normalization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import torch

from .schema import CaseData

NODE_FEATURE_NAMES: List[str] = [
    "u_x_m",
    "u_y_m",
    "u_z_m",
    "v_x_m_s",
    "v_y_m_s",
    "v_z_m_s",
    "fixed_mask",
    "f_ext_over_m_x_m_s2",
    "f_ext_over_m_y_m_s2",
    "f_ext_over_m_z_m_s2",
    "log10_node_mass_kg",
    "log10_youngs_modulus_pa",
    "poissons_ratio",
    "log10_density_kg_m3",
    "damping_alpha_s_inv",
]

EDGE_FEATURE_NAMES: List[str] = [
    "r0_x_m",
    "r0_y_m",
    "r0_z_m",
    "r0_norm_m",
    "du_x_m",
    "du_y_m",
    "du_z_m",
    "r_x_m",
    "r_y_m",
    "r_z_m",
    "dr_norm_m",
    "dv_x_m_s",
    "dv_y_m_s",
    "dv_z_m_s",
    "log10_youngs_modulus_pa",
    "poissons_ratio",
    "log10_dst_mass_kg",
]

TARGET_FEATURE_NAMES: List[str] = ["a_x_m_s2", "a_y_m_s2", "a_z_m_s2"]


def build_node_features_torch(
    u_m: torch.Tensor,
    v_m_s: torch.Tensor,
    f_ext_n: torch.Tensor,
    fixed_mask: torch.Tensor,
    node_mass_kg: torch.Tensor,
    material_vec: torch.Tensor,
) -> torch.Tensor:
    """Build (N, 15) translation-invariant node feature tensor.

    material_vec has shape (4,): [log10(E), nu, log10(rho), alpha] or (N, 4) for batched graphs.
    """
    n_nodes = u_m.shape[0]
    fixed_f = fixed_mask.to(dtype=u_m.dtype).unsqueeze(-1)
    f_over_m = f_ext_n / node_mass_kg.unsqueeze(-1)
    log_m = torch.log10(node_mass_kg).unsqueeze(-1)
    if material_vec.ndim == 1:
        mat = material_vec.unsqueeze(0).expand(n_nodes, -1)
    else:
        mat = material_vec
    return torch.cat([u_m, v_m_s, fixed_f, f_over_m, log_m, mat], dim=-1)


def build_edge_features_torch(
    rest_positions: torch.Tensor,
    edge_index: torch.Tensor,
    u_m: torch.Tensor,
    v_m_s: torch.Tensor,
    node_mass_kg: torch.Tensor,
    material_vec: torch.Tensor,
) -> torch.Tensor:
    """Build (E_dir, 17) relative geometry, kinematics, and material edge features.

    edge_index[0] is src (i), edge_index[1] is dst (j).
    Relative vectors are computed as dst - src (translation-invariant).
    """
    src = edge_index[0]
    dst = edge_index[1]
    n_edges = src.shape[0]

    r0 = rest_positions[dst] - rest_positions[src]
    r0_norm = torch.linalg.norm(r0, dim=-1, keepdim=True)
    du = u_m[dst] - u_m[src]
    r = r0 + du
    r_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
    dr_norm = r_norm - r0_norm
    dv = v_m_s[dst] - v_m_s[src]

    if material_vec.ndim == 1:
        mat_e = material_vec[:2].unsqueeze(0).expand(n_edges, -1)
    else:
        mat_e = material_vec[dst, :2]
    log_dst_m = torch.log10(node_mass_kg[dst]).unsqueeze(-1)

    return torch.cat([r0, r0_norm, du, r, dr_norm, dv, mat_e, log_dst_m], dim=-1)


def case_material_vec(case: CaseData) -> np.ndarray:
    return np.array(
        [
            np.log10(float(case.material["youngs_modulus_pa"])),
            float(case.material["poissons_ratio"]),
            np.log10(float(case.material["density_kg_m3"])),
            float(case.material["damping_alpha_s_inv"]),
        ],
        dtype=np.float32,
    )


@dataclass
class FeatureNormalizer:
    """Train-only mean/std normalizer with explicit eps floor and JSON persistence."""

    node_mean: torch.Tensor
    node_std: torch.Tensor
    edge_mean: torch.Tensor
    edge_std: torch.Tensor
    acc_mean: torch.Tensor
    acc_std: torch.Tensor
    disp_scale_m: float
    vel_scale_m_s: float
    fit_split: str = "train"
    num_cases: int = 0
    num_steps_total: int = 0

    def norm_node(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.node_mean.to(x.dtype)) / self.node_std.to(x.dtype)

    def norm_edge(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.edge_mean.to(x.dtype)) / self.edge_std.to(x.dtype)

    def norm_acc(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.acc_mean.to(a.dtype)) / self.acc_std.to(a.dtype)

    def denorm_acc(self, a_norm: torch.Tensor) -> torch.Tensor:
        return a_norm * self.acc_std.to(a_norm.dtype) + self.acc_mean.to(a_norm.dtype)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fit_split": self.fit_split,
            "num_cases": int(self.num_cases),
            "num_steps_total": int(self.num_steps_total),
            "node_feature_names": NODE_FEATURE_NAMES,
            "edge_feature_names": EDGE_FEATURE_NAMES,
            "target_feature_names": TARGET_FEATURE_NAMES,
            "node_mean": [float(v) for v in self.node_mean.tolist()],
            "node_std": [float(v) for v in self.node_std.tolist()],
            "edge_mean": [float(v) for v in self.edge_mean.tolist()],
            "edge_std": [float(v) for v in self.edge_std.tolist()],
            "acc_mean": [float(v) for v in self.acc_mean.tolist()],
            "acc_std": [float(v) for v in self.acc_std.tolist()],
            "disp_scale_m": float(self.disp_scale_m),
            "vel_scale_m_s": float(self.vel_scale_m_s),
        }

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeatureNormalizer":
        with Path(path).open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            node_mean=torch.tensor(d["node_mean"], dtype=torch.float32),
            node_std=torch.tensor(d["node_std"], dtype=torch.float32),
            edge_mean=torch.tensor(d["edge_mean"], dtype=torch.float32),
            edge_std=torch.tensor(d["edge_std"], dtype=torch.float32),
            acc_mean=torch.tensor(d["acc_mean"], dtype=torch.float32),
            acc_std=torch.tensor(d["acc_std"], dtype=torch.float32),
            disp_scale_m=float(d["disp_scale_m"]),
            vel_scale_m_s=float(d["vel_scale_m_s"]),
            fit_split=str(d["fit_split"]),
            num_cases=int(d["num_cases"]),
            num_steps_total=int(d["num_steps_total"]),
        )


def fit_normalizer(train_cases: List[CaseData], eps: float = 1e-6) -> FeatureNormalizer:
    """Compute feature and target statistics strictly from the training split."""
    if not train_cases:
        raise ValueError("Cannot fit normalizer on empty case list.")
    for c in train_cases:
        if c.split != "train":
            raise ValueError(f"Normalizer leakage guard: expected split='train', got '{c.split}' ({c.case_id}).")

    node_chunks: List[np.ndarray] = []
    edge_chunks: List[np.ndarray] = []
    acc_chunks: List[np.ndarray] = []
    disp_rms_acc: List[np.ndarray] = []
    vel_rms_acc: List[np.ndarray] = []
    total_steps = 0

    for c in train_cases:
        rest = torch.from_numpy(c.rest_positions.astype(np.float32))
        eidx = torch.from_numpy(c.edge_index.astype(np.int64))
        fixed = torch.from_numpy(c.fixed_mask.astype(np.bool_))
        mass = torch.from_numpy(c.node_mass_kg.astype(np.float32))
        mat = torch.from_numpy(case_material_vec(c))
        free = ~fixed

        t_steps = int(c.times_s.shape[0])
        total_steps += t_steps
        for t in range(t_steps):
            u = torch.from_numpy(c.displacement_m[t].astype(np.float32))
            v = torch.from_numpy(c.velocity_m_s[t].astype(np.float32))
            f = torch.from_numpy(c.external_forces_n[t].astype(np.float32))
            a = c.acceleration_m_s2[t].astype(np.float32)

            nf = build_node_features_torch(u, v, f, fixed, mass, mat).numpy()
            ef = build_edge_features_torch(rest, eidx, u, v, mass, mat).numpy()
            node_chunks.append(nf)
            edge_chunks.append(ef)
            acc_chunks.append(a[free.numpy()])
            disp_rms_acc.append(c.displacement_m[t, free.numpy()].astype(np.float32))
            vel_rms_acc.append(c.velocity_m_s[t, free.numpy()].astype(np.float32))

    node_all = np.concatenate(node_chunks, axis=0).astype(np.float64)
    edge_all = np.concatenate(edge_chunks, axis=0).astype(np.float64)
    acc_all = np.concatenate(acc_chunks, axis=0).astype(np.float64)
    disp_all = np.concatenate(disp_rms_acc, axis=0).astype(np.float64)
    vel_all = np.concatenate(vel_rms_acc, axis=0).astype(np.float64)

    def _stats(arr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < eps, 1.0, std)
        return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)

    n_mean, n_std = _stats(node_all)
    e_mean, e_std = _stats(edge_all)
    a_mean, a_std = _stats(acc_all)
    disp_scale = float(max(np.sqrt(np.mean(disp_all**2)), eps))
    vel_scale = float(max(np.sqrt(np.mean(vel_all**2)), eps))

    return FeatureNormalizer(
        node_mean=n_mean,
        node_std=n_std,
        edge_mean=e_mean,
        edge_std=e_std,
        acc_mean=a_mean,
        acc_std=a_std,
        disp_scale_m=disp_scale,
        vel_scale_m_s=vel_scale,
        fit_split="train",
        num_cases=len(train_cases),
        num_steps_total=total_steps,
    )
