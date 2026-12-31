"""Seeded CPU training pipeline with train-only normalization and val-only checkpoint selection."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .config import ExperimentConfig
from .dataset import load_split_cases
from .features import (
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    FeatureNormalizer,
    build_edge_features_torch,
    build_node_features_torch,
    case_material_vec,
    fit_normalizer,
)
from .models import MeshDynamicsGNN, NoNeighborNodeMLP, count_parameters
from .schema import CaseData


def set_deterministic_seed(seed: int, num_threads: int = 2) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(num_threads)))


def _case_to_tensors(case: CaseData) -> Dict[str, torch.Tensor]:
    return {
        "rest": torch.from_numpy(case.rest_positions.astype(np.float32)),
        "edge_index": torch.from_numpy(case.edge_index.astype(np.int64)),
        "fixed": torch.from_numpy(case.fixed_mask.astype(np.bool_)),
        "free": torch.from_numpy((~case.fixed_mask).astype(np.bool_)),
        "mass": torch.from_numpy(case.node_mass_kg.astype(np.float32)),
        "mat": torch.from_numpy(case_material_vec(case)),
        "forces": torch.from_numpy(case.external_forces_n.astype(np.float32)),
        "disp": torch.from_numpy(case.displacement_m.astype(np.float32)),
        "vel": torch.from_numpy(case.velocity_m_s.astype(np.float32)),
        "acc": torch.from_numpy(case.acceleration_m_s2.astype(np.float32)),
        "dt": torch.tensor(float(case.times_s[1] - case.times_s[0]), dtype=torch.float32),
    }


def predict_acceleration_step(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    u_m: torch.Tensor,
    v_m_s: torch.Tensor,
    f_ext_n: torch.Tensor,
    rest_positions: torch.Tensor,
    edge_index: torch.Tensor,
    fixed_mask: torch.Tensor,
    node_mass_kg: torch.Tensor,
    material_vec: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predict normalized and SI physical acceleration [m/s^2], enforcing exact zero on fixed nodes."""
    nf = build_node_features_torch(u_m, v_m_s, f_ext_n, fixed_mask, node_mass_kg, material_vec)
    ef = build_edge_features_torch(rest_positions, edge_index, u_m, v_m_s, node_mass_kg, material_vec)
    nf_n = normalizer.norm_node(nf)
    ef_n = normalizer.norm_edge(ef)
    a_norm = model(nf_n, ef_n, edge_index)
    a_phys = normalizer.denorm_acc(a_norm)
    free_f = (~fixed_mask).to(dtype=a_phys.dtype).unsqueeze(-1)
    a_phys = a_phys * free_f
    a_norm_masked = normalizer.norm_acc(a_phys) * free_f
    return a_norm_masked, a_phys


def rollout_case_torch(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    tensors: Dict[str, torch.Tensor],
    steps: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Free-running rollout using ONLY initial (u_0, v_0) and prescribed external force schedule.

    No future ground-truth state is ever accessed.
    """
    u = tensors["disp"][0].clone()
    v = tensors["vel"][0].clone()
    fixed = tensors["fixed"]
    free_f = tensors["free"].to(dtype=u.dtype).unsqueeze(-1)
    u = u * free_f
    v = v * free_f
    dt = tensors["dt"]

    disp_list: List[torch.Tensor] = []
    vel_list: List[torch.Tensor] = []
    acc_list: List[torch.Tensor] = []

    for t in range(steps):
        _, a = predict_acceleration_step(
            model=model,
            normalizer=normalizer,
            u_m=u,
            v_m_s=v,
            f_ext_n=tensors["forces"][t],
            rest_positions=tensors["rest"],
            edge_index=tensors["edge_index"],
            fixed_mask=fixed,
            node_mass_kg=tensors["mass"],
            material_vec=tensors["mat"],
        )
        disp_list.append(u)
        vel_list.append(v)
        acc_list.append(a)
        if t + 1 < steps:
            v = (v + dt * a) * free_f
            u = (u + dt * v) * free_f

    return torch.stack(disp_list, dim=0), torch.stack(vel_list, dim=0), torch.stack(acc_list, dim=0)


@torch.no_grad()
def _evaluate_val(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    val_tensors: List[Dict[str, torch.Tensor]],
    rollout_steps: int,
) -> Dict[str, float]:
    """Compute validation-only selection metrics (never touches test or OOD)."""
    model.eval()
    acc_sq_sum = 0.0
    acc_count = 0
    disp_sq_sum = 0.0
    disp_count = 0

    for td in val_tensors:
        steps = min(rollout_steps, int(td["disp"].shape[0]))
        free = td["free"]
        # One-step teacher-forced accel RMSE
        for t in range(steps):
            _, a_pred = predict_acceleration_step(
                model,
                normalizer,
                td["disp"][t],
                td["vel"][t],
                td["forces"][t],
                td["rest"],
                td["edge_index"],
                td["fixed"],
                td["mass"],
                td["mat"],
            )
            diff = a_pred[free] - td["acc"][t, free]
            acc_sq_sum += float((diff**2).sum().item())
            acc_count += int(diff.numel())

        # Free-running rollout displacement RMSE
        u_roll, _, _ = rollout_case_torch(model, normalizer, td, steps)
        udiff = u_roll[:, free, :] - td["disp"][:steps, free, :]
        disp_sq_sum += float((udiff**2).sum().item())
        disp_count += int(udiff.numel())

    return {
        "val_one_step_accel_rmse_m_s2": float(np.sqrt(acc_sq_sum / max(acc_count, 1))),
        "val_rollout_disp_rmse_m": float(np.sqrt(disp_sq_sum / max(disp_count, 1))),
    }


def _build_model(model_type: str, cfg: ExperimentConfig) -> nn.Module:
    if model_type == "gnn":
        return MeshDynamicsGNN(
            node_in_dim=len(NODE_FEATURE_NAMES),
            edge_in_dim=len(EDGE_FEATURE_NAMES),
            hidden_dim=cfg.model.hidden_dim,
            num_message_passing_steps=cfg.model.num_message_passing_steps,
            mlp_hidden_layers=cfg.model.mlp_hidden_layers,
            aggregation=cfg.model.aggregation,
        )
    if model_type == "node_mlp":
        return NoNeighborNodeMLP(
            node_in_dim=len(NODE_FEATURE_NAMES),
            hidden_dim=cfg.model.node_mlp_hidden_dim,
            mlp_hidden_layers=cfg.model.mlp_hidden_layers + 1,
        )
    raise ValueError(f"Unknown trainable model_type: {model_type}")


def train_model(
    model_type: str,
    cfg: ExperimentConfig,
    dataset_dir: Union[str, Path],
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train one model ('gnn' or 'node_mlp') strictly on train and select checkpoint strictly on val."""
    if model_type not in ("gnn", "node_mlp"):
        raise ValueError(f"model_type must be 'gnn' or 'node_mlp', got '{model_type}'.")

    seed_offset = 0 if model_type == "gnn" else 17
    set_deterministic_seed(cfg.seed + seed_offset, num_threads=cfg.num_threads)

    out_dir = Path(run_dir) / model_type
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cases = load_split_cases(dataset_dir, "train")
    val_cases = load_split_cases(dataset_dir, "val")
    if not train_cases or not val_cases:
        raise ValueError("Both train and val splits must be non-empty.")

    # Guard: ensure NO test/ood case is ever loaded here
    normalizer = fit_normalizer(train_cases)
    normalizer.save(out_dir / "normalizer.json")

    train_tensors = [_case_to_tensors(c) for c in train_cases]
    val_tensors = [_case_to_tensors(c) for c in val_cases]

    model = _build_model(model_type, cfg)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.training.scheduler_factor,
        patience=cfg.training.scheduler_patience,
    )

    h_train = cfg.training.rollout_horizon_train
    batch_size = max(1, int(cfg.training.batch_size))
    noise_scale = cfg.training.input_noise_scale
    disp_w = cfg.training.disp_loss_weight
    select_metric = cfg.training.select_metric
    rng = np.random.default_rng(cfg.seed + 99 + seed_offset)

    # Pre-index valid (case_idx, start_t) windows of full length h_train
    all_windows: List[Tuple[int, int]] = []
    for ci, td in enumerate(train_tensors):
        t_len = int(td["disp"].shape[0])
        max_start = max(1, t_len - h_train)
        for t0 in range(max_start):
            all_windows.append((ci, t0))

    best_metric = float("inf")
    best_epoch = -1
    history: List[Dict[str, float]] = []
    ckpt_path = out_dir / "best_checkpoint.pt"

    t_start = time.perf_counter()
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        order = rng.permutation(len(all_windows))
        epoch_loss_sum = 0.0
        epoch_steps = 0

        for b_start in range(0, len(order), batch_size):
            b_indices = order[b_start : b_start + batch_size]
            # Assemble a single disjoint super-graph for this minibatch of windows
            u_list, v_list, rest_list, eidx_list = [], [], [], []
            fixed_list, free_list, mass_list, mat_list = [], [], [], []
            forces_per_k: List[List[torch.Tensor]] = [[] for _ in range(h_train)]
            acc_per_k: List[List[torch.Tensor]] = [[] for _ in range(h_train)]
            disp_next_per_k: List[List[torch.Tensor]] = [[] for _ in range(h_train)]
            dt_list: List[torch.Tensor] = []

            node_offset = 0
            for idx in b_indices:
                ci, t0 = all_windows[int(idx)]
                td = train_tensors[ci]
                n_nodes = int(td["rest"].shape[0])
                u_list.append(td["disp"][t0])
                v_list.append(td["vel"][t0])
                rest_list.append(td["rest"])
                eidx_list.append(td["edge_index"] + node_offset)
                fixed_list.append(td["fixed"])
                free_list.append(td["free"])
                mass_list.append(td["mass"])
                mat_list.append(td["mat"].unsqueeze(0).expand(n_nodes, -1))
                dt_list.append(td["dt"].expand(n_nodes, 1))
                for k in range(h_train):
                    t = min(t0 + k, int(td["disp"].shape[0]) - 1)
                    t_next = min(t + 1, int(td["disp"].shape[0]) - 1)
                    forces_per_k[k].append(td["forces"][t])
                    acc_per_k[k].append(td["acc"][t])
                    disp_next_per_k[k].append(td["disp"][t_next])
                node_offset += n_nodes

            u = torch.cat(u_list, dim=0)
            v = torch.cat(v_list, dim=0)
            rest = torch.cat(rest_list, dim=0)
            eidx = torch.cat(eidx_list, dim=1)
            fixed = torch.cat(fixed_list, dim=0)
            free = torch.cat(free_list, dim=0)
            free_f = free.to(dtype=torch.float32).unsqueeze(-1)
            mass = torch.cat(mass_list, dim=0)
            mat = torch.cat(mat_list, dim=0)
            dt_b = torch.cat(dt_list, dim=0)

            if noise_scale > 0.0:
                u = u + torch.randn_like(u) * (noise_scale * normalizer.disp_scale_m)
                v = v + torch.randn_like(v) * (noise_scale * normalizer.vel_scale_m_s)
            u = u * free_f
            v = v * free_f

            optimizer.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), dtype=torch.float32)
            loss_disp = torch.zeros((), dtype=torch.float32)

            for k in range(h_train):
                f_k = torch.cat(forces_per_k[k], dim=0)
                a_true_k = torch.cat(acc_per_k[k], dim=0)
                u_next_true_k = torch.cat(disp_next_per_k[k], dim=0)

                a_norm_pred, a_phys_pred = predict_acceleration_step(
                    model, normalizer, u, v, f_k, rest, eidx, fixed, mass, mat
                )
                a_norm_true = normalizer.norm_acc(a_true_k)
                diff_a = a_norm_pred[free] - a_norm_true[free]
                loss_acc = loss_acc + torch.mean(diff_a**2)

                v = (v + dt_b * a_phys_pred) * free_f
                u = (u + dt_b * v) * free_f
                if disp_w > 0.0:
                    diff_u = (u[free] - u_next_true_k[free]) / normalizer.disp_scale_m
                    loss_disp = loss_disp + torch.mean(diff_u**2)

            loss = (loss_acc + disp_w * loss_disp) / float(h_train)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} ({model_type}).")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
            optimizer.step()

            epoch_loss_sum += float(loss.item())
            epoch_steps += 1

        train_loss = epoch_loss_sum / max(epoch_steps, 1)
        val_metrics = _evaluate_val(model, normalizer, val_tensors, cfg.eval.rollout_steps)
        sel_val = float(val_metrics[select_metric])
        scheduler.step(sel_val)

        cur_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "lr": cur_lr,
            **val_metrics,
        }
        history.append(row)

        if sel_val < best_metric:
            best_metric = sel_val
            best_epoch = epoch
            torch.save(
                {
                    "model_type": model_type,
                    "model_kwargs": model.init_kwargs(),
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "selection_split": "val",
                    "selection_metric_name": select_metric,
                    "selection_metric_value": sel_val,
                    "train_loss": train_loss,
                    "seed": cfg.seed + seed_offset,
                    "num_parameters": n_params,
                },
                ckpt_path,
            )

    train_time_s = float(time.perf_counter() - t_start)
    summary: Dict[str, Any] = {
        "model_type": model_type,
        "num_parameters": n_params,
        "num_train_cases": len(train_cases),
        "num_val_cases": len(val_cases),
        "epochs": cfg.training.epochs,
        "rollout_horizon_train": h_train,
        "input_noise_scale": noise_scale,
        "disp_loss_weight": disp_w,
        "num_threads": cfg.num_threads,
        "selection_split": "val",
        "selection_metric_name": select_metric,
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "final_train_loss": history[-1]["train_loss"],
        "train_time_s": train_time_s,
        "history": history,
    }
    with (out_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_trained_model(model_dir: Union[str, Path]) -> Tuple[nn.Module, FeatureNormalizer, Dict[str, Any]]:
    """Reload a trained model checkpoint and its train-only normalizer."""
    d = Path(model_dir)
    normalizer = FeatureNormalizer.load(d / "normalizer.json")
    ckpt = torch.load(d / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    mtype = str(ckpt["model_type"])
    kwargs = dict(ckpt["model_kwargs"])
    if mtype == "gnn":
        model: nn.Module = MeshDynamicsGNN(**kwargs)
    elif mtype == "node_mlp":
        model = NoNeighborNodeMLP(**kwargs)
    else:
        raise ValueError(f"Unknown model_type in checkpoint: {mtype}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, normalizer, meta
