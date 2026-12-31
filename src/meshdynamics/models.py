"""Original pure-PyTorch Encode-Process-Decode Mesh GNN and baselines.

No third-party graph library required. Inspired conceptually by MeshGraphNets
(Pfaff et al., ICLR 2021), written completely from scratch in pure PyTorch.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    hidden_layers: int = 2,
    use_layer_norm: bool = True,
) -> nn.Sequential:
    """Build a SiLU MLP with optional trailing LayerNorm for stable message passing."""
    layers: List[nn.Module] = []
    cur = in_dim
    for _ in range(hidden_layers):
        layers.append(nn.Linear(cur, hidden_dim))
        layers.append(nn.SiLU())
        cur = hidden_dim
    layers.append(nn.Linear(cur, out_dim))
    if use_layer_norm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


def scatter_aggregate(
    messages: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
    aggregation: str = "sum",
) -> torch.Tensor:
    """Pure-PyTorch permutation-invariant scatter sum/mean aggregation onto destination nodes."""
    out = messages.new_zeros((num_nodes, messages.shape[-1]))
    out.index_add_(0, dst, messages)
    if aggregation == "mean":
        counts = messages.new_zeros((num_nodes,))
        counts.index_add_(0, dst, messages.new_ones((dst.shape[0],)))
        counts = counts.clamp_min(1.0).unsqueeze(-1)
        out = out / counts
    elif aggregation != "sum":
        raise ValueError(f"Unsupported aggregation: {aggregation}")
    return out


class MessagePassingBlock(nn.Module):
    """One residual edge-then-node interaction block."""

    def __init__(
        self,
        hidden_dim: int,
        mlp_hidden_layers: int = 2,
        aggregation: str = "sum",
    ) -> None:
        super().__init__()
        self.aggregation = aggregation
        self.edge_mlp = build_mlp(
            in_dim=3 * hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            hidden_layers=mlp_hidden_layers,
            use_layer_norm=True,
        )
        self.node_mlp = build_mlp(
            in_dim=2 * hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            hidden_layers=mlp_hidden_layers,
            use_layer_norm=True,
        )

    def forward(
        self,
        node_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src = edge_index[0]
        dst = edge_index[1]
        edge_in = torch.cat([node_emb[src], node_emb[dst], edge_emb], dim=-1)
        edge_next = edge_emb + self.edge_mlp(edge_in)

        agg = scatter_aggregate(edge_next, dst, num_nodes=node_emb.shape[0], aggregation=self.aggregation)
        node_in = torch.cat([node_emb, agg], dim=-1)
        node_next = node_emb + self.node_mlp(node_in)
        return node_next, edge_next


class MeshDynamicsGNN(nn.Module):
    """Encode-Process-Decode GNN predicting normalized nodal acceleration."""

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 48,
        num_message_passing_steps: int = 4,
        mlp_hidden_layers: int = 2,
        aggregation: str = "sum",
    ) -> None:
        super().__init__()
        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_dim = hidden_dim
        self.num_message_passing_steps = num_message_passing_steps
        self.mlp_hidden_layers = mlp_hidden_layers
        self.aggregation = aggregation

        self.node_encoder = build_mlp(node_in_dim, hidden_dim, hidden_dim, mlp_hidden_layers, use_layer_norm=True)
        self.edge_encoder = build_mlp(edge_in_dim, hidden_dim, hidden_dim, mlp_hidden_layers, use_layer_norm=True)
        self.processor = nn.ModuleList(
            [
                MessagePassingBlock(hidden_dim, mlp_hidden_layers=mlp_hidden_layers, aggregation=aggregation)
                for _ in range(num_message_passing_steps)
            ]
        )
        self.decoder = build_mlp(hidden_dim, hidden_dim, 3, mlp_hidden_layers, use_layer_norm=False)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_encoder(node_features)
        e = self.edge_encoder(edge_features)
        for block in self.processor:
            h, e = block(h, e, edge_index)
        return self.decoder(h)

    def init_kwargs(self) -> Dict[str, object]:
        return {
            "node_in_dim": self.node_in_dim,
            "edge_in_dim": self.edge_in_dim,
            "hidden_dim": self.hidden_dim,
            "num_message_passing_steps": self.num_message_passing_steps,
            "mlp_hidden_layers": self.mlp_hidden_layers,
            "aggregation": self.aggregation,
        }


class NoNeighborNodeMLP(nn.Module):
    """Ablation baseline: node-wise MLP with no graph edges or neighbor communication."""

    def __init__(
        self,
        node_in_dim: int,
        hidden_dim: int = 48,
        mlp_hidden_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_in_dim = node_in_dim
        self.hidden_dim = hidden_dim
        self.mlp_hidden_layers = mlp_hidden_layers
        self.net = build_mlp(node_in_dim, hidden_dim, 3, mlp_hidden_layers, use_layer_norm=False)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,  # noqa: ARG002 - kept for uniform interface
        edge_index: torch.Tensor,     # noqa: ARG002 - kept for uniform interface
    ) -> torch.Tensor:
        return self.net(node_features)

    def init_kwargs(self) -> Dict[str, object]:
        return {
            "node_in_dim": self.node_in_dim,
            "hidden_dim": self.hidden_dim,
            "mlp_hidden_layers": self.mlp_hidden_layers,
        }


def collate_graphs(
    graphs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch variable-size graphs into a single disjoint super-graph.

    Returns (node_features, edge_features, edge_index, batch_node_idx).
    """
    node_list: List[torch.Tensor] = []
    edge_list: List[torch.Tensor] = []
    eidx_list: List[torch.Tensor] = []
    batch_list: List[torch.Tensor] = []
    node_offset = 0
    for b, (nf, ef, eidx) in enumerate(graphs):
        n_nodes = nf.shape[0]
        node_list.append(nf)
        edge_list.append(ef)
        eidx_list.append(eidx + node_offset)
        batch_list.append(torch.full((n_nodes,), b, dtype=torch.long))
        node_offset += n_nodes
    return (
        torch.cat(node_list, dim=0),
        torch.cat(edge_list, dim=0),
        torch.cat(eidx_list, dim=1),
        torch.cat(batch_list, dim=0),
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
