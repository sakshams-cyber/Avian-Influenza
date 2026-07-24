"""SE(3)-equivariant Graph Neural Network layers (EGNN)."""

from __future__ import annotations

import torch
import torch.nn as nn


class EGNNLayer(nn.Module):
    """
    One EGNN message-passing layer.

    Edge message:   m_ij = MLP_e(h_i, h_j, ||x_i - x_j||^2, e_ij)
    Coord update:   x_i  += sum_j (x_i - x_j) * MLP_x(m_ij)
    Node update:    h_i  = MLP_h(h_i, sum_j m_ij, t_embed)
    """

    def __init__(self, hidden_dim: int = 64, edge_dim: int = 1):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        t_embed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        h : (N, H) node features
        x : (N, 3) coordinates
        edge_index : (2, E)
        edge_attr : (E, edge_dim)
        t_embed : (N, H) time embedding broadcast to nodes
        """
        src, dst = edge_index[0], edge_index[1]
        rel = x[src] - x[dst]
        dist2 = (rel ** 2).sum(dim=-1, keepdim=True)

        edge_in = torch.cat([h[src], h[dst], dist2, edge_attr], dim=-1)
        m_ij = self.edge_mlp(edge_in)

        # Coordinate update (equivariant)
        coord_w = self.coord_mlp(m_ij)  # (E, 1)
        coord_msg = rel * coord_w
        dx = torch.zeros_like(x)
        dx.index_add_(0, src, coord_msg)
        # Normalize by degree for stability
        deg = torch.zeros(x.shape[0], device=x.device).index_add_(
            0, src, torch.ones(src.shape[0], device=x.device)
        ).clamp(min=1.0).unsqueeze(-1)
        x = x + dx / deg

        # Aggregate messages
        agg = torch.zeros(h.shape[0], m_ij.shape[-1], device=h.device, dtype=h.dtype)
        agg.index_add_(0, src, m_ij)

        node_in = torch.cat([h, agg, t_embed], dim=-1)
        h = h + self.node_mlp(node_in)
        return h, x


class EGNN(nn.Module):
    """Stack of EGNN layers with time conditioning."""

    def __init__(
        self,
        node_dim: int = 32,
        hidden_dim: int = 64,
        n_layers: int = 4,
        edge_dim: int = 1,
        time_dim: int = 64,
    ):
        super().__init__()
        self.node_emb = nn.Linear(node_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_dim, edge_dim) for _ in range(n_layers)]
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        h0: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict noise epsilon for coordinates.

        h0 : (N, node_dim)
        x  : (N, 3)
        t  : scalar or (1,) in [0, 1]
        Returns eps_hat : (N, 3)
        """
        if t.dim() == 0:
            t = t.unsqueeze(0)
        t_feat = self.time_mlp(t.float().view(1, 1)).expand(h0.shape[0], -1)
        h = self.node_emb(h0)
        for layer in self.layers:
            h, x = layer(h, x, edge_index, edge_attr, t_feat)
        return self.out_mlp(h)
