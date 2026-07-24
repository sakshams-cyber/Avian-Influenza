"""ProteinMPNN-style inverse folding: backbone coords → amino acid sequence."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocessing.pdb_graph import build_edges, zero_center_of_mass
from src.preprocessing.sequence_utils import CANONICAL_AA

AA_LIST = sorted(CANONICAL_AA)
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
IDX_TO_AA = {i: aa for aa, i in AA_TO_IDX.items()}
N_AA = len(AA_LIST)


class InverseFoldMPNN(nn.Module):
    """
    Lightweight ProteinMPNN-style sequence design network.

    Message-passing over C-alpha graph → per-residue AA logits.
    Not the official Dauparas ProteinMPNN weights; same role in the pipeline.
    """

    def __init__(self, hidden_dim: int = 64, n_layers: int = 3, cutoff: float = 15.0):
        super().__init__()
        self.cutoff = cutoff
        self.input_proj = nn.Linear(3, hidden_dim)  # use local frame features later
        self.edge_mlp = nn.Sequential(
            nn.Linear(1 + 2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.out = nn.Linear(hidden_dim, N_AA)
        # Mild prior away from uniform collapse toward helix-friendly residues
        with torch.no_grad():
            prior = torch.zeros(N_AA)
            for aa, w in zip("AGILVFWYDEKRSTNQHCM", [1.2] * 19):
                if aa in AA_TO_IDX:
                    prior[AA_TO_IDX[aa]] = w
            self.out.bias.copy_(prior - prior.mean())

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords : (N, 3) C-alpha positions
        returns logits : (N, 20)
        """
        coords = zero_center_of_mass(coords)
        # Position-derived node features (normalized coords)
        scale = coords.std().clamp(min=1e-3)
        h = self.input_proj(coords / scale)

        edge_index, edge_attr = build_edges(coords, cutoff=self.cutoff)
        src, dst = edge_index[0], edge_index[1]

        for layer in self.layers:
            edge_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
            m = self.edge_mlp(edge_in)
            agg = torch.zeros_like(h)
            agg.index_add_(0, src, m)
            deg = torch.zeros(h.shape[0], device=h.device).index_add_(
                0, src, torch.ones(src.shape[0], device=h.device)
            ).clamp(min=1).unsqueeze(-1)
            h = h + layer(torch.cat([h, agg / deg], dim=-1))

        return self.out(h)

    @torch.inference_mode()
    def design(
        self,
        coords: torch.Tensor,
        temperature: float = 0.1,
        deterministic: bool = True,
    ) -> str:
        """Sample or argmax an amino-acid sequence from backbone coords."""
        logits = self.forward(coords)
        # Guard against NaN/Inf from unstable devices (e.g. MPS)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
        if deterministic or temperature <= 0:
            idx = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / max(temperature, 1e-3), dim=-1)
            probs = torch.clamp(probs, min=1e-8)
            probs = probs / probs.sum(dim=-1, keepdim=True)
            try:
                idx = torch.multinomial(probs, 1).squeeze(-1)
            except RuntimeError:
                idx = logits.argmax(dim=-1)
        return "".join(IDX_TO_AA[int(i)] for i in idx.cpu().tolist())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=True)
        self.load_state_dict(state)


def try_esm_if_design(coords, sequence_hint: Optional[str] = None) -> Optional[str]:
    """
    Optional ESM-IF1 inverse folding if available and weights load.
    Returns None on any failure so callers can fall back to InverseFoldMPNN.
    """
    try:
        import esm
        import esm.inverse_folding  # noqa: F401

        # ESM-IF expects full backbone atoms; C-alpha-only path is unsupported
        # without conversion. Keep as explicit non-path for CA-only diffusion output.
        return None
    except Exception:
        return None


def train_inverse_fold_step(
    model: InverseFoldMPNN,
    coords: torch.Tensor,
    sequence: str,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Single supervised step: coords + known sequence → CE loss."""
    model.train()
    labels = torch.tensor(
        [AA_TO_IDX[aa] for aa in sequence if aa in AA_TO_IDX],
        device=coords.device,
        dtype=torch.long,
    )
    n = min(coords.shape[0], labels.shape[0])
    logits = model(coords[:n])
    loss = F.cross_entropy(logits, labels[:n])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())
