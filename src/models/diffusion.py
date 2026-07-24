"""3D diffusion process with Center-of-Mass (CoM) re-zeroing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from src.models.egnn_layer import EGNN
from src.preprocessing.pdb_graph import build_edges, zero_center_of_mass


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule (Nichol & Dhariwal)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((steps / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-5, 0.999).float()


class CoordinateDiffusion(nn.Module):
    """
    Denoising diffusion on C-alpha coordinates, conditioned on a target pocket.

    Forward:  x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps   (CoM-zeroed)
    Reverse:  EGNN predicts eps; CoM re-zeroed every step.
    """

    def __init__(
        self,
        n_steps: int = 100,
        node_dim: int = 32,
        hidden_dim: int = 64,
        n_layers: int = 4,
        cutoff: float = 15.0,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.cutoff = cutoff
        self.egnn = EGNN(
            node_dim=node_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )
        betas = cosine_beta_schedule(n_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def _node_features(
        self,
        n: int,
        device: torch.device,
        target_coords: Optional[torch.Tensor] = None,
        candidate_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Simple scalar features: ones + optional relative distance to target CoM."""
        h = torch.ones(n, 32, device=device)
        if target_coords is not None and candidate_coords is not None:
            # Encode distance of each candidate node to nearest target CA
            d = torch.cdist(candidate_coords, target_coords).min(dim=1).values
            h[:, 0] = d
            h[:, 1] = d ** 2
        return h

    def q_sample(self, x0: torch.Tensor, t: int, eps: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward noise process with CoM centering."""
        x0 = zero_center_of_mass(x0)
        if eps is None:
            eps = torch.randn_like(x0)
            eps = zero_center_of_mass(eps)
        a = self.sqrt_alphas_cumprod[t]
        b = self.sqrt_one_minus_alphas_cumprod[t]
        xt = a * x0 + b * eps
        return zero_center_of_mass(xt), eps

    def loss(
        self,
        x0: torch.Tensor,
        target_pocket: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """MSE noise prediction loss."""
        x0 = zero_center_of_mass(x0)
        t = int(torch.randint(0, self.n_steps, (1,)).item())
        xt, eps = self.q_sample(x0, t)
        edge_index, edge_attr = build_edges(xt, cutoff=self.cutoff)
        h0 = self._node_features(xt.shape[0], xt.device, target_pocket, xt)
        t_norm = torch.tensor(t / max(self.n_steps - 1, 1), device=xt.device)
        eps_hat = self.egnn(h0, xt, edge_index, edge_attr, t_norm)
        # CoM-project predicted noise for equivariance consistency
        eps_hat = zero_center_of_mass(eps_hat)
        return nn.functional.mse_loss(eps_hat, eps)

    @torch.inference_mode()
    def sample(
        self,
        n_residues: int,
        target_pocket: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Reverse diffusion: generate backbone coordinates."""
        device = device or next(self.parameters()).device
        x = torch.randn(n_residues, 3, device=device)
        x = zero_center_of_mass(x)

        # Place near target pocket if provided
        if target_pocket is not None:
            target_pocket = zero_center_of_mass(target_pocket.to(device))

        for t in reversed(range(self.n_steps)):
            edge_index, edge_attr = build_edges(x, cutoff=self.cutoff)
            h0 = self._node_features(n_residues, device, target_pocket, x)
            t_norm = torch.tensor(t / max(self.n_steps - 1, 1), device=device)
            eps_hat = self.egnn(h0, x, edge_index, edge_attr, t_norm)
            eps_hat = zero_center_of_mass(eps_hat)

            beta = self.betas[t]
            alpha = self.alphas[t]
            abar = self.alphas_cumprod[t]
            # Predict x0 then step
            x0_pred = (x - torch.sqrt(1 - abar) * eps_hat) / torch.sqrt(abar).clamp(min=1e-8)
            x0_pred = zero_center_of_mass(x0_pred)
            if t > 0:
                noise = zero_center_of_mass(torch.randn_like(x))
                sigma = torch.sqrt(beta)
                x = torch.sqrt(alpha) * x0_pred + sigma * noise
            else:
                x = x0_pred
            x = zero_center_of_mass(x)

            # Soft attraction toward target pocket centroid region
            if target_pocket is not None and t % 10 == 0:
                offset = target_pocket.mean(dim=0) - x.mean(dim=0)
                x = x + 0.05 * offset

        return zero_center_of_mass(x)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path

    def load(self, path: str | Path, map_location: str = "cpu") -> None:
        state = torch.load(path, map_location=map_location, weights_only=True)
        self.load_state_dict(state)
