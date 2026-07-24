"""ESM-2 + MLP binding probability predictor."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .esm_encoder import ESM2Encoder

HIGH_THRESHOLD = 0.70
MODERATE_THRESHOLD = 0.40


def get_verdict(probability: float) -> tuple[str, str]:
    """Return categorical verdict and CSS color class for the GUI."""
    if probability >= HIGH_THRESHOLD:
        return "HIGH CANDIDATE", "high"
    if probability >= MODERATE_THRESHOLD:
        return "MODERATE CANDIDATE", "moderate"
    return "LOW CANDIDATE", "low"


class BindingPredictorMLP(nn.Module):
    """
    MLP classification head per architecture spec:
    Linear(2D->256) -> BN -> ReLU -> Dropout(0.3)
    Linear(256->64)  -> BN -> ReLU -> Dropout(0.2)
    Linear(64->1)    -> Sigmoid
    """

    def __init__(self, embed_dim: int = ESM2Encoder.EMBED_DIM):
        super().__init__()
        input_dim = embed_dim * 2
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, target_embed: torch.Tensor, candidate_embed: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([target_embed, candidate_embed], dim=-1)
        return self.network(combined).squeeze(-1)


class BindingPredictor:
    """End-to-end binding predictor combining ESM-2 encoder and MLP head."""

    CHECKPOINT_NAME = "binding_mlp.pt"

    def __init__(
        self,
        device: torch.device | None = None,
        checkpoint_dir: str | Path | None = None,
    ):
        self.device = device or self._default_device()
        self.encoder = ESM2Encoder(device=self.device)
        self.mlp = BindingPredictorMLP(embed_dim=ESM2Encoder.EMBED_DIM).to(self.device)
        self.mlp.eval()

        checkpoint_dir = Path(checkpoint_dir or Path(__file__).resolve().parents[2] / "checkpoints")
        checkpoint_path = checkpoint_dir / self.CHECKPOINT_NAME
        if checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.mlp.load_state_dict(state)
        else:
            self._initialize_mlp_weights()

    @staticmethod
    def _default_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _initialize_mlp_weights(self) -> None:
        """Xavier initialization for untrained MLP head."""
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @torch.inference_mode()
    def predict(self, target_sequence: str, candidate_sequence: str) -> float:
        """Return binding probability P_bind in [0, 1]."""
        target_embed = self.encoder.encode([target_sequence])
        candidate_embed = self.encoder.encode([candidate_sequence])
        score = self.mlp(target_embed, candidate_embed)
        return float(score.item())

    def save_checkpoint(self, checkpoint_dir: str | Path) -> Path:
        """Persist MLP head weights."""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / self.CHECKPOINT_NAME
        torch.save(self.mlp.state_dict(), path)
        return path
