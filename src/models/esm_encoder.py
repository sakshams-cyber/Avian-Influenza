"""ESM-2 sequence encoder with mean-pooling."""

from __future__ import annotations

import torch
import torch.nn as nn


class ESM2Encoder(nn.Module):
    """Frozen ESM-2 encoder that produces mean-pooled sequence embeddings."""

    MODEL_NAME = "esm2_t12_35M_UR50D"
    EMBED_DIM = 480

    def __init__(self, device: torch.device | None = None):
        super().__init__()
        self.device = device or torch.device("cpu")
        import esm

        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(
            self.MODEL_NAME
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.batch_converter = self.alphabet.get_batch_converter()

    @torch.inference_mode()
    def encode(self, sequences: list[str]) -> torch.Tensor:
        """Encode sequences to mean-pooled embeddings of shape (batch, embed_dim)."""
        data = [(f"seq_{i}", seq) for i, seq in enumerate(sequences)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)

        results = self.model(tokens, repr_layers=[self.model.num_layers])
        token_embeddings = results["representations"][self.model.num_layers]

        # Mask padding and special tokens (indices 0 and 1 are cls/eos)
        mask = tokens != self.alphabet.padding_idx
        mask[:, 0] = False  # exclude cls
        mask = mask.unsqueeze(-1).float()

        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts

    @torch.inference_mode()
    def encode_single(self, sequence: str) -> torch.Tensor:
        """Encode a single sequence to shape (embed_dim,)."""
        return self.encode([sequence]).squeeze(0)
