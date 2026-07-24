#!/usr/bin/env python3
"""Train the MLP binding head on proxy influenza sequence pairs."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.binding_predictor import BindingPredictor, BindingPredictorMLP
from src.models.esm_encoder import ESM2Encoder
from src.preprocessing import clean_sequence, parse_fasta


class BindingPairDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str, float]], encoder: ESM2Encoder):
        self.pairs = pairs
        self.encoder = encoder
        self._cache: dict[str, torch.Tensor] = {}

    def _embed(self, seq: str) -> torch.Tensor:
        if seq not in self._cache:
            self._cache[seq] = self.encoder.encode_single(seq)
        return self._cache[seq]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target, candidate, label = self.pairs[idx]
        return self._embed(target), self._embed(candidate), torch.tensor(label, dtype=torch.float32)


def load_ha_sequences(fasta_path: Path) -> list[str]:
    """Extract hemagglutinin sequences from a multi-record FASTA file."""
    records = parse_fasta(fasta_path)
    ha_seqs = []
    for header, seq in records:
        if "hemagglutinin" in header.lower() or " HA " in header.upper():
            cleaned = clean_sequence(seq)
            if len(cleaned) >= 100:
                ha_seqs.append(cleaned)
    return ha_seqs


def load_all_sequences(fasta_path: Path) -> dict[str, list[str]]:
    """Group sequences by protein type from FASTA headers."""
    records = parse_fasta(fasta_path)
    groups: dict[str, list[str]] = {}
    for header, seq in records:
        cleaned = clean_sequence(seq)
        if len(cleaned) < 20:
            continue
        # Extract protein name from header like "|hemagglutinin ["
        protein = "unknown"
        if "|" in header:
            part = header.split("|", 1)[1]
            protein = part.split("[")[0].strip().lower()
        groups.setdefault(protein, []).append(cleaned)
    return groups


def build_training_pairs(
    target_seq: str,
    ha_seqs: list[str],
    non_ha_seqs: list[str],
    stem_motif: str,
) -> list[tuple[str, str, float]]:
    """Construct proxy-labeled training pairs for MLP fine-tuning."""
    pairs: list[tuple[str, str, float]] = []
    target = target_seq

    # High-confidence positives: stem motif and HA stem sub-fragments
    pairs.append((target, stem_motif, 0.92))
    for i in range(0, len(target) - 80, 40):
        fragment = target[i : i + 80]
        pairs.append((target, fragment, 0.85))

    # Moderate positives: other H5N1/H1N1 HA sequences (cross-strain conservation)
    for ha in ha_seqs[:30]:
        if ha != target:
            sim_region = ha[200:280] if len(ha) > 280 else ha[:80]
            pairs.append((target, sim_region, 0.65))
            pairs.append((target, ha, 0.55))

    # Hard negatives: unrelated viral proteins
    for seq in non_ha_seqs[:40]:
        pairs.append((target, seq[:min(len(seq), 200)], 0.08))
        pairs.append((target, seq[-min(len(seq), 150) :], 0.12))

    # Random peptide negatives
    rng = random.Random(42)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    for _ in range(20):
        random_pep = "".join(rng.choices(aa, k=rng.randint(30, 100)))
        pairs.append((target, random_pep, 0.05))

    return pairs


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")

    print(f"Using device: {device}")

    target_path = ROOT / "data" / "h5n1_ha_target.fasta"
    target_records = parse_fasta(target_path)
    target_seq = clean_sequence(target_records[0][1])

    stem_motif = clean_sequence(
        "GLFGAIAGFIEGGWQGMVDGWYGYHHSNEQGSGYAADKESTQKAIDGVTNKVNSIIDKMNTQFEAVGREFNNLERRIENLNKK"
    )

    sequences_fasta = Path(args.sequences_fasta)
    if sequences_fasta.exists():
        groups = load_all_sequences(sequences_fasta)
        ha_seqs = groups.get("hemagglutinin", [])
        non_ha = []
        for name, seqs in groups.items():
            if name != "hemagglutinin":
                non_ha.extend(seqs)
    else:
        ha_seqs = []
        non_ha = []

    pairs = build_training_pairs(target_seq, ha_seqs, non_ha, stem_motif)
    print(f"Training pairs: {len(pairs)}")

    encoder = ESM2Encoder(device=device)
    dataset = BindingPairDataset(pairs, encoder)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    mlp = BindingPredictorMLP().to(device)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    mlp.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for target_emb, cand_emb, labels in loader:
            target_emb = target_emb.to(device)
            cand_emb = cand_emb.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            preds = mlp(target_emb, cand_emb)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}/{args.epochs} — loss: {avg_loss:.4f}")

    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    path = checkpoint_dir / BindingPredictor.CHECKPOINT_NAME
    torch.save(mlp.state_dict(), path)
    print(f"Saved checkpoint to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MLP binding head")
    parser.add_argument(
        "--sequences-fasta",
        default=str(ROOT / "data" / "reference" / "sequences.fasta"),
        help="Path to influenza sequences FASTA for proxy training",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
