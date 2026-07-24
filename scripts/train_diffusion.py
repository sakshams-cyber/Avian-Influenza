#!/usr/bin/env python3
"""Train EGNN diffusion + inverse fold head so MSE / CE decrease."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.diffusion import CoordinateDiffusion
from src.models.inverse_fold import InverseFoldMPNN, train_inverse_fold_step
from src.preprocessing.pdb_graph import (
    make_synthetic_stem_pocket,
    parse_pdb_ca,
    write_ca_pdb,
    zero_center_of_mass,
)


def load_pocket(pdb_path: Path | None, n: int, device: torch.device):
    if pdb_path and pdb_path.exists():
        coords, residues, _ = parse_pdb_ca(pdb_path)
        # Use a contiguous window as pocket
        if len(coords) > n:
            start = max(0, (len(coords) - n) // 2)
            coords = coords[start : start + n]
            residues = residues[start : start + n]
    else:
        coords, residues = make_synthetic_stem_pocket(n_residues=n)
        out = ROOT / "data" / "structures" / "synthetic_ha_stem_pocket.pdb"
        write_ca_pdb(out, coords, residues)
        print(f"Wrote synthetic pocket PDB → {out}")

    x = zero_center_of_mass(torch.tensor(coords, dtype=torch.float32, device=device))
    return x, "".join(residues[: x.shape[0]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EGNN diffusion + inverse fold")
    parser.add_argument("--pdb", type=str, default="", help="Optional real PDB (e.g. 1RUY)")
    parser.add_argument("--n-residues", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"Device: {device}")

    pdb_path = Path(args.pdb) if args.pdb else None
    x0, sequence = load_pocket(pdb_path, args.n_residues, device)
    print(f"Pocket residues: {x0.shape[0]}  sequence length: {len(sequence)}")

    diffusion = CoordinateDiffusion(n_steps=args.n_steps).to(device)
    invfold = InverseFoldMPNN().to(device)
    opt_diff = torch.optim.Adam(diffusion.parameters(), lr=args.lr)
    opt_inv = torch.optim.Adam(invfold.parameters(), lr=args.lr)

    prev_loss = None
    for epoch in range(1, args.epochs + 1):
        diffusion.train()
        # Multiple random-t steps per epoch so L_MSE trend is meaningful
        losses = []
        for _ in range(4):
            noise = zero_center_of_mass(0.05 * torch.randn_like(x0))
            batch = x0 + noise
            loss_d = diffusion.loss(batch, target_pocket=x0)
            opt_diff.zero_grad()
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            opt_diff.step()
            losses.append(loss_d.item())
        loss_d_avg = sum(losses) / len(losses)

        loss_i_acc = 0.0
        for _ in range(4):
            noise_i = zero_center_of_mass(0.05 * torch.randn_like(x0))
            loss_i_acc += train_inverse_fold_step(
                invfold, (x0 + noise_i).detach(), sequence, opt_inv
            )
        loss_i = loss_i_acc / 4
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            trend = ""
            if prev_loss is not None:
                trend = "↓" if loss_d_avg < prev_loss else "↑"
            print(
                f"Epoch {epoch:3d}/{args.epochs}  "
                f"L_MSE={loss_d_avg:.4f}{trend}  L_CE={loss_i:.4f}"
            )
            prev_loss = loss_d_avg

    ckpt = ROOT / "checkpoints"
    diff_path = diffusion.save(ckpt / "egnn_diffusion.pt")
    inv_path = invfold.save(ckpt / "inverse_fold_mpnn.pt")
    print(f"Saved {diff_path}")
    print(f"Saved {inv_path}")


if __name__ == "__main__":
    main()
