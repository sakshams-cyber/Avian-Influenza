#!/usr/bin/env python3
"""
Closed-loop candidate generation (Phases 3–5):

  EGNN diffusion → ProteinMPNN-style inverse fold → BindingPredictor score
  → rank → write recommendations for the existing Model 1 Gradio GUI.

No new GUI — outputs feed data/recommendations/ consumed by app.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.binding_predictor import BindingPredictor, get_verdict
from src.models.diffusion import CoordinateDiffusion
from src.models.inverse_fold import InverseFoldMPNN
from src.preprocessing import clean_sequence, load_fasta_file
from src.preprocessing.pdb_graph import (
    make_synthetic_stem_pocket,
    parse_pdb_ca,
    write_ca_pdb,
    zero_center_of_mass,
)

DISCLAIMER = (
    "Research/computational use only. Scores are not validated therapeutic "
    "efficacy and do not constitute proof of antiviral activity or a cure."
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_target_pocket(pdb: str, n: int, device: torch.device) -> torch.Tensor:
    path = Path(pdb) if pdb else ROOT / "data" / "structures" / "synthetic_ha_stem_pocket.pdb"
    if path.exists():
        coords, residues, _ = parse_pdb_ca(path)
        if len(coords) > n:
            start = max(0, (len(coords) - n) // 2)
            coords = coords[start : start + n]
    else:
        coords, residues = make_synthetic_stem_pocket(n)
        write_ca_pdb(path, coords, residues)
    return zero_center_of_mass(torch.tensor(coords, dtype=torch.float32, device=device))


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop H5N1 candidate generation")
    parser.add_argument("--n-candidates", type=int, default=8)
    parser.add_argument("--n-residues", type=int, default=48)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--pdb", type=str, default="", help="Optional pocket PDB")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "data" / "recommendations"),
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print(DISCLAIMER)

    target_seq = clean_sequence(load_fasta_file(ROOT / "data" / "h5n1_ha_target.fasta")[1])
    pocket = load_target_pocket(args.pdb, args.n_residues, device)

    diffusion = CoordinateDiffusion(n_steps=args.n_steps).to(device)
    invfold = InverseFoldMPNN().to(device)
    diff_ckpt = ROOT / "checkpoints" / "egnn_diffusion.pt"
    inv_ckpt = ROOT / "checkpoints" / "inverse_fold_mpnn.pt"
    if diff_ckpt.exists():
        diffusion.load(diff_ckpt, map_location=str(device))
        print(f"Loaded {diff_ckpt}")
    else:
        print("WARNING: no EGNN checkpoint — using randomly initialized weights")
    if inv_ckpt.exists():
        invfold.load(inv_ckpt, map_location=str(device))
        print(f"Loaded {inv_ckpt}")
    else:
        print("WARNING: no inverse-fold checkpoint — using randomly initialized weights")

    diffusion.eval()
    invfold.eval()

    print("Loading BindingPredictor (Model 1)...")
    predictor = BindingPredictor(checkpoint_dir=ROOT / "checkpoints")

    results: List[Dict[str, Any]] = []
    struct_dir = Path(args.out_dir) / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_candidates):
        print(f"Generating candidate {i + 1}/{args.n_candidates}...")
        coords = diffusion.sample(args.n_residues, target_pocket=pocket, device=device)
        # Always sample with temperature for diversity (argmax collapses early in training)
        seq = invfold.design(coords, deterministic=False, temperature=0.8)
        seq = clean_sequence(seq)
        if len(seq) < 5:
            continue
        score = predictor.predict(target_seq, seq)
        verdict, _ = get_verdict(score)
        pdb_path = write_ca_pdb(
            struct_dir / f"candidate_{i + 1:02d}.pdb",
            coords.detach().cpu().numpy(),
            list(seq),
        )
        results.append(
            {
                "id": f"gen_{i + 1:02d}",
                "sequence": seq,
                "p_bind": round(score, 4),
                "verdict": verdict,
                "length": len(seq),
                "pdb": str(pdb_path.relative_to(ROOT)),
            }
        )
        print(f"  {results[-1]['id']}: P_bind={score:.3f} ({verdict})")

    results.sort(key=lambda r: r["p_bind"], reverse=True)
    top = results[: args.top_k]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER,
        "target": "H5N1 HA A/Vietnam/1203/2004",
        "pipeline": "EGNN diffusion → InverseFoldMPNN → BindingPredictor",
        "n_generated": len(results),
        "candidates": results,
        "top_recommendations": top,
    }
    json_path = out_dir / "candidates.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fasta_lines = []
    for r in top:
        fasta_lines.append(
            f">{r['id']}|P_bind={r['p_bind']}|{r['verdict']} computational recommendation"
        )
        fasta_lines.append(r["sequence"])
    fasta_path = out_dir / "top_candidates.fasta"
    fasta_path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    # Individual sample files for GUI presets
    for rank, r in enumerate(top[:3], start=1):
        sample = ROOT / "data" / "samples" / f"recommended_{rank}.fasta"
        sample.write_text(
            f">{r['id']} ranked#{rank} P_bind={r['p_bind']} {r['verdict']}\n"
            f"{r['sequence']}\n",
            encoding="utf-8",
        )

    print(f"\nWrote {json_path}")
    print(f"Wrote {fasta_path}")
    print("Top recommendations:")
    for r in top:
        print(f"  {r['id']}: {r['p_bind']:.3f}  {r['verdict']}")


if __name__ == "__main__":
    main()
