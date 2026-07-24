"""PDB parsing and spatial graph construction for EGNN diffusion."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

# 15 Å cutoff per architecture spec
DEFAULT_CUTOFF = 15.0

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def zero_center_of_mass(coords: torch.Tensor) -> torch.Tensor:
    """Subtract center of mass so sum(x_i) = 0. Supports (N,3) or (B,N,3)."""
    if coords.dim() == 2:
        return coords - coords.mean(dim=0, keepdim=True)
    return coords - coords.mean(dim=1, keepdim=True)


def parse_pdb_ca(
    path: str | Path,
    chain: Optional[str] = None,
) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Extract C-alpha coordinates from a PDB file.

    Returns
    -------
    coords : (N, 3) float64
    residues : single-letter codes
    resseq : residue sequence numbers
    """
    coords: List[List[float]] = []
    residues: List[str] = []
    resseq: List[int] = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            ch = line[21].strip()
            if chain is not None and ch != chain:
                continue
            resname = line[17:20].strip()
            aa = AA3_TO_1.get(resname, "X")
            if aa == "X":
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                seq = int(line[22:26])
            except ValueError:
                continue
            coords.append([x, y, z])
            residues.append(aa)
            resseq.append(seq)

    if not coords:
        raise ValueError(f"No C-alpha atoms found in {path}")
    return np.asarray(coords, dtype=np.float64), residues, resseq


def build_edges(
    coords: torch.Tensor,
    cutoff: float = DEFAULT_CUTOFF,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build undirected edges between nodes within Euclidean cutoff.

    Parameters
    ----------
    coords : (N, 3)

    Returns
    -------
    edge_index : (2, E) long — source, target (both directions)
    edge_attr : (E, 1) float — squared distances
    """
    n = coords.shape[0]
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)  # (N, N, 3)
    dist2 = (diff ** 2).sum(dim=-1)  # (N, N)
    mask = (dist2 <= cutoff ** 2) & ~torch.eye(n, dtype=torch.bool, device=coords.device)
    src, dst = mask.nonzero(as_tuple=True)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = dist2[src, dst].unsqueeze(-1)
    return edge_index, edge_attr


def write_ca_pdb(
    path: str | Path,
    coords: np.ndarray,
    residues: Optional[List[str]] = None,
    chain: str = "A",
) -> Path:
    """Write C-alpha-only PDB for visualization / ProteinMPNN input."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    aa1_to_3 = {v: k for k, v in AA3_TO_1.items()}
    lines = []
    for i, xyz in enumerate(coords):
        aa1 = residues[i] if residues and i < len(residues) else "G"
        resname = aa1_to_3.get(aa1, "GLY")
        lines.append(
            f"ATOM  {i+1:5d}  CA  {resname} {chain}{i+1:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C  "
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_synthetic_stem_pocket(
    n_residues: int = 48,
    seed: int = 42,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build a synthetic HA-stem-like helical pocket for offline training/demo
    when a real PDB (e.g. 1RUY) is unavailable.
    """
    rng = np.random.default_rng(seed)
    # Helix A parameters (approx 3.6 residues/turn, 1.5 Å rise)
    t = np.arange(n_residues, dtype=np.float64)
    radius = 2.3
    x = radius * np.cos(2 * np.pi * t / 3.6)
    y = radius * np.sin(2 * np.pi * t / 3.6)
    z = 1.5 * t
    coords = np.stack([x, y, z], axis=-1)
    coords += rng.normal(0, 0.15, size=coords.shape)
    # Stem-like residue composition bias
    stem_bias = list("GLFGAIAGFIEGGWQGMVDGWYGYHHSNEQGSGYAADKESTQKAID")
    residues = [stem_bias[i % len(stem_bias)] for i in range(n_residues)]
    return coords.astype(np.float64), residues
