"""Helpers to load closed-loop recommendations into the Model 1 GUI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def recommendations_dir(root: Path) -> Path:
    return Path(root) / "data" / "recommendations"


def load_recommendations(root: Path) -> Dict[str, Any]:
    path = recommendations_dir(root) / "candidates.json"
    if not path.exists():
        return {"candidates": [], "top_recommendations": [], "disclaimer": ""}
    return json.loads(path.read_text(encoding="utf-8"))


def load_recommended_sequences(root: Path, max_n: int = 5) -> List[str]:
    """Return top recommended sequences for Gradio preset buttons."""
    root = Path(root)
    data = load_recommendations(root)
    top = data.get("top_recommendations") or data.get("candidates") or []
    seqs = [c["sequence"] for c in top if c.get("sequence")]
    if seqs:
        return seqs[:max_n]

    # Fall back to recommended_*.fasta written by closed-loop script
    samples = root / "data" / "samples"
    out: List[str] = []
    for i in range(1, max_n + 1):
        f = samples / f"recommended_{i}.fasta"
        if not f.exists():
            continue
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seq = "".join(ln for ln in lines if not ln.startswith(">"))
        if seq:
            out.append(seq)
    return out


def recommendation_labels(root: Path, max_n: int = 5) -> List[str]:
    root = Path(root)
    data = load_recommendations(root)
    top = data.get("top_recommendations") or []
    labels = []
    for i, c in enumerate(top[:max_n]):
        labels.append(f"Rec#{i+1} P={c.get('p_bind', 0):.2f}")
    while len(labels) < max_n:
        labels.append(f"Rec#{len(labels)+1} (none)")
    return labels
