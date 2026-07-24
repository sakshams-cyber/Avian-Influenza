"""Physicochemical sequence metrics for the predictor GUI."""

from __future__ import annotations

# Kyte-Doolittle hydrophobicity scale (per-residue)
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Net charge at pH 7.4 (simplified Henderson-Hasselbalch approximation)
POSITIVE = frozenset("KRH")
NEGATIVE = frozenset("DE")


def compute_net_charge(sequence: str) -> float:
    """Estimate net charge at pH 7.4 from residue composition."""
    positive = sum(1 for aa in sequence if aa in POSITIVE)
    negative = sum(1 for aa in sequence if aa in NEGATIVE)
    return float(positive - negative)


def compute_hydrophobicity(sequence: str) -> float:
    """Mean Kyte-Doolittle hydrophobicity index."""
    if not sequence:
        return 0.0
    values = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in sequence]
    return sum(values) / len(values)


def compute_metrics(sequence: str) -> dict[str, float | int]:
    """Compute all physical metrics for display in the GUI."""
    return {
        "length": len(sequence),
        "net_charge": round(compute_net_charge(sequence), 2),
        "hydrophobicity": round(compute_hydrophobicity(sequence), 3),
    }
