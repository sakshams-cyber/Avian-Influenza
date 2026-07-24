"""Sequence sanitization and validation utilities."""

from __future__ import annotations

import re

CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA_PATTERN = re.compile(r"[^ACDEFGHIKLMNPQRSTVWY]")


def clean_sequence(raw: str) -> str:
    """Capitalize, strip whitespace, and remove non-canonical amino acids."""
    cleaned = raw.upper().strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = AA_PATTERN.sub("", cleaned)
    return cleaned


def validate_sequence(sequence: str) -> tuple[bool, str]:
    """Validate that a sequence contains only canonical amino acids."""
    if not sequence:
        return False, "Sequence is empty after cleaning."
    if len(sequence) < 5:
        return False, f"Sequence too short ({len(sequence)} aa). Minimum length is 5."
    if len(sequence) > 1024:
        return False, f"Sequence too long ({len(sequence)} aa). Maximum length is 1024."
    invalid = set(sequence) - CANONICAL_AA
    if invalid:
        return False, f"Invalid characters found: {', '.join(sorted(invalid))}"
    return True, ""
