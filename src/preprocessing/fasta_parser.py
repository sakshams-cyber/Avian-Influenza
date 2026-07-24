"""FASTA parsing utilities."""

from __future__ import annotations

from pathlib import Path


def parse_fasta_string(content: str) -> list[tuple[str, str]]:
    """Parse FASTA content from a string into (header, sequence) pairs."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(seq_parts)))
            header = line[1:].strip()
            seq_parts = []
        else:
            seq_parts.append(line)

    if header is not None:
        records.append((header, "".join(seq_parts)))

    return records


def parse_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Parse a FASTA file into (header, sequence) pairs."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_fasta_string(text)


def load_fasta_file(path: str | Path) -> tuple[str, str]:
    """Load the first record from a FASTA file."""
    records = parse_fasta(path)
    if not records:
        raise ValueError(f"No sequences found in {path}")
    return records[0]
