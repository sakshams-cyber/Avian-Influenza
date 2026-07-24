# Avian Influenza — H5N1 Binding Predictor

Computational pipeline for evaluating candidate molecule binding against **Influenza A (H5N1) Hemagglutinin (HA)**. This repository implements **Phase 2** of a larger discovery engine: the **Predictor GUI (Model 1)** — an ESM-2 transformer encoder with an MLP classification head, wrapped in a Gradio web interface.

> **Disclaimer:** This is a **research/computational tool only**. Predicted binding scores are not validated for therapeutic efficacy and do **not** constitute proof of antiviral activity or a cure.

## Architecture

```
Target HA Sequence ──► ESM-2 Encoder ──► Mean Pool ──► ┐
                                                        ├── Concat ──► MLP ──► P_bind
Candidate Sequence ──► ESM-2 Encoder ──► Mean Pool ──► ┘
```

| Component | Specification |
|-----------|---------------|
| Encoder | `esm2_t12_35M_UR50D` (D = 480), frozen |
| Pooling | Mean over sequence length |
| MLP Head | 960 → 256 → 64 → 1 (BatchNorm, ReLU, Dropout) |
| Output | Sigmoid probability ∈ [0, 1] |
| Verdict | HIGH ≥ 0.70 · MODERATE ≥ 0.40 · LOW < 0.40 |

## Quick Start

### 1. Install dependencies

Requires Python 3.9+ (on macOS with Homebrew Python issues, prefer `/usr/bin/python3`):

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the MLP head (optional but recommended)

Uses proxy labels from influenza HA stem motifs and non-HA negatives:

```bash
python scripts/train_mlp.py
```

Checkpoint saved to `checkpoints/binding_mlp.pt`.

### 3. Launch the GUI

```bash
python app.py
```

Open the local URL (default `http://127.0.0.1:7860`).

## Project Structure

```
avian-influenza/
├── app.py                      # Gradio GUI (Model 1)
├── requirements.txt
├── data/
│   ├── h5n1_ha_target.fasta    # H5N1 HA reference (A/Vietnam/1203/2004)
│   ├── reference/              # Source influenza sequence data
│   └── samples/                # Preset candidate examples
├── src/
│   ├── preprocessing/          # FASTA parsing, sequence sanitization
│   ├── models/                   # ESM-2 encoder + MLP predictor
│   └── metrics/                  # Net charge, hydrophobicity
├── scripts/
│   └── train_mlp.py              # MLP head fine-tuning
└── checkpoints/                  # Saved model weights
```

## Pipeline Roadmap

| Phase | Module | Status |
|-------|--------|--------|
| 1 | Data ingestion & preprocessing | ✅ Implemented |
| 2 | **Predictor GUI (Model 1)** | ✅ **This release** |
| 3 | EGNN diffusion generator (Model 2) | Planned |
| 4 | ProteinMPNN inverse folding | Planned |
| 5 | Closed-loop integration | Planned |

## Data Sources

Reference sequences derived from:

- NCBI influenza assemblies (`sequences.fasta`, `sequences.csv`)
- UniProt Influenza A proteome (`uniprotkb_Influenza_A_2026_07_22.fasta`)

Default H5N1 HA target: **A/Vietnam/1203/2004** hemagglutinin (UniProt `A0A076G8X7`).

## License

MIT — for research and educational use.
