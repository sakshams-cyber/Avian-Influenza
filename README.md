# Avian Influenza — H5N1 Computational Binding Pipeline

Closed-loop computational discovery pipeline targeting **Influenza A (H5N1) Hemagglutinin (HA)**.

> **Disclaimer:** Research/computational use only. Scores and generated candidates are **not** validated therapeutic efficacy and do **not** constitute proof of antiviral activity or a cure.

## Pipeline

```
Model 2: EGNN Diffusion  →  InverseFold (ProteinMPNN-style)  →  sequences
                                                                    │
                                                                    ▼
Model 1: Gradio GUI (ESM-2 + MLP)  ←  recommendations JSON/FASTA presets
```

There is **one GUI only** ([app.py](app.py)). Phases 3–5 run offline and write ranked candidates into `data/recommendations/` for the existing predictor to load.

## Quick Start

```bash
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Model 1 — binding predictor head
python scripts/train_mlp.py

# Model 2 — EGNN diffusion + inverse fold
python scripts/train_diffusion.py

# Closed loop — generate → score → rank → write recommendations
python scripts/run_closed_loop.py

# Existing Gradio predictor (loads Rec #1–#3 from recommendations)
python app.py
```

Open `http://127.0.0.1:7860`.

## Components

| Phase | Module | Entry point |
|-------|--------|-------------|
| 1–2 | FASTA prep + ESM-2/MLP GUI | `app.py`, `scripts/train_mlp.py` |
| 3 | SE(3) EGNN diffusion (CoM-zeroed) | `src/models/egnn_layer.py`, `diffusion.py` |
| 4 | ProteinMPNN-style inverse fold | `src/models/inverse_fold.py` |
| 5 | Closed loop → GUI recommendations | `scripts/run_closed_loop.py` |

### Model 1 (Judge)

| Spec | Value |
|------|-------|
| Encoder | `esm2_t12_35M_UR50D` (D=480), frozen |
| MLP | 960 → 256 → 64 → 1 (BatchNorm, Dropout, Sigmoid) |
| Verdict | HIGH ≥ 0.70 · MODERATE ≥ 0.40 · LOW < 0.40 |

### Model 2 (Creator)

- EGNN message passing with coordinate updates (SE(3)-style)
- Cosine diffusion schedule; **CoM subtraction every noise / denoise step**
- Conditioning on H5N1 stem pocket (synthetic helix or optional real PDB via `--pdb`)
- Inverse fold: graph MPNN over Cα → 20-class AA logits

### Recommendations consumed by GUI

After `run_closed_loop.py`:

- `data/recommendations/candidates.json` — full ranked list + disclaimer
- `data/recommendations/top_candidates.fasta`
- `data/samples/recommended_{1,2,3}.fasta` — Gradio **Rec #1–#3** buttons

## Project layout

```
avian-influenza/
├── app.py                          # Model 1 Gradio GUI only
├── scripts/
│   ├── train_mlp.py
│   ├── train_diffusion.py
│   └── run_closed_loop.py
├── src/
│   ├── preprocessing/              # FASTA + PDB graph (15 Å)
│   ├── models/                     # ESM-2, MLP, EGNN, diffusion, inverse fold
│   ├── metrics/
│   └── pipeline/                   # recommendation loaders for app.py
├── data/
│   ├── h5n1_ha_target.fasta
│   ├── structures/                 # pocket PDBs
│   ├── recommendations/            # closed-loop outputs
│   └── samples/
└── checkpoints/
```

## Optional: real pocket PDB

```bash
python scripts/train_diffusion.py --pdb /path/to/1RUY.pdb
python scripts/run_closed_loop.py --pdb /path/to/1RUY.pdb
```

## License

MIT — research and educational use.
