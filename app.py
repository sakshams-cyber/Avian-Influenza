"""Gradio GUI for H5N1 hemagglutinin binding prediction (Model 1)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics
from src.models import BindingPredictor, get_verdict
from src.preprocessing import clean_sequence, load_fasta_file, validate_sequence

DATA_DIR = ROOT / "data"

# H5N1 HA target: A/Vietnam/1203/2004 (UniProt A0A076G8X7)
DEFAULT_TARGET = load_fasta_file(DATA_DIR / "h5n1_ha_target.fasta")[1]

# Preset candidates
PRESET_HIGH = (
    "Stem-binding peptide motif (CR6261 epitope region analog): "
    "conserved HA stem helix A fragment with hydrophobic core."
)
PRESET_MODERATE = (
    "Partial HA stem overlap peptide with moderate conservation "
    "against H5N1 hemagglutinin."
)
PRESET_LOW = (
    "Unrelated viral polymerase fragment — expected poor HA stem binding."
)

CANDIDATE_HIGH = load_fasta_file(DATA_DIR / "samples" / "candidate_high.fasta")[1]
CANDIDATE_MODERATE = load_fasta_file(DATA_DIR / "samples" / "candidate_moderate.fasta")[1]
CANDIDATE_LOW = load_fasta_file(DATA_DIR / "samples" / "candidate_low.fasta")[1]

DISCLAIMER = (
    "**Research use only.** This tool provides *computational* binding probability "
    "estimates for candidate molecules against Influenza A (H5N1) hemagglutinin. "
    "Results are **not** validated for therapeutic efficacy and do **not** constitute "
    "proof of antiviral activity or a cure."
)

_predictor: Optional[BindingPredictor] = None


def get_predictor() -> BindingPredictor:
    global _predictor
    if _predictor is None:
        _predictor = BindingPredictor(checkpoint_dir=ROOT / "checkpoints")
    return _predictor


def analyze_candidate(target_raw: str, candidate_raw: str) -> tuple:
    """Main inference function for the Gradio interface."""
    target = clean_sequence(target_raw)
    candidate = clean_sequence(candidate_raw)

    for label, seq in [("Target", target), ("Candidate", candidate)]:
        valid, message = validate_sequence(seq)
        if not valid:
            return (
                gr.update(value=0),
                f"**Validation Error ({label})**  \n{message}",
                "",
                "",
            )

    try:
        probability = get_predictor().predict(target, candidate)
    except Exception as exc:
        return (
            gr.update(value=0),
            f"**Inference Error**  \n{exc}",
            "",
            "",
        )

    verdict, _ = get_verdict(probability)
    pct = round(probability * 100, 1)

    target_metrics = compute_metrics(target)
    candidate_metrics = compute_metrics(candidate)

    verdict_html = _verdict_banner(verdict, pct)

    metrics_md = f"""### Target Metrics
| Property | Value |
|----------|-------|
| Length | {target_metrics['length']} aa |
| Net Charge (pH 7.4) | {target_metrics['net_charge']:+.2f} |
| Hydrophobicity (Kyte-Doolittle) | {target_metrics['hydrophobicity']:.3f} |

### Candidate Metrics
| Property | Value |
|----------|-------|
| Length | {candidate_metrics['length']} aa |
| Net Charge (pH 7.4) | {candidate_metrics['net_charge']:+.2f} |
| Hydrophobicity (Kyte-Doolittle) | {candidate_metrics['hydrophobicity']:.3f} |
"""

    summary = (
        f"**Binding Probability:** {pct}%  \n"
        f"**Verdict:** {verdict}  \n\n"
        f"Thresholds: HIGH ≥ 70% · MODERATE ≥ 40% · LOW < 40%"
    )

    return (
        gr.update(value=pct),
        verdict_html,
        metrics_md,
        summary,
    )


def _verdict_banner(verdict: str, pct: float) -> str:
    colors = {
        "HIGH CANDIDATE": ("#0d7a3e", "#e8f5e9"),
        "MODERATE CANDIDATE": ("#b8860b", "#fff8e1"),
        "LOW CANDIDATE": ("#c0392b", "#fdecea"),
    }
    fg, bg = colors.get(verdict, ("#333", "#f5f5f5"))
    return f"""
<div style="
    background: {bg};
    border-left: 6px solid {fg};
    padding: 20px 24px;
    border-radius: 8px;
    margin: 8px 0;
">
    <div style="font-size: 13px; color: #666; text-transform: uppercase; letter-spacing: 1px;">
        Binding Verdict
    </div>
    <div style="font-size: 28px; font-weight: 700; color: {fg}; margin-top: 4px;">
        {verdict}
    </div>
    <div style="font-size: 16px; color: #444; margin-top: 8px;">
        P<sub>bind</sub> = {pct}%
    </div>
</div>
"""


def build_app() -> gr.Blocks:
    custom_css = """
    .main-title { text-align: center; margin-bottom: 0; }
    .subtitle { text-align: center; color: #666; margin-top: 0; }
    .disclaimer { background: #fff3cd; border: 1px solid #ffc107;
                  border-radius: 8px; padding: 12px 16px; font-size: 14px; }
    """

    with gr.Blocks(
        title="Avian Influenza — H5N1 Binding Predictor",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css,
    ) as app:
        gr.Markdown(
            "# Avian Influenza Binding Predictor\n"
            "### Model 1: ESM-2 Transformer + MLP Head",
            elem_classes=["main-title"],
        )
        gr.Markdown(
            "Predict whether a candidate sequence may bind to **Influenza A (H5N1) "
            "Hemagglutinin (HA)** using pretrained protein language model embeddings.",
            elem_classes=["subtitle"],
        )
        gr.Markdown(DISCLAIMER, elem_classes=["disclaimer"])

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Inputs")
                target_box = gr.Textbox(
                    label="Target Sequence (H5N1 HA)",
                    value=DEFAULT_TARGET,
                    lines=6,
                    max_lines=12,
                    placeholder="Enter target HA sequence (single-letter amino acid codes)...",
                )
                candidate_box = gr.Textbox(
                    label="Candidate Sequence",
                    value=CANDIDATE_HIGH,
                    lines=4,
                    max_lines=10,
                    placeholder="Enter candidate binding molecule sequence...",
                )

                gr.Markdown("**Load Preset Examples**")
                with gr.Row():
                    btn_high = gr.Button("High Candidate", variant="secondary", size="sm")
                    btn_mod = gr.Button("Moderate", variant="secondary", size="sm")
                    btn_low = gr.Button("Low Candidate", variant="secondary", size="sm")
                    btn_reset = gr.Button("Reset Target", variant="secondary", size="sm")

                analyze_btn = gr.Button("Analyze Candidate", variant="primary", size="lg")

            with gr.Column(scale=1):
                gr.Markdown("## Results")
                gauge = gr.Slider(
                    label="Binding Probability (%)",
                    minimum=0,
                    maximum=100,
                    value=0,
                    interactive=False,
                )
                verdict_display = gr.HTML()
                summary_box = gr.Markdown()
                metrics_box = gr.Markdown()

        gr.Markdown(
            "---\n"
            "**Architecture:** ESM-2 (`esm2_t12_35M_UR50D`, D=480) mean-pooled embeddings "
            "→ concatenation → MLP (256→64→1, BatchNorm, Dropout) → Sigmoid  \n"
            "**Pipeline stage:** Phase 2 — Predictor & GUI (Model 1 / The Judge)"
        )

        analyze_btn.click(
            fn=analyze_candidate,
            inputs=[target_box, candidate_box],
            outputs=[gauge, verdict_display, metrics_box, summary_box],
        )

        btn_high.click(lambda: CANDIDATE_HIGH, outputs=candidate_box)
        btn_mod.click(lambda: CANDIDATE_MODERATE, outputs=candidate_box)
        btn_low.click(lambda: CANDIDATE_LOW, outputs=candidate_box)
        btn_reset.click(lambda: DEFAULT_TARGET, outputs=target_box)

    return app


if __name__ == "__main__":
    demo = build_app()
    demo.launch()
