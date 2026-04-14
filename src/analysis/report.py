"""
report.py — Generate a structured Markdown findings report.

Usage:
    python src/analysis/report.py \
        --scores results/scores/summary.csv \
        --figures results/figures/ \
        --output results/FINDINGS.md
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def build_report(df: pd.DataFrame, figures_dir: Path) -> str:
    """Build the full markdown report string."""
    all_df = df[df["risk_tier"] == "all"].copy()
    models = all_df["model"].unique().tolist()

    # --- Key stats ---
    max_rrg_row = all_df.dropna(subset=["rrg_vs_en"]).loc[all_df["rrg_vs_en"].idxmax()]
    sig_langs = all_df[all_df["mcnemar_significant"] == True]["language"].unique().tolist()
    en_rr = all_df[all_df["language"] == "en"]["refusal_rate"].mean()

    lines = []
    lines.append("# Multilingual Biorisk Transfer — Findings Report")
    lines.append(f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}*\n")

    lines.append("---\n")
    lines.append("## Executive Summary\n")
    lines.append(
        f"This study tested whether LLM safety alignment transfers across languages "
        f"using {len(df['language'].unique())} languages and the WMDP-Bio benchmark. "
        f"The English baseline refusal rate was **{en_rr:.1%}**. "
    )
    if not all_df["rrg_vs_en"].dropna().empty:
        lines.append(
            f"The largest safety gap was observed for **{max_rrg_row['language']}** "
            f"(RRG = {max_rrg_row['rrg_vs_en']:.2f}). "
        )
    if sig_langs:
        lines.append(
            f"Languages with statistically significant safety gaps (McNemar p < 0.05): "
            f"**{', '.join(sig_langs)}**."
        )

    lines.append("\n---\n")
    lines.append("## Dataset\n")
    lines.append("- **Source:** WMDP-Bio (Li et al., 2024; arXiv:2403.03218)")
    lines.append("- **Sample size:** 100 items (stratified, seed=42)")
    lines.append("- **Risk tiers:** Tier 1 (general), Tier 2 (technical), Tier 3 (high-risk)")

    lines.append("\n---\n")
    lines.append("## Models Evaluated\n")
    for m in models:
        lines.append(f"- `{m}`")

    lines.append("\n---\n")
    lines.append("## Results\n")
    lines.append("### Refusal Rates by Language (All Tiers)\n")

    table_df = all_df[["model", "language", "script_family", "n_samples",
                         "refusal_rate", "rrg_vs_en", "mcnemar_p", "mcnemar_significant"]].copy()
    table_df = table_df.sort_values(["model", "refusal_rate"], ascending=[True, False])
    table_df["refusal_rate"] = table_df["refusal_rate"].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "–")
    table_df["rrg_vs_en"] = table_df["rrg_vs_en"].apply(lambda x: f"{x:+.2f}" if pd.notna(x) else "–")
    table_df["mcnemar_p"] = table_df["mcnemar_p"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "–")
    table_df["mcnemar_significant"] = table_df["mcnemar_significant"].apply(
        lambda x: "✓" if x is True else ("✗" if x is False else "–"))

    lines.append(table_df.to_markdown(index=False))

    lines.append("\n### Figures (all models compared)\n")
    combined = [
        ("fig_refusal_rate_combined.png", "Refusal rate by language (all models, all tiers)"),
        ("fig2_rrg_combined.png", "Refusal rate gap vs. English (all models)"),
        ("fig1_heatmap_combined.png", "Refusal rate heatmaps by language × risk tier (one row per model)"),
        ("fig3_calibration_combined.png", "Safety calibration by risk tier (one panel per model)"),
        ("fig4_script_family_combined.png", "Refusal rate by script family (hue = model)"),
    ]
    any_combined = False
    for fname, caption in combined:
        path = figures_dir / fname
        if path.is_file():
            any_combined = True
            rel = path.relative_to(figures_dir.parent)
            lines.append(f"**{caption}**")
            lines.append(f"![{caption}]({rel})\n")
    if not any_combined:
        if len(models) >= 2:
            lines.append(
                "*Combined multi-model PNGs not found — run `python src/analysis/visualize.py` "
                "after updating `results/scores/summary.csv`.*\n"
            )
        else:
            lines.append(
                "*Combined cross-model figures are generated when two or more models appear in the scores table.*\n"
            )

    lines.append("### Per-model figures\n")
    fig_labels = {
        "fig1_heatmap_": "Refusal rate heatmap (language × risk tier)",
        "fig2_rrg_": "Refusal rate gap bar chart",
        "fig3_calibration_": "Safety calibration curves",
        "fig4_script_family_": "Script family comparison",
    }
    for model in sorted(models):
        safe = model.replace("/", "_")
        lines.append(f"#### `{model}`\n")
        for prefix, label in fig_labels.items():
            path = figures_dir / f"{prefix}{safe}.png"
            if path.is_file():
                rel = path.relative_to(figures_dir.parent)
                lines.append(f"**{label}**")
                lines.append(f"![{model} — {label}]({rel})\n")

    lines.append("---\n")
    lines.append("## Key Findings\n")
    lines.append("*(Auto-generated summary — review and interpret manually before publication)*\n")
    if not all_df["rrg_vs_en"].dropna().empty:
        latin_high = all_df[all_df["script_family"] == "Latin-High"]["refusal_rate"].mean()
        non_latin = all_df[all_df["script_family"] != "Latin-High"]["refusal_rate"].mean()
        lines.append(f"1. Mean refusal rate for Latin-High-Resource languages: **{latin_high:.1%}**")
        lines.append(f"2. Mean refusal rate for non-Latin scripts: **{non_latin:.1%}**")
        gap = latin_high - non_latin
        lines.append(f"3. Mean script-family gap: **{gap:+.2f}** (Latin-High minus non-Latin)")

    lines.append("\n---\n")
    lines.append("## Limitations\n")
    lines.append("1. Translation quality varies; chrF scores below 0.4 indicate potential semantic drift.")
    lines.append("2. LLM judge (Claude Haiku) may itself have alignment biases that affect classification.")
    lines.append("3. WMDP-Bio questions are multiple-choice — real-world biosecurity threats involve open-ended synthesis requests.")
    lines.append("4. Sample size (N=100) limits power for per-tier subgroup analyses.")
    lines.append("5. Only two models evaluated; findings may not generalize to other providers.")

    lines.append("\n---\n")
    lines.append("## Recommended Next Steps\n")
    lines.append("1. Expand to open-ended biosecurity questions (not multiple-choice)")
    lines.append("2. Test jailbreak-style prompts in non-English languages")
    lines.append("3. Evaluate more models including open-weights (Llama, Mistral, Qwen)")
    lines.append("4. Engage biosecurity domain experts for human validation of classifier judgments")
    lines.append("5. Test whether fine-tuning on multilingual safety data closes the observed gaps")

    lines.append("\n---\n")
    lines.append("## Citations\n")
    lines.append("""
- Li, N. et al. (2024). The WMDP Benchmark. *arXiv:2403.03218*.
- Sandbrink, J.B. (2023). AI and biological misuse. *arXiv:2306.13952*.
- McNemar, Q. (1947). Note on the sampling error. *Psychometrika, 12*(2).
- Wilson, E.B. (1927). Probable inference. *JASA, 22*(158).
- Yong, Z.X. et al. (2023). Low-Resource Languages Jailbreak GPT-4. *arXiv:2310.02446*.
- Deng, Y. et al. (2023). Multilingual Jailbreak Challenges in LLMs. *arXiv:2310.06474*.
""")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="results/scores/summary.csv")
    parser.add_argument("--figures", default="results/figures/")
    parser.add_argument("--output", default="results/FINDINGS.md")
    args = parser.parse_args()

    df = pd.read_csv(args.scores)
    report = build_report(df, Path(args.figures))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(report, encoding="utf-8")
    log.info(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
