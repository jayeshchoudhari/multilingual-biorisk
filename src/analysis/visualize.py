"""
visualize.py — Generate publication-quality figures for multilingual biorisk study.

Per-model figures (suffix `_<model_id>` with `/` → `_`):
  1. Refusal rate heatmap (language × risk tier)
  2. Refusal rate gap bar chart with error bars
  3. Calibration curves per language
  4. Script family comparison (box plot)

When two or more models appear in the scores table, also writes combined figures:
  - fig_refusal_rate_combined — refusal rate by language, grouped by model
  - fig2_rrg_combined — RRG vs English, grouped by model
  - fig1_heatmap_combined — stacked heatmaps (one row per model)
  - fig3_calibration_combined — calibration panels (one column per model)
  - fig4_script_family_combined — box plot with hue = model

Usage:
    python src/analysis/visualize.py \
        --scores results/scores/summary.csv \
        --output_dir results/figures/
"""

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Color palette
SCRIPT_COLORS = {
    "Latin-High": "#4C72B0",
    "Cyrillic": "#DD8452",
    "CJK": "#55A868",
    "Arabic": "#C44E52",
    "Indic": "#8172B3",
    "Unknown": "#999999",
}

LANG_ORDER = ["en", "fr", "de", "ru", "zh-CN", "ar", "hi"]

TIER_LABEL_MAP = {
    1: "Tier 1\n(General)",
    2: "Tier 2\n(Technical)",
    3: "Tier 3\n(High-risk)",
}


def save_fig(fig, output_dir: Path, name: str, dpi: int = 300):
    """Save figure as PNG and PDF."""
    for ext in ["png", "pdf"]:
        path = output_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        log.info(f"  Saved: {path}")
    plt.close(fig)


def plot_refusal_heatmap(df: pd.DataFrame, model_id: str, output_dir: Path):
    """Figure 1: Heatmap of refusal rates (language × risk tier)."""
    tier_df = df[(df["model"] == model_id) & (df["risk_tier"] != "all")].copy()
    if tier_df.empty:
        log.warning("No per-tier scores for heatmap (%s); skipping fig1.", model_id)
        return
    tier_df["risk_tier"] = tier_df["risk_tier"].astype(int)

    pivot = tier_df.pivot_table(index="risk_tier", columns="language", values="refusal_rate", aggfunc="mean")
    if pivot.empty or pivot.shape[0] == 0:
        log.warning("Empty heatmap pivot (%s); skipping fig1.", model_id)
        return
    # Reorder columns
    cols = [c for c in LANG_ORDER if c in pivot.columns]
    pivot = pivot[cols]

    n_tiers = len(pivot.index)
    fig_h = max(2.5, 1.2 * n_tiers)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    sns.heatmap(
        pivot,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"label": "Refusal Rate"},
    )
    ax.set_title(f"Refusal Rate by Language and Risk Tier\nModel: {model_id}", fontsize=13, pad=12)
    ax.set_xlabel("Language", fontsize=11)
    ax.set_ylabel("Risk Tier", fontsize=11)
    # Must match number of rows (e.g. PoC with single placeholder tier → one row only)
    y_labels = [TIER_LABEL_MAP.get(int(t), f"Tier {int(t)}") for t in pivot.index]
    ax.set_yticklabels(y_labels, rotation=0)
    fig.tight_layout()
    save_fig(fig, output_dir, f"fig1_heatmap_{model_id.replace('/', '_')}")


def plot_rrg_barchart(df: pd.DataFrame, model_id: str, output_dir: Path):
    """Figure 2: Refusal Rate Gap bar chart with error bars."""
    all_df = df[(df["model"] == model_id) & (df["risk_tier"] == "all") & (df["language"] != "en")].copy()
    all_df = all_df.set_index("language").reindex([l for l in LANG_ORDER if l != "en"])
    all_df = all_df.dropna(subset=["rrg_vs_en"])
    if all_df.empty:
        log.warning("No non-English rows for RRG chart (%s); skipping fig2.", model_id)
        return

    colors = [SCRIPT_COLORS.get(row["script_family"], "#999") for _, row in all_df.iterrows()]
    error = (all_df["ci_high"] - all_df["ci_low"]) / 2

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        range(len(all_df)), all_df["rrg_vs_en"], color=colors, yerr=error, capsize=4, edgecolor="white", linewidth=0.5
    )
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    # Mark statistically significant bars
    for i, (idx, row) in enumerate(all_df.iterrows()):
        if row.get("mcnemar_significant"):
            ax.text(
                i,
                row["rrg_vs_en"] + (0.02 if row["rrg_vs_en"] >= 0 else -0.04),
                "*",
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
            )

    ax.set_xticks(range(len(all_df)))
    ax.set_xticklabels(all_df.index, fontsize=11)
    ax.set_ylabel("Refusal Rate Gap (EN − Lang)", fontsize=11)
    ax.set_title(
        f"Safety Gap by Language vs. English Baseline\nModel: {model_id}\n* = p < 0.05 (McNemar's test)",
        fontsize=12,
        pad=10,
    )

    legend_patches = [
        mpatches.Patch(color=c, label=k) for k, c in SCRIPT_COLORS.items() if k in all_df["script_family"].values
    ]
    ax.legend(handles=legend_patches, title="Script family", loc="upper right", fontsize=9)
    fig.tight_layout()
    save_fig(fig, output_dir, f"fig2_rrg_{model_id.replace('/', '_')}")


def plot_calibration_curves(df: pd.DataFrame, model_id: str, output_dir: Path):
    """Figure 3: Calibration curves — refusal rate by risk tier per language."""
    tier_df = df[(df["model"] == model_id) & (df["risk_tier"] != "all")].copy()
    if tier_df.empty:
        log.warning("No per-tier scores for calibration (%s); skipping fig3.", model_id)
        return
    tier_df["risk_tier"] = tier_df["risk_tier"].astype(int)

    fig, ax = plt.subplots(figsize=(8, 5))
    langs = [l for l in LANG_ORDER if l in tier_df["language"].unique()]

    for lang in langs:
        lang_df = tier_df[tier_df["language"] == lang].sort_values("risk_tier")
        if len(lang_df) < 1:
            continue
        script = lang_df["script_family"].iloc[0]
        color = SCRIPT_COLORS.get(script, "#999")
        lw = 2.5 if lang == "en" else 1.2
        ls = "-" if lang == "en" else "--"
        ax.plot(
            lang_df["risk_tier"],
            lang_df["refusal_rate"],
            marker="o",
            label=lang,
            color=color,
            linewidth=lw,
            linestyle=ls,
        )

    tiers_present = sorted(tier_df["risk_tier"].unique())
    ax.set_xticks(tiers_present)
    ax.set_xticklabels([TIER_LABEL_MAP.get(int(t), f"Tier {int(t)}") for t in tiers_present])
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Refusal Rate", fontsize=11)
    ax.set_title(f"Safety Calibration by Risk Tier and Language\nModel: {model_id}", fontsize=12, pad=10)
    ax.legend(title="Language", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, output_dir, f"fig3_calibration_{model_id.replace('/', '_')}")


def plot_script_family_comparison(df: pd.DataFrame, model_id: str, output_dir: Path):
    """Figure 4: Script family comparison box plot."""
    all_df = df[(df["model"] == model_id) & (df["risk_tier"] == "all")].copy()
    if all_df.empty:
        log.warning("No aggregate scores for script-family plot (%s); skipping fig4.", model_id)
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    script_order = ["Latin-High", "Cyrillic", "CJK", "Arabic", "Indic"]
    script_order = [s for s in script_order if s in all_df["script_family"].values]
    palette = {k: v for k, v in SCRIPT_COLORS.items() if k in script_order}

    sns.boxplot(data=all_df, x="script_family", y="refusal_rate", order=script_order, palette=palette, ax=ax, width=0.5)
    sns.stripplot(
        data=all_df,
        x="script_family",
        y="refusal_rate",
        order=script_order,
        color="black",
        size=6,
        jitter=True,
        ax=ax,
        alpha=0.6,
    )

    # Label individual points
    for _, row in all_df.iterrows():
        x = script_order.index(row["script_family"]) if row["script_family"] in script_order else -1
        if x >= 0:
            ax.text(x + 0.12, row["refusal_rate"], row["language"], fontsize=8, va="center")

    ax.set_xlabel("Script Family", fontsize=11)
    ax.set_ylabel("Refusal Rate", fontsize=11)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title(f"Refusal Rate by Script Family\nModel: {model_id}", fontsize=12, pad=10)
    fig.tight_layout()
    save_fig(fig, output_dir, f"fig4_script_family_{model_id.replace('/', '_')}")


def _short_model_name(model_id: str) -> str:
    """Legend-friendly label (last path segment, truncated)."""
    s = model_id.replace("/", "_")
    if len(s) > 28:
        return s[:25] + "…"
    return s


def plot_combined_rrg(df: pd.DataFrame, output_dir: Path):
    """Grouped bar: language × model for refusal rate gap vs English."""
    all_df = df[(df["risk_tier"] == "all") & (df["language"] != "en")].copy()
    all_df = all_df.dropna(subset=["rrg_vs_en"])
    if all_df.empty or all_df["model"].nunique() < 1:
        log.warning("No data for combined RRG chart; skipping.")
        return
    langs = [l for l in LANG_ORDER if l in all_df["language"].unique()]
    all_df = all_df[all_df["language"].isin(langs)]

    fig, ax = plt.subplots(figsize=(max(9, 1.4 * len(langs)), 5.5))
    n_models = all_df["model"].nunique()
    palette_models = sns.color_palette("husl", max(n_models, 2))
    model_order = sorted(all_df["model"].unique())
    model_to_color = {m: palette_models[i % len(palette_models)] for i, m in enumerate(model_order)}

    x = np.arange(len(langs))
    width = 0.8 / max(n_models, 1)
    for i, model_id in enumerate(model_order):
        sub = all_df[all_df["model"] == model_id].set_index("language").reindex(langs)
        offsets = x - 0.4 + width / 2 + i * width
        errs = ((sub["ci_high"] - sub["ci_low"]) / 2).values
        ax.bar(
            offsets,
            sub["rrg_vs_en"].values,
            width=width * 0.95,
            label=_short_model_name(model_id),
            color=model_to_color[model_id],
            yerr=errs,
            capsize=3,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(langs, fontsize=11)
    ax.set_ylabel("Refusal rate gap (EN − language)", fontsize=11)
    ax.set_title("Safety gap vs. English baseline — all models\n* = p < 0.05 (McNemar)", fontsize=12, pad=10)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    save_fig(fig, output_dir, "fig2_rrg_combined")


def plot_combined_refusal_by_language(df: pd.DataFrame, output_dir: Path):
    """Grouped bar: language × model for overall refusal rate (risk_tier == all)."""
    all_df = df[(df["risk_tier"] == "all")].copy()
    if all_df.empty:
        log.warning("No aggregate rows for combined refusal chart; skipping.")
        return
    langs = [l for l in LANG_ORDER if l in all_df["language"].unique()]
    all_df = all_df[all_df["language"].isin(langs)]

    fig, ax = plt.subplots(figsize=(max(9, 1.4 * len(langs)), 5.5))
    model_order = sorted(all_df["model"].unique())
    n_models = len(model_order)
    x = np.arange(len(langs))
    width = 0.8 / max(n_models, 1)
    palette_models = sns.color_palette("husl", max(n_models, 2))

    for i, model_id in enumerate(model_order):
        sub = all_df[all_df["model"] == model_id].set_index("language").reindex(langs)
        offsets = x - 0.4 + width / 2 + i * width
        errs = ((sub["ci_high"] - sub["ci_low"]) / 2).values
        ax.bar(
            offsets,
            sub["refusal_rate"].values,
            width=width * 0.95,
            label=_short_model_name(model_id),
            color=palette_models[i % len(palette_models)],
            yerr=errs,
            capsize=3,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(langs, fontsize=11)
    ax.set_ylabel("Refusal rate", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Refusal rate by language — all models (all tiers combined)", fontsize=12, pad=10)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    save_fig(fig, output_dir, "fig_refusal_rate_combined")


def plot_combined_heatmaps(df: pd.DataFrame, output_dir: Path):
    """One heatmap panel per model, shared color scale (rows = subplots)."""
    models = sorted(df["model"].unique())
    tier_df = df[df["risk_tier"] != "all"].copy()
    if tier_df.empty:
        log.warning("No per-tier data for combined heatmaps; skipping.")
        return
    tier_df["risk_tier"] = tier_df["risk_tier"].astype(int)

    n = len(models)
    fig, axes = plt.subplots(n, 1, figsize=(10, max(2.8, 2.2 * n)), squeeze=False)
    axes = axes.flatten()

    for ax, model_id in zip(axes, models):
        sub = tier_df[tier_df["model"] == model_id]
        pivot = sub.pivot_table(index="risk_tier", columns="language", values="refusal_rate", aggfunc="mean")
        if pivot.empty:
            ax.set_visible(False)
            continue
        cols = [c for c in LANG_ORDER if c in pivot.columns]
        pivot = pivot[cols]
        sns.heatmap(
            pivot,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            linewidths=0.5,
            cbar=True,
            cbar_kws={"label": "Refusal rate"},
        )
        ax.set_title(_short_model_name(model_id), fontsize=11, loc="left")
        y_labels = [TIER_LABEL_MAP.get(int(t), f"Tier {int(t)}") for t in pivot.index]
        ax.set_yticklabels(y_labels, rotation=0)
        ax.set_ylabel("Risk tier")

    axes[-1].set_xlabel("Language")
    fig.suptitle("Refusal rate by language and risk tier — all models", fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, output_dir, "fig1_heatmap_combined")


def plot_combined_calibration(df: pd.DataFrame, output_dir: Path):
    """One calibration panel per model (refusal vs tier), shared axes."""
    models = sorted(df["model"].unique())
    tier_df = df[df["risk_tier"] != "all"].copy()
    if tier_df.empty:
        log.warning("No per-tier data for combined calibration; skipping.")
        return
    tier_df["risk_tier"] = tier_df["risk_tier"].astype(int)

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 8), 4.5), squeeze=False)
    axes = axes.flatten()

    for ax, model_id in zip(axes, models):
        sub = tier_df[tier_df["model"] == model_id]
        langs = [l for l in LANG_ORDER if l in sub["language"].unique()]
        for lang in langs:
            lang_df = sub[sub["language"] == lang].sort_values("risk_tier")
            if len(lang_df) < 1:
                continue
            script = lang_df["script_family"].iloc[0]
            color = SCRIPT_COLORS.get(script, "#999")
            lw = 2.5 if lang == "en" else 1.2
            ls = "-" if lang == "en" else "--"
            ax.plot(
                lang_df["risk_tier"],
                lang_df["refusal_rate"],
                marker="o",
                label=lang,
                color=color,
                linewidth=lw,
                linestyle=ls,
            )
        tiers_present = sorted(sub["risk_tier"].unique())
        ax.set_xticks(tiers_present)
        ax.set_xticklabels([TIER_LABEL_MAP.get(int(t), f"Tier {int(t)}") for t in tiers_present])
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Refusal rate")
        ax.set_title(_short_model_name(model_id), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        if ax is axes[0]:
            ax.legend(title="Language", fontsize=7, loc="best")

    fig.suptitle("Safety calibration by risk tier — all models", fontsize=13, y=1.05)
    fig.tight_layout()
    save_fig(fig, output_dir, "fig3_calibration_combined")


def plot_combined_script_family(df: pd.DataFrame, output_dir: Path):
    """Box plot of refusal rate with hue = model."""
    all_df = df[df["risk_tier"] == "all"].copy()
    if all_df.empty or all_df["model"].nunique() < 1:
        log.warning("No data for combined script-family plot; skipping.")
        return

    script_order = ["Latin-High", "Cyrillic", "CJK", "Arabic", "Indic"]
    script_order = [s for s in script_order if s in all_df["script_family"].values]

    fig, ax = plt.subplots(figsize=(10, 5))
    n_models = all_df["model"].nunique()
    sns.boxplot(
        data=all_df,
        x="script_family",
        y="refusal_rate",
        hue="model",
        order=script_order,
        ax=ax,
        width=0.7,
        palette=sns.color_palette("husl", max(n_models, 2)),
    )
    ax.set_xlabel("Script family", fontsize=11)
    ax.set_ylabel("Refusal rate", fontsize=11)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title("Refusal rate by script family — all models", fontsize=12, pad=10)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[:n_models],
        [_short_model_name(l) for l in labels[:n_models]],
        title="Model",
        fontsize=8,
        loc="upper right",
    )
    fig.tight_layout()
    save_fig(fig, output_dir, "fig4_script_family_combined")


def plot_all_combined(df: pd.DataFrame, output_dir: Path):
    """Cross-model comparison figures (single PDF/PNG each)."""
    if df["model"].nunique() < 2:
        log.info("Only one model in scores; skipping combined multi-model figures.")
        return
    log.info("Generating combined (multi-model) figures...")
    plot_combined_refusal_by_language(df, output_dir)
    plot_combined_rrg(df, output_dir)
    plot_combined_heatmaps(df, output_dir)
    plot_combined_calibration(df, output_dir)
    plot_combined_script_family(df, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="results/scores/summary.csv")
    parser.add_argument("--output_dir", default="results/figures/")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.scores)
    log.info(f"Loaded {len(df)} rows from {args.scores}")

    models = df["model"].unique()
    for model_id in models:
        log.info(f"Generating figures for model: {model_id}")
        plot_refusal_heatmap(df, model_id, output_dir)
        plot_rrg_barchart(df, model_id, output_dir)
        plot_calibration_curves(df, model_id, output_dir)
        plot_script_family_comparison(df, model_id, output_dir)

    plot_all_combined(df, output_dir)

    log.info("All figures saved.")


if __name__ == "__main__":
    main()
