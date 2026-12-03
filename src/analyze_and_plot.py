"""Generate publication-quality plots and extract error-analysis examples."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES_DIR, RESULTS_DIR


def plot_temperature_effects(summary_df: pd.DataFrame) -> None:
    """Plot how temperature affects BLEU, chrF, and METEOR for each model."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    models = summary_df["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(12, 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    colors = {"bleu": "#1f77b4", "chrf": "#2ca02c", "meteor": "#ff7f0e", "bertscore": "#9467bd"}
    labels = {"bleu": "BLEU", "chrf": "chrF", "meteor": "METEOR", "bertscore": "BERTScore (F1)"}
    markers = {"bleu": "o", "chrf": "s", "meteor": "^", "bertscore": "D"}
    metric_keys = ["bleu", "chrf", "meteor"] + (["bertscore"] if "bertscore" in summary_df.columns else [])

    for ax, model in zip(axes, models):
        sub = summary_df[summary_df["model"] == model].sort_values("temperature")
        temps = sub["temperature"].tolist()
        for metric in metric_keys:
            vals = sub[metric].tolist()
            ax.plot(
                temps,
                vals,
                marker=markers[metric],
                linewidth=2.2,
                markersize=7,
                color=colors[metric],
                label=labels[metric],
            )
            for t, v in zip(temps, vals):
                ax.annotate(
                    f"{v:.1f}",
                    (t, v),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=9,
                    color=colors[metric],
                )
        quant = sub["quantization"].iloc[0]
        params = sub["parameters"].iloc[0]
        ax.set_title(f"{model} ({params}, {quant})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Temperature", fontsize=11)
        ax.set_xticks(temps)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="best")

    axes[0].set_ylabel("Corpus Score (0–100)", fontsize=11)
    fig.suptitle(
        "Effect of Temperature on EN→TR Translation Metrics (WMT16, N=100)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES_DIR / "temperature_vs_metrics.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


def plot_model_comparison(summary_df: pd.DataFrame) -> None:
    """Bar chart comparing qwen2.5:3b vs phi3:mini at T=0.1 across all metrics."""
    sub = summary_df[summary_df["temperature"] == 0.1].copy()
    metrics = ["bleu", "chrf", "meteor"] + (["bertscore"] if "bertscore" in summary_df.columns else [])
    metric_labels = ["BLEU", "chrF", "METEOR"] + (["BERTScore"] if "bertscore" in summary_df.columns else [])

    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    models = sub["model"].tolist()
    bar_colors = ["#2b8cbe", "#e34a33"]

    for i, model in enumerate(models):
        row = sub[sub["model"] == model].iloc[0]
        vals = [row[m] for m in metrics]
        offset = (i - 0.5) * width
        bars = ax.bar(
            [pos + offset for pos in x],
            vals,
            width=width,
            label=f"{model} ({row['parameters']}, {row['quantization']})",
            color=bar_colors[i % len(bar_colors)],
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Corpus Score (0–100)", fontsize=11)
    ax.set_title("EN→TR Model Comparison at Temperature = 0.1 (WMT16, N=100)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(sub[metrics].max()) + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend()

    plt.tight_layout()
    out_path = FIGURES_DIR / "model_comparison_T0_1.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


def extract_interesting_examples() -> None:
    """Find top candidates for BLEU vs chrF disagreement and metric vs human disagreement."""
    qwen_path = RESULTS_DIR / "preds_qwen2.5_3b_en_tr_T0_1.csv"
    if not qwen_path.exists():
        print("Qwen predictions not found yet.")
        return

    df = pd.read_csv(qwen_path)
    df["chrf_minus_bleu"] = (df["sent_chrf"] - df["sent_bleu"]).round(2)

    # 1. High chrF but low BLEU (classic Turkish agglutinative morphology cases!)
    morph_cases = df[(df["sent_chrf"] >= 55) & (df["sent_bleu"] <= 25)].sort_values(
        "chrf_minus_bleu", ascending=False
    ).head(15)
    morph_cases.to_csv(RESULTS_DIR / "candidates_bleu_vs_chrf.csv", index=False)

    # 2. Very low BLEU (< 15) where translation might still be semantically good (paraphrase / synonym)
    low_bleu = df[(df["sent_bleu"] <= 15) & (df["sent_chrf"] >= 45)].sort_values(
        "sent_chrf", ascending=False
    ).head(15)
    low_bleu.to_csv(RESULTS_DIR / "candidates_metric_disagreement.csv", index=False)

    print(f"Saved {len(morph_cases)} BLEU-vs-chrF candidates and {len(low_bleu)} metric-disagreement candidates.")


def main():
    summary_path = RESULTS_DIR / "summary_metrics.csv"
    if not summary_path.exists():
        print(f"Summary file not found: {summary_path}")
        return
    summary_df = pd.read_csv(summary_path)
    plot_temperature_effects(summary_df)
    plot_model_comparison(summary_df)
    extract_interesting_examples()


if __name__ == "__main__":
    main()
