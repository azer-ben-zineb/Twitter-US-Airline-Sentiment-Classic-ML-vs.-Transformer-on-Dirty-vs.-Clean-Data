"""
Compare all 4 experiments (LogReg vs. DistilBERT x Dirty vs. Clean).

Generates:
- 03_comparison/comparison_table.csv
- 03_comparison/comparison_table.md (master table, dirty->clean deltas,
  model-vs-model tables, data-leakage check, and error analysis)
- 03_comparison/charts/:
  - accuracy_comparison.png
  - macro_f1_comparison.png
  - per_class_f1_comparison.png
  - specificity_comparison.png
  - recall_comparison.png
  - training_time_and_gpu_memory.png
  - confusion_matrices_2x2.png
"""

from __future__ import annotations

# --- Block 1: Imports, headless Matplotlib config, and experiment registry ---
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics_utils import LABELS

# Canonical ordering of the 4 experiments across tables and 2x2 plots.
EXPERIMENTS = [
    ("LogReg (Dirty)", "Logistic Regression", "Dirty", PROJECT_ROOT / "01_dirty_pipeline" / "results" / "logreg"),
    ("DistilBERT (Dirty)", "DistilBERT", "Dirty", PROJECT_ROOT / "01_dirty_pipeline" / "results" / "distilbert"),
    ("LogReg (Clean)", "Logistic Regression", "Clean", PROJECT_ROOT / "02_clean_pipeline" / "results" / "logreg"),
    ("DistilBERT (Clean)", "DistilBERT", "Clean", PROJECT_ROOT / "02_clean_pipeline" / "results" / "distilbert"),
]

COMPARISON_DIR = PROJECT_ROOT / "03_comparison"
CHARTS_DIR = COMPARISON_DIR / "charts"


# --- Block 2: Load metrics.json files and flatten into master comparison DataFrame ---
def load_experiment_metrics() -> list[dict[str, Any]]:
    """Load metrics.json from each of the 4 result directories."""
    records = []
    for label, model_short, data_ver, res_dir in EXPERIMENTS:
        metrics_path = res_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Missing metrics file: {metrics_path}. Run all 4 experiments before comparing."
            )
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["display_label"] = label
        data["model_short"] = model_short
        data["data_short"] = data_ver
        data["results_dir"] = str(res_dir)
        records.append(data)
    return records


def build_master_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten nested JSON metrics & hardware metadata into one tabular DataFrame."""
    rows = []
    for r in records:
        hw = r.get("hardware", {})
        pc = r["per_class"]
        rows.append(
            {
                "experiment": r["display_label"],
                "model": r["model_short"],
                "data_version": r["data_short"],
                "accuracy": r["accuracy"],
                "balanced_accuracy": r["balanced_accuracy"],
                "macro_f1": r["macro_f1"],
                "weighted_f1": r["weighted_f1"],
                "mcc": r["mcc"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_specificity": r["macro_specificity"],
                "f1_negative": pc["negative"]["f1"],
                "f1_neutral": pc["neutral"]["f1"],
                "f1_positive": pc["positive"]["f1"],
                "recall_negative": pc["negative"]["recall"],
                "recall_neutral": pc["neutral"]["recall"],
                "recall_positive": pc["positive"]["recall"],
                "spec_negative": pc["negative"]["specificity"],
                "spec_neutral": pc["neutral"]["specificity"],
                "spec_positive": pc["positive"]["specificity"],
                "device": hw.get("device"),
                "gpu_name": hw.get("gpu_name") or "N/A (CPU)",
                "gpu_vram_gb": hw.get("gpu_vram_gb"),
                "cuda_version": hw.get("cuda_version") or "N/A",
                "fp16": hw.get("fp16"),
                "batch_size_used": hw.get("batch_size_used"),
                "peak_gpu_memory_mb": hw.get("peak_gpu_memory_mb") or 0.0,
                "train_time_sec": r["train_time_sec"],
                "inference_time_sec": r["inference_time_sec"],
            }
        )
    return pd.DataFrame(rows)


# --- Block 3: Comparison chart generators (bars, time/VRAM, 2x2 confusion grid) ---
def plot_grouped_metric(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot a 2x2 grouped bar chart (Model x Data Version) for one overall metric."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    sns.barplot(
        data=df,
        x="model",
        y=metric_col,
        hue="data_version",
        palette=["#d95f02", "#1b9e77"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, min(1.08, df[metric_col].max() + 0.12))
    ax.legend(title="Data Version")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(df: pd.DataFrame, output_path: Path) -> None:
    """Grouped bar chart of per-class F1 across all 4 experiments."""
    melted = df.melt(
        id_vars=["experiment"],
        value_vars=["f1_negative", "f1_neutral", "f1_positive"],
        var_name="class",
        value_name="f1",
    )
    melted["class"] = melted["class"].str.replace("f1_", "").str.capitalize()

    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=150)
    sns.barplot(data=melted, x="class", y="f1", hue="experiment", palette="Set2", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    ax.set_title("Per-Class F1-Score Across All 4 Experiments", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Sentiment Class", fontsize=11)
    ax.set_ylabel("F1-Score", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(title="Experiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_time_and_memory(df: pd.DataFrame, output_path: Path) -> None:
    """Side-by-side chart: Training Time (CPU LogReg vs GPU DistilBERT) & Peak GPU Memory."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    # Left panel: wall-clock training time colored by compute device (CPU vs CUDA).
    sns.barplot(
        data=df,
        x="experiment",
        y="train_time_sec",
        hue="device",
        dodge=False,
        palette={"cpu": "#7570b3", "cuda": "#e7298a"},
        ax=axes[0],
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2fs", padding=3, fontsize=9)
    axes[0].set_title("Training Time (CPU LogReg vs. GPU DistilBERT)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Seconds", fontsize=10)
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: peak CUDA VRAM allocated during DistilBERT runs.
    gpu_df = df[df["device"] == "cuda"]
    sns.barplot(
        data=gpu_df,
        x="experiment",
        y="peak_gpu_memory_mb",
        hue="data_version",
        dodge=False,
        palette=["#d95f02", "#1b9e77"],
        ax=axes[1],
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.0f MB", padding=3, fontsize=9)
    axes[1].set_title("Peak GPU Memory Allocated (DistilBERT on CUDA)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Peak Memory (MB)", fontsize=10)
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_grid(records: list[dict[str, Any]], output_path: Path) -> None:
    """Plot a 2x2 grid of row-normalized confusion matrices for all 4 experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=150)
    axes_flat = axes.ravel()

    for idx, rec in enumerate(records):
        ax = axes_flat[idx]
        cm = np.array(rec["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

        # Combine raw sample counts and row-normalized percentages inside each cell label.
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{int(cm[r, c])}\n({cm_norm[r, c]:.1%})"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=LABELS,
            yticklabels=LABELS,
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            square=True,
            ax=ax,
        )
        ax.set_title(
            f"{rec['display_label']}\nAcc={rec['accuracy']:.4f} | MacroF1={rec['macro_f1']:.4f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.suptitle("Side-by-Side Confusion Matrices (Counts & Row %)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# --- Block 4: Delta tables, data-leakage check, and error-analysis extraction ---
def compute_dirty_to_clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute absolute and relative % metric changes from Dirty -> Clean per model."""
    metrics_cols = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "mcc",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
    ]
    rows = []
    for model in ["Logistic Regression", "DistilBERT"]:
        dirty_row = df[(df["model"] == model) & (df["data_version"] == "Dirty")].iloc[0]
        clean_row = df[(df["model"] == model) & (df["data_version"] == "Clean")].iloc[0]
        for m in metrics_cols:
            d_val = float(dirty_row[m])
            c_val = float(clean_row[m])
            abs_diff = c_val - d_val
            rel_pct = (abs_diff / d_val * 100.0) if d_val != 0 else 0.0
            rows.append(
                {
                    "model": model,
                    "metric": m,
                    "dirty": round(d_val, 4),
                    "clean": round(c_val, 4),
                    "abs_change": f"{abs_diff:+.4f}",
                    "rel_change_pct": f"{rel_pct:+.2f}%",
                }
            )
    return pd.DataFrame(rows)


def compute_model_vs_model_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute DistilBERT minus Logistic Regression metric gaps for each data version."""
    metrics_cols = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "mcc",
        "macro_precision",
        "macro_recall",
        "macro_specificity",
    ]
    rows = []
    for data_ver in ["Dirty", "Clean"]:
        lr_row = df[(df["model"] == "Logistic Regression") & (df["data_version"] == data_ver)].iloc[0]
        db_row = df[(df["model"] == "DistilBERT") & (df["data_version"] == data_ver)].iloc[0]
        for m in metrics_cols:
            lr_val = float(lr_row[m])
            db_val = float(db_row[m])
            diff = db_val - lr_val
            rows.append(
                {
                    "data_version": data_ver,
                    "metric": m,
                    "logreg": round(lr_val, 4),
                    "distilbert": round(db_val, 4),
                    "distilbert_minus_logreg": f"{diff:+.4f}",
                }
            )
    return pd.DataFrame(rows)


def check_data_leakage() -> dict[str, int]:
    """Count exact and near-duplicate text overlaps between dirty_train and dirty_test."""
    dirty_train_path = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_train.csv"
    dirty_test_path = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_test.csv"
    train_df = pd.read_csv(dirty_train_path)
    test_df = pd.read_csv(dirty_test_path)

    train_exact = set(train_df["text"].fillna("").astype(str))
    test_texts = test_df["text"].fillna("").astype(str)
    exact_overlap_rows = int(test_texts.isin(train_exact).sum())

    # Normalize text (strip URLs, @mentions, punctuation) to detect near-duplicates too.
    def norm_text(s: str) -> str:
        s = re.sub(r"https?://\S+", "", s.lower())
        s = re.sub(r"@\w+", "", s)
        s = re.sub(r"[^a-z0-9\s]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    train_norm = set(train_df["text"].fillna("").astype(str).apply(norm_text)) - {""}
    test_norm = test_texts.apply(norm_text)
    near_overlap_rows = int(test_norm.isin(train_norm).sum())

    return {
        "n_test_rows": len(test_df),
        "exact_train_test_overlap_rows": exact_overlap_rows,
        "near_duplicate_train_test_overlap_rows": near_overlap_rows,
    }


def _score_interestingness(text: str) -> int:
    """Prioritize examples containing negation, sarcasm indicators, or punctuation cues."""
    t = text.lower()
    score = 0
    for kw in ["not", "n't", "never", "no ", "thanks", "great", "love", "awesome", "wonderful", "!"]:
        if kw in t:
            score += 1
    if '"' in text or "?" in text or "..." in text:
        score += 1
    return score


def run_error_analysis(data_label: str, lr_pred_csv: Path, db_pred_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find 10 tweets where LogReg failed & DistilBERT succeeded, and 10 vice versa."""
    lr = pd.read_csv(lr_pred_csv)
    db = pd.read_csv(db_pred_csv)
    merged = lr[["row_id", "text", "true_label", "pred_label", "correct"]].merge(
        db[["row_id", "pred_label", "correct"]],
        on="row_id",
        suffixes=("_logreg", "_distilbert"),
    )
    merged["interest_score"] = merged["text"].fillna("").astype(str).apply(_score_interestingness)

    lr_wrong_db_right = (
        merged[(~merged["correct_logreg"]) & (merged["correct_distilbert"])]
        .sort_values(["interest_score", "row_id"], ascending=[False, True])
        .head(10)
        .copy()
    )
    db_wrong_lr_right = (
        merged[(merged["correct_logreg"]) & (~merged["correct_distilbert"])]
        .sort_values(["interest_score", "row_id"], ascending=[False, True])
        .head(10)
        .copy()
    )
    return lr_wrong_db_right, db_wrong_lr_right


def df_to_markdown_safe(df: pd.DataFrame) -> str:
    """Format a DataFrame as a clean GitHub markdown table without requiring tabulate."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in headers:
            v = row[col]
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v).replace("\n", " ").replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# --- Block 5: Main comparison orchestrator ---
def main() -> None:
    """Generate comparison CSV, markdown report, and all 7 comparison charts."""
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    records = load_experiment_metrics()
    master_df = build_master_dataframe(records)
    master_df.to_csv(COMPARISON_DIR / "comparison_table.csv", index=False)

    # Generate all grouped bar charts, time/memory plot, and 2x2 confusion matrix grid.
    plot_grouped_metric(
        master_df, "accuracy", "Test Accuracy: Model vs. Data Version", "Accuracy",
        CHARTS_DIR / "accuracy_comparison.png",
    )
    plot_grouped_metric(
        master_df, "macro_f1", "Macro F1-Score: Model vs. Data Version", "Macro F1",
        CHARTS_DIR / "macro_f1_comparison.png",
    )
    plot_grouped_metric(
        master_df, "macro_specificity", "Macro Specificity: Model vs. Data Version", "Macro Specificity",
        CHARTS_DIR / "specificity_comparison.png",
    )
    plot_grouped_metric(
        master_df, "macro_recall", "Macro Recall (Balanced Accuracy): Model vs. Data Version", "Macro Recall",
        CHARTS_DIR / "recall_comparison.png",
    )
    plot_per_class_f1(master_df, CHARTS_DIR / "per_class_f1_comparison.png")
    plot_time_and_memory(master_df, CHARTS_DIR / "training_time_and_gpu_memory.png")
    plot_confusion_matrices_grid(records, CHARTS_DIR / "confusion_matrices_2x2.png")

    d2c_df = compute_dirty_to_clean_table(master_df)
    mvm_df = compute_model_vs_model_table(master_df)
    leakage = check_data_leakage()

    lr_wrong_clean, db_wrong_clean = run_error_analysis(
        "Clean",
        PROJECT_ROOT / "02_clean_pipeline" / "results" / "logreg" / "predictions.csv",
        PROJECT_ROOT / "02_clean_pipeline" / "results" / "distilbert" / "predictions.csv",
    )

    # Assemble structured Markdown summary report.
    md_sections = [
        "# Experiment Comparison Report",
        "",
        "## 1. Master Comparison Table (All 4 Experiments)",
        df_to_markdown_safe(
            master_df[
                [
                    "experiment",
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "weighted_f1",
                    "mcc",
                    "macro_precision",
                    "macro_recall",
                    "macro_specificity",
                    "device",
                    "gpu_name",
                    "fp16",
                    "batch_size_used",
                    "peak_gpu_memory_mb",
                    "train_time_sec",
                    "inference_time_sec",
                ]
            ]
        ),
        "",
        "## 2. Per-Class F1, Recall, and Specificity",
        df_to_markdown_safe(
            master_df[
                [
                    "experiment",
                    "f1_negative",
                    "f1_neutral",
                    "f1_positive",
                    "recall_negative",
                    "recall_neutral",
                    "recall_positive",
                    "spec_negative",
                    "spec_neutral",
                    "spec_positive",
                ]
            ]
        ),
        "",
        "## 3. Dirty-to-Clean Improvement Table",
        df_to_markdown_safe(d2c_df),
        "",
        "## 4. Logistic Regression vs. DistilBERT (Per Data Version)",
        df_to_markdown_safe(mvm_df),
        "",
        "## 5. Data-Leakage Check (Dirty Train vs. Dirty Test)",
        f"- Total test tweets: **{leakage['n_test_rows']}**",
        f"- Exact text overlap between `dirty_train` and `dirty_test`: **{leakage['exact_train_test_overlap_rows']}** test tweets",
        f"- Near-duplicate (normalized text) overlap between `dirty_train` and `dirty_test`: **{leakage['near_duplicate_train_test_overlap_rows']}** test tweets",
        "- Why this matters: Because duplicates were left untouched in the dirty pipeline, tweets that appear identically (or nearly identically after removing `@mentions`/URLs) in both train and test allow models to memorize exact examples in dirty training, which can slightly inflate dirty-pipeline scores compared to a deduplicated training set.",
        "",
        "## 6. Error Analysis (Clean Pipeline Test Tweets)",
        "### 6A. 10 Tweets Where Logistic Regression Failed and DistilBERT Succeeded",
        df_to_markdown_safe(
            lr_wrong_clean[["row_id", "true_label", "pred_label_logreg", "pred_label_distilbert", "text"]]
        ),
        "",
        "### 6B. 10 Tweets Where DistilBERT Failed and Logistic Regression Succeeded",
        df_to_markdown_safe(
            db_wrong_clean[["row_id", "true_label", "pred_label_logreg", "pred_label_distilbert", "text"]]
        ),
    ]

    with open(COMPARISON_DIR / "comparison_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections) + "\n")

    print("Saved comparison tables and charts to 03_comparison/.")
    print(f"Data-leakage check: {leakage}")


if __name__ == "__main__":
    main()
