"""
Shared metric computation, confusion matrix plotting, and result serialization.

Used by all 4 experiments (LogReg/DistilBERT x Dirty/Clean) so evaluation
is completely uniform and fair.
"""

from __future__ import annotations

# --- Block 1: Imports, headless Matplotlib backend, and canonical class mapping ---
import json
from pathlib import Path
from typing import Any

import matplotlib
# Use non-interactive Agg backend so PNG charts render cleanly in terminal/headless runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

# Canonical class ordering used across confusion matrices, probability columns, and reports.
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}


# --- Block 2: Manual one-vs-rest TP/FP/FN/TN & Specificity calculation ---
def compute_one_vs_rest_stats(cm: np.ndarray, labels: list[str] = LABELS) -> dict[str, dict[str, Any]]:
    """
    Compute per-class TP, FP, FN, TN and manual one-vs-rest Specificity
    directly from the multi-class confusion matrix.

    Specificity_c = TN_c / (TN_c + FP_c)
    """
    total = int(cm.sum())
    per_class: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(labels):
        # Diagonal cell = True Positives for class `idx`.
        tp = int(cm[idx, idx])
        # Column sum minus TP = False Positives (other classes predicted as `idx`).
        fp = int(cm[:, idx].sum() - tp)
        # Row sum minus TP = False Negatives (`idx` predicted as other classes).
        fn = int(cm[idx, :].sum() - tp)
        # Remaining matrix entries = True Negatives for class `idx`.
        tn = int(total - (tp + fp + fn))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        support = int(cm[idx, :].sum())
        per_class[label] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "support": support,
            "specificity": float(specificity),
        }
    return per_class


# --- Block 3: Confusion matrix heatmap visualization ---
def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    title: str,
    normalize: bool = False,
    labels: list[str] = LABELS,
) -> None:
    """Save either raw-count or row-normalized confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    if normalize:
        # Divide each row by its true class total to display per-class recall percentages.
        row_sums = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2%"
        vmin, vmax = 0.0, 1.0
    else:
        data = cm
        fmt = "d"
        vmin, vmax = None, None

    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        vmin=vmin,
        vmax=vmax,
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# --- Block 4: DistilBERT epoch loss curve plotting ---
def save_training_curves(
    history: list[dict[str, float]],
    output_path: Path,
    title: str,
) -> None:
    """Save train loss and validation loss per epoch for DistilBERT."""
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.plot(epochs, train_losses, marker="o", linewidth=2, label="Train Loss")
    ax.plot(epochs, val_losses, marker="s", linewidth=2, label="Validation Loss")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# --- Block 5: Unified test-set evaluation and artifact serialization ---
def evaluate_and_save_results(
    *,
    experiment_name: str,
    model_name: str,
    data_version: str,
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    y_proba: np.ndarray | None,
    row_ids: list[int] | np.ndarray,
    texts: list[str] | np.ndarray,
    results_dir: Path,
    train_time_sec: float,
    inference_time_sec: float,
    hardware_info: dict[str, Any],
    epoch_history: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute all required metrics and save JSON, CSV, TXT, PNGs, and predictions."""
    results_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    # Compute raw 3x3 confusion matrix and extract per-class OvR counts + specificity.
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=LABELS)
    ovr_stats = compute_one_vs_rest_stats(cm, LABELS)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=LABELS, zero_division=0
    )

    # Assemble per-class metric dictionary combining sklearn metrics and manual OvR stats.
    per_class: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(LABELS):
        per_class[label] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "specificity": float(ovr_stats[label]["specificity"]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
            "TP": ovr_stats[label]["TP"],
            "FP": ovr_stats[label]["FP"],
            "FN": ovr_stats[label]["FN"],
            "TN": ovr_stats[label]["TN"],
        }

    # Compute global, macro-averaged, and support-weighted aggregate metrics.
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    balanced_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr))

    macro_precision = float(np.mean(prec))
    macro_recall = float(np.mean(rec))
    macro_specificity = float(np.mean([per_class[lbl]["specificity"] for lbl in LABELS]))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=LABELS, average="macro", zero_division=0))

    weighted_precision = float(np.average(prec, weights=sup))
    weighted_recall = float(np.average(rec, weights=sup))
    weighted_specificity = float(
        np.average([per_class[lbl]["specificity"] for lbl in LABELS], weights=sup)
    )
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=LABELS, average="weighted", zero_division=0))

    # Build structured payload saved to metrics.json.
    metrics_payload: dict[str, Any] = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "data_version": data_version,
        "n_test_samples": int(len(y_true_arr)),
        "labels": LABELS,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "mcc": mcc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_specificity": macro_specificity,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_specificity": weighted_specificity,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "train_time_sec": float(train_time_sec),
        "inference_time_sec": float(inference_time_sec),
        "hardware": hardware_info,
    }
    if epoch_history is not None:
        metrics_payload["epoch_history"] = epoch_history

    # Output 1: Full structured metrics JSON.
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Output 2: Flat CSV summary table (overall row + 3 per-class rows).
    table_rows = [
        {
            "scope": "overall",
            "precision": macro_precision,
            "recall": macro_recall,
            "specificity": macro_specificity,
            "f1": macro_f1,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "mcc": mcc,
            "weighted_f1": weighted_f1,
            "support": int(len(y_true_arr)),
            "TP": "",
            "FP": "",
            "FN": "",
            "TN": "",
        }
    ]
    for label in LABELS:
        c = per_class[label]
        table_rows.append(
            {
                "scope": label,
                "precision": c["precision"],
                "recall": c["recall"],
                "specificity": c["specificity"],
                "f1": c["f1"],
                "accuracy": "",
                "balanced_accuracy": "",
                "mcc": "",
                "weighted_f1": "",
                "support": c["support"],
                "TP": c["TP"],
                "FP": c["FP"],
                "FN": c["FN"],
                "TN": c["TN"],
            }
        )
    pd.DataFrame(table_rows).to_csv(results_dir / "metrics_table.csv", index=False)

    # Output 3: Human-readable text classification report + OvR confusion counts.
    sklearn_rep = classification_report(
        y_true_arr, y_pred_arr, labels=LABELS, digits=4, zero_division=0
    )
    lines = [
        f"Experiment        : {experiment_name}",
        f"Model             : {model_name}",
        f"Data Version      : {data_version}",
        f"Test Samples      : {len(y_true_arr)}",
        f"Device            : {hardware_info.get('device')}",
        f"GPU               : {hardware_info.get('gpu_name')}",
        f"Train Time (s)    : {train_time_sec:.4f}",
        f"Inference Time (s): {inference_time_sec:.4f}",
        "",
        f"Accuracy          : {accuracy:.4f}",
        f"Balanced Accuracy : {balanced_acc:.4f}",
        f"MCC               : {mcc:.4f}",
        f"Macro F1          : {macro_f1:.4f}",
        f"Weighted F1       : {weighted_f1:.4f}",
        f"Macro Specificity : {macro_specificity:.4f}",
        "",
        "Scikit-learn Classification Report:",
        sklearn_rep,
        "Per-Class Confusion Counts & Manual One-vs-Rest Specificity:",
        f"{'Class':<10} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6} {'Specificity':>12}",
    ]
    for label in LABELS:
        c = per_class[label]
        lines.append(
            f"{label:<10} {c['TP']:>6d} {c['FP']:>6d} {c['FN']:>6d} {c['TN']:>6d} {c['specificity']:>12.4f}"
        )
    with open(results_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Output 4: Per-sample predictions CSV (used later for error analysis).
    pred_df = pd.DataFrame(
        {
            "row_id": row_ids,
            "text": texts,
            "true_label": y_true_arr,
            "pred_label": y_pred_arr,
            "correct": y_true_arr == y_pred_arr,
        }
    )
    if y_proba is not None:
        for idx, label in enumerate(LABELS):
            pred_df[f"prob_{label}"] = y_proba[:, idx]
    pred_df.to_csv(results_dir / "predictions.csv", index=False)

    # Output 5: Raw and row-normalized confusion matrix PNG plots.
    plot_confusion_matrix(
        cm,
        results_dir / "confusion_matrix.png",
        title=f"Confusion Matrix (Counts)\n{model_name} — {data_version}",
        normalize=False,
    )
    plot_confusion_matrix(
        cm,
        results_dir / "confusion_matrix_normalized.png",
        title=f"Confusion Matrix (Row-Normalized)\n{model_name} — {data_version}",
        normalize=True,
    )

    # Output 6: DistilBERT training/validation loss plot (when epoch history is supplied).
    if epoch_history is not None:
        save_training_curves(
            epoch_history,
            results_dir / "training_curves.png",
            title=f"DistilBERT Training & Validation Loss ({data_version})",
        )

    print(
        f"[{experiment_name}] Accuracy={accuracy:.4f} | MacroF1={macro_f1:.4f} | "
        f"WeightedF1={weighted_f1:.4f} | BalAcc={balanced_acc:.4f} | MCC={mcc:.4f} | "
        f"MacroSpec={macro_specificity:.4f}"
    )
    return metrics_payload
