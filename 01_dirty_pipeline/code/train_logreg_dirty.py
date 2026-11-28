"""
Train and evaluate Logistic Regression (TF-IDF) on the DIRTY dataset.

Runs on CPU with scikit-learn:
- TfidfVectorizer(max_features=20000, ngram_range=(1, 2)), no custom preprocessing
- LogisticRegression(max_iter=1000, class_weight=None, random_state=42)

Also exposes `run_logreg_experiment(...)` so the clean pipeline can reuse
the exact same training and evaluation logic with different data/paths.
"""

from __future__ import annotations

# --- Block 1: Imports, project path setup, and fixed hyperparameters ---
import argparse
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.make_split import build_dirty_datasets
from common.metrics_utils import LABELS, evaluate_and_save_results

SEED = 42
QUICK_MODE = False


# --- Block 2: Reproducibility & model interpretability helpers ---
def set_seeds(seed: int = SEED) -> None:
    """Fix Python and NumPy random number generators."""
    random.seed(seed)
    np.random.seed(seed)


def extract_top_features(
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    top_n: int = 15,
) -> dict[str, list[dict[str, float | str]]]:
    """Extract top positive and top negative weighted TF-IDF features."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    classes = list(clf.classes_)

    pos_idx = classes.index("positive")
    neg_idx = classes.index("negative")

    # LogisticRegression.coef_ has shape (n_classes, n_features) in multinomial mode.
    pos_coefs = clf.coef_[pos_idx]
    neg_coefs = clf.coef_[neg_idx]

    # Sort descending to pick the highest-magnitude features pushing toward each class.
    top_pos_indices = np.argsort(pos_coefs)[-top_n:][::-1]
    top_neg_indices = np.argsort(neg_coefs)[-top_n:][::-1]

    return {
        "top_positive": [
            {"feature": str(feature_names[i]), "weight": float(pos_coefs[i])}
            for i in top_pos_indices
        ],
        "top_negative": [
            {"feature": str(feature_names[i]), "weight": float(neg_coefs[i])}
            for i in top_neg_indices
        ],
    }


# --- Block 3: Core TF-IDF + Logistic Regression training & evaluation ---
def run_logreg_experiment(
    *,
    experiment_name: str,
    data_version: str,
    train_csv: Path,
    test_csv: Path,
    text_col: str,
    model_dir: Path,
    results_dir: Path,
    quick_mode: bool = QUICK_MODE,
) -> dict:
    """Train TF-IDF + Logistic Regression on CPU and save all artifacts."""
    set_seeds(SEED)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load pre-split train and test CSV files.
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    # Optional smoke-test subsetting (never used for final reported results).
    if quick_mode:
        train_df, _ = train_test_split(
            train_df,
            train_size=2000,
            random_state=SEED,
            stratify=train_df["airline_sentiment"],
        )
        train_df = train_df.reset_index(drop=True)
        print(f"[{experiment_name}] QUICK_MODE enabled: using {len(train_df)} train rows.")

    # Convert empty/NaN cells safely to "" so TF-IDF never crashes on cleaned empty tweets.
    X_train = train_df[text_col].fillna("").astype(str).tolist()
    y_train = train_df["airline_sentiment"].tolist()
    X_test = test_df[text_col].fillna("").astype(str).tolist()
    y_test = test_df["airline_sentiment"].tolist()
    test_row_ids = test_df["row_id"].to_numpy()
    raw_texts = test_df["text"].fillna("").astype(str).tolist()

    # Fit TF-IDF vectorizer on train text only (no test leakage) and train Logistic Regression on CPU.
    print(f"[{experiment_name}] Training TF-IDF + LogisticRegression on CPU ({len(X_train)} train, {len(X_test)} test)...")
    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)

    clf = LogisticRegression(
        max_iter=1000,
        class_weight=None,
        random_state=SEED,
    )
    clf.fit(X_train_vec, y_train)
    train_time_sec = time.perf_counter() - t0

    # Measure test-set vectorization + prediction latency separately from training time.
    t1 = time.perf_counter()
    X_test_vec = vectorizer.transform(X_test)
    y_pred = clf.predict(X_test_vec)
    proba_raw = clf.predict_proba(X_test_vec)
    inference_time_sec = time.perf_counter() - t1

    # Align probability columns to canonical LABELS order (negative, neutral, positive).
    class_to_col = {c: i for i, c in enumerate(clf.classes_)}
    y_proba = np.column_stack([proba_raw[:, class_to_col[lbl]] for lbl in LABELS])

    # Persist fitted vectorizer + classifier bundle for future inference.
    joblib.dump(
        {"vectorizer": vectorizer, "classifier": clf},
        model_dir / "logreg_model.joblib",
    )

    hardware_info = {
        "device": "cpu",
        "gpu_name": None,
        "gpu_vram_gb": None,
        "cuda_version": None,
        "fp16": False,
        "batch_size_used": None,
        "gradient_accumulation_steps": None,
        "oom_fallback_triggered": False,
        "peak_gpu_memory_mb": None,
        "quick_mode": quick_mode,
        "n_train_samples": int(len(X_train)),
        "vocab_size": int(len(vectorizer.vocabulary_)),
    }

    # Compute all metrics, plots, and reports using the shared evaluator.
    metrics = evaluate_and_save_results(
        experiment_name=experiment_name,
        model_name="Logistic Regression (TF-IDF)",
        data_version=data_version,
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        row_ids=test_row_ids,
        texts=raw_texts,
        results_dir=results_dir,
        train_time_sec=train_time_sec,
        inference_time_sec=inference_time_sec,
        hardware_info=hardware_info,
    )

    # Append top 15 positive and negative features into metrics.json for interpretability reporting.
    metrics["top_features"] = extract_top_features(vectorizer, clf, top_n=15)
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[{experiment_name}] Done in {train_time_sec:.2f}s (train) + {inference_time_sec:.4f}s (infer).")
    return metrics


# --- Block 4: Standalone CLI entrypoint ---
def main() -> None:
    """Parse CLI arguments and run dirty Logistic Regression training."""
    parser = argparse.ArgumentParser(description="Train Logistic Regression on dirty Tweets.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke-test subset.")
    args = parser.parse_args()

    dirty_train = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_train.csv"
    dirty_test = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_test.csv"
    # Auto-build raw split CSVs if this script is launched standalone before make_split.py.
    if not dirty_train.exists() or not dirty_test.exists():
        build_dirty_datasets()

    run_logreg_experiment(
        experiment_name="logreg_dirty",
        data_version="Dirty (Raw)",
        train_csv=dirty_train,
        test_csv=dirty_test,
        text_col="text",
        model_dir=PROJECT_ROOT / "01_dirty_pipeline" / "models",
        results_dir=PROJECT_ROOT / "01_dirty_pipeline" / "results" / "logreg",
        quick_mode=args.quick or QUICK_MODE,
    )


if __name__ == "__main__":
    main()
