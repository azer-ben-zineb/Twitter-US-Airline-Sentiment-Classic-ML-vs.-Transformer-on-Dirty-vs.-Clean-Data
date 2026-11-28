"""
Master runner for the Twitter US Airline Sentiment project.

Runs the full end-to-end pipeline in order:
1. common/check_gpu.py (aborts if CUDA GPU is unavailable)
2. common/make_split.py (stratified 80/20 split, seed 42)
3. 01_dirty_pipeline/code/train_logreg_dirty.py (CPU)
4. 01_dirty_pipeline/code/train_distilbert_dirty.py (GPU)
5. 02_clean_pipeline/code/clean_data.py
6. 02_clean_pipeline/code/train_logreg_clean.py (CPU)
7. 02_clean_pipeline/code/train_distilbert_clean.py (GPU)
8. 03_comparison/compare_results.py
"""

from __future__ import annotations

# --- Block 1: Standard-library imports and project-root resolution ---
import argparse
import subprocess
import sys
import time
from pathlib import Path

# Resolve the root folder dynamically so scripts work regardless of caller CWD.
PROJECT_ROOT = Path(__file__).resolve().parent


# --- Block 2: Subprocess step runner with timing and fail-fast checking ---
def run_step(description: str, cmd: list[str]) -> None:
    """Execute one pipeline stage in a subprocess and stop immediately on error."""
    print("\n" + "=" * 72)
    print(f"STEP: {description}")
    print(f"CMD : {' '.join(cmd)}")
    print("=" * 72)
    t0 = time.perf_counter()
    # check=True raises CalledProcessError if any stage exits non-zero (e.g. missing GPU).
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    print(f"--- Finished '{description}' in {time.perf_counter() - t0:.2f}s ---")


# --- Block 3: CLI argument parsing & full 8-stage pipeline orchestration ---
def main() -> None:
    """Parse optional runtime flags and run all pipeline stages sequentially."""
    parser = argparse.ArgumentParser(description="Run the complete Airline Sentiment ML pipeline.")
    parser.add_argument("--quick", action="store_true", help="Enable QUICK_MODE for fast pipeline testing.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 mixed precision for DistilBERT.")
    parser.add_argument(
        "--drop-low-confidence",
        action="store_true",
        help="Drop clean train rows with airline_sentiment_confidence < 0.6.",
    )
    args = parser.parse_args()

    # Reuse the active Python interpreter (e.g. the project's .venv) for every child script.
    py = sys.executable

    # Build shared CLI flags forwarded to the model training and cleaning scripts.
    extra_train_flags = []
    if args.quick:
        extra_train_flags.append("--quick")
    bert_flags = list(extra_train_flags)
    if args.no_fp16:
        bert_flags.append("--no-fp16")
    clean_flags = ["--drop-low-confidence"] if args.drop_low_confidence else []

    total_start = time.perf_counter()

    # Stage 1 & 2: Verify CUDA GPU availability, then lock in the shared 80/20 split.
    run_step("1. GPU / CUDA Verification", [py, "common/check_gpu.py"])
    run_step("2. Stratified Train/Test Split (Seed 42)", [py, "common/make_split.py"])

    # Stage 3 & 4: Evaluate both models on untouched raw ("dirty") tweets.
    run_step("3. Dirty Pipeline — Logistic Regression (CPU)", [py, "01_dirty_pipeline/code/train_logreg_dirty.py", *extra_train_flags])
    run_step("4. Dirty Pipeline — DistilBERT (GPU)", [py, "01_dirty_pipeline/code/train_distilbert_dirty.py", *bert_flags])

    # Stage 5, 6 & 7: Clean the data (train-only deduplication), then re-train both models.
    run_step("5. Data Cleaning Pipeline", [py, "02_clean_pipeline/code/clean_data.py", *clean_flags])
    run_step("6. Clean Pipeline — Logistic Regression (CPU)", [py, "02_clean_pipeline/code/train_logreg_clean.py", *extra_train_flags])
    run_step("7. Clean Pipeline — DistilBERT (GPU)", [py, "02_clean_pipeline/code/train_distilbert_clean.py", *bert_flags])

    # Stage 8: Aggregate metrics, charts, data-leakage check, and error analysis.
    run_step("8. Results Comparison & Error Analysis", [py, "03_comparison/compare_results.py"])

    print("\n" + "=" * 72)
    print(f"ALL PIPELINE STEPS COMPLETED IN {time.perf_counter() - total_start:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
