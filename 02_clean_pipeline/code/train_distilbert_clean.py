"""
Fine-tune and evaluate DistilBERT on the CLEAN dataset (GPU).

Reuses the exact hyperparameters, seeds, FP16, and OOM fallback logic from
01_dirty_pipeline/code/train_distilbert_dirty.py so the only difference is the data.
"""

from __future__ import annotations

# --- Block 1: Imports and project-root path setup ---
import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --- Block 2: Dynamic module loader (needed because folder names start with digits) ---
def _load_module(name: str, path: Path):
    """Load a Python module from an arbitrary file path using importlib."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- Block 3: Standalone CLI entrypoint ---
def main() -> None:
    """Ensure clean data exists, then fine-tune DistilBERT on `text_bert` using GPU."""
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on clean Tweets.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke-test subset.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable mixed precision FP16.")
    args = parser.parse_args()

    clean_train = PROJECT_ROOT / "02_clean_pipeline" / "data" / "clean_train.csv"
    clean_test = PROJECT_ROOT / "02_clean_pipeline" / "data" / "clean_test.csv"
    # Auto-run cleaning if invoked standalone before clean_data.py.
    if not clean_train.exists() or not clean_test.exists():
        clean_mod = _load_module(
            "clean_data",
            PROJECT_ROOT / "02_clean_pipeline" / "code" / "clean_data.py",
        )
        clean_mod.run_cleaning()

    # Delegate to shared GPU DistilBERT trainer with identical hyperparameters.
    dirty_bert_mod = _load_module(
        "train_distilbert_dirty",
        PROJECT_ROOT / "01_dirty_pipeline" / "code" / "train_distilbert_dirty.py",
    )

    dirty_bert_mod.run_distilbert_experiment(
        experiment_name="distilbert_clean",
        data_version="Clean",
        train_csv=clean_train,
        test_csv=clean_test,
        text_col="text_bert",
        model_dir=PROJECT_ROOT / "02_clean_pipeline" / "models",
        results_dir=PROJECT_ROOT / "02_clean_pipeline" / "results" / "distilbert",
        use_fp16=not args.no_fp16 if args.no_fp16 else dirty_bert_mod.USE_FP16,
        quick_mode=args.quick,
    )


if __name__ == "__main__":
    main()
