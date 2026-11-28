"""
Create a single stratified 80/20 train/test split from original_data/Tweets.csv.

Saves ONLY row IDs to common/splits/train_ids.csv and common/splits/test_ids.csv
so both the dirty and clean pipelines evaluate on the exact same test tweets
and no data leakage occurs before cleaning.
"""

# --- Block 1: Imports, paths, and global split configuration ---
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_CSV = PROJECT_ROOT / "original_data" / "Tweets.csv"
SPLITS_DIR = PROJECT_ROOT / "common" / "splits"
TRAIN_IDS_PATH = SPLITS_DIR / "train_ids.csv"
TEST_IDS_PATH = SPLITS_DIR / "test_ids.csv"

SEED = 42
TEST_SIZE = 0.20


# --- Block 2: Raw dataset loader with stable deterministic row IDs ---
def load_original_with_row_id() -> pd.DataFrame:
    """Load the untouched original CSV and attach a stable 0-based row_id."""
    if not ORIGINAL_CSV.exists():
        raise FileNotFoundError(
            f"Original dataset not found at {ORIGINAL_CSV}. "
            "Copy Tweets.csv to original_data/Tweets.csv first."
        )
    df = pd.read_csv(ORIGINAL_CSV)
    # Assign a permanent row_id (0..N-1) so dirty and clean splits stay aligned row-for-row.
    df.insert(0, "row_id", range(len(df)))
    return df


# --- Block 3: Stratified 80/20 split generation (IDs only) ---
def make_split(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate stratified train/test ID CSVs if missing (or when force=True)."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    if TRAIN_IDS_PATH.exists() and TEST_IDS_PATH.exists() and not force:
        train_ids = pd.read_csv(TRAIN_IDS_PATH)
        test_ids = pd.read_csv(TEST_IDS_PATH)
        print(
            f"Loaded existing split IDs: {len(train_ids)} train, {len(test_ids)} test."
        )
        return train_ids, test_ids

    df = load_original_with_row_id()
    # Stratify by airline_sentiment so train and test preserve the ~62.7 / 21.2 / 16.1% ratios.
    train_df, test_df = train_test_split(
        df[["row_id", "airline_sentiment"]],
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df["airline_sentiment"],
    )

    # Sort IDs for clean diffs and store ONLY row_id (never duplicate raw features here).
    train_ids = train_df[["row_id"]].sort_values("row_id").reset_index(drop=True)
    test_ids = test_df[["row_id"]].sort_values("row_id").reset_index(drop=True)

    train_ids.to_csv(TRAIN_IDS_PATH, index=False)
    test_ids.to_csv(TEST_IDS_PATH, index=False)

    print(f"Created stratified 80/20 split (seed={SEED}):")
    print(f"  Train IDs: {len(train_ids)} -> {TRAIN_IDS_PATH}")
    print(f"  Test IDs : {len(test_ids)} -> {TEST_IDS_PATH}")
    print("  Train class distribution:")
    for label, count in train_df["airline_sentiment"].value_counts().items():
        print(f"    {label:8s}: {count} ({count / len(train_df) * 100:.2f}%)")
    print("  Test class distribution:")
    for label, count in test_df["airline_sentiment"].value_counts().items():
        print(f"    {label:8s}: {count} ({count / len(test_df) * 100:.2f}%)")

    return train_ids, test_ids


# --- Block 4: Materialize untouched dirty train/test CSVs from split IDs ---
def build_dirty_datasets() -> tuple[Path, Path]:
    """Materialize raw dirty_train.csv and dirty_test.csv using the split IDs."""
    dirty_dir = PROJECT_ROOT / "01_dirty_pipeline" / "data"
    dirty_dir.mkdir(parents=True, exist_ok=True)
    dirty_train_path = dirty_dir / "dirty_train.csv"
    dirty_test_path = dirty_dir / "dirty_test.csv"

    make_split(force=False)
    df = load_original_with_row_id()
    train_ids = pd.read_csv(TRAIN_IDS_PATH)["row_id"]
    test_ids = pd.read_csv(TEST_IDS_PATH)["row_id"]

    # Filter without modifying any text, duplicates, or missing columns.
    dirty_train = df[df["row_id"].isin(train_ids)].reset_index(drop=True)
    dirty_test = df[df["row_id"].isin(test_ids)].reset_index(drop=True)

    dirty_train.to_csv(dirty_train_path, index=False)
    dirty_test.to_csv(dirty_test_path, index=False)
    print(
        f"Saved raw dirty datasets: {len(dirty_train)} train rows, "
        f"{len(dirty_test)} test rows."
    )
    return dirty_train_path, dirty_test_path


if __name__ == "__main__":
    make_split(force=True)
    build_dirty_datasets()
