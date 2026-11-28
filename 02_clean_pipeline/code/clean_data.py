"""
Clean the Twitter US Airline Sentiment dataset using the fixed train/test split.

Applies separate, well-documented cleaning steps:
1. Remove duplicate tweets and conflicting-label duplicates from TRAIN only
   (test set row count remains identical to dirty_test.csv).
2. Remove URLs.
3. Normalize/remove @mentions.
4. Decode HTML entities and normalize whitespace.
5. Handle missing values (drop near-empty columns; fill location/timezone).
6. Optional flag DROP_LOW_CONFIDENCE (default False): drop TRAIN rows with
   airline_sentiment_confidence < 0.6.
7. Produce two cleaned text columns:
   - `text_logreg`: lowercase, punctuation/extra chars removed, stopwords removed
     while keeping negations ("not", "no", "never", etc.).
   - `text_bert`: punctuation and emojis preserved; only URLs, @mentions,
     HTML entities, and extra whitespace cleaned.

Logs exact counts changed to 02_clean_pipeline/data/cleaning_report.txt.
"""

from __future__ import annotations

# --- Block 1: Imports, regex patterns, and negation-preserving stopword list ---
import argparse
import html
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.make_split import (
    TEST_IDS_PATH,
    TRAIN_IDS_PATH,
    load_original_with_row_id,
    make_split,
)

# Optional config flag: drop TRAIN rows with airline_sentiment_confidence < 0.6
DROP_LOW_CONFIDENCE = False
CONFIDENCE_THRESHOLD = 0.6

# Precompiled regexes for fast, consistent text normalization.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
WHITESPACE_PATTERN = re.compile(r"\s+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")

# Negations must survive stopword filtering so sentiment polarity is not inverted.
NEGATION_WORDS = {
    "no",
    "not",
    "never",
    "nor",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "cant",
    "cannot",
    "wont",
    "dont",
    "doesnt",
    "didnt",
    "isnt",
    "arent",
    "wasnt",
    "werent",
    "hasnt",
    "havent",
    "hadnt",
    "shouldnt",
    "wouldnt",
    "couldnt",
}
STOPWORDS_KEEP_NEGATIONS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


# --- Block 2: Train-only duplicate removal & missing-value handling ---
def remove_train_duplicates(train_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Drop conflicting-label duplicate texts completely and deduplicate identical
    (text, airline_sentiment) rows in the TRAIN set only.
    """
    initial_rows = len(train_df)

    # 1. Conflicting duplicates: texts assigned >1 different sentiment labels are ambiguous noise.
    label_counts = train_df.groupby("text")["airline_sentiment"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    conflicting_rows_removed = int(train_df["text"].isin(conflicting_texts).sum())
    df_no_conflict = train_df[~train_df["text"].isin(conflicting_texts)].copy()

    # 2. Exact duplicates: keep first occurrence to prevent overweighting repeated tweets.
    before_dedup = len(df_no_conflict)
    df_dedup = df_no_conflict.drop_duplicates(subset=["text", "airline_sentiment"], keep="first").copy()
    exact_dups_removed = int(before_dedup - len(df_dedup))

    stats = {
        "initial_train_rows": initial_rows,
        "conflicting_unique_texts": len(conflicting_texts),
        "conflicting_rows_removed": conflicting_rows_removed,
        "exact_duplicate_rows_removed": exact_dups_removed,
        "remaining_train_rows": len(df_dedup),
    }
    return df_dedup.reset_index(drop=True), stats


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Drop near-empty columns (tweet_coord, airline_sentiment_gold, negativereason_gold)
    and fill missing metadata columns cleanly.
    """
    df = df.copy()
    # Drop columns that are >93% to >99% empty.
    cols_to_drop = [
        c for c in ["tweet_coord", "airline_sentiment_gold", "negativereason_gold"] if c in df.columns
    ]
    df = df.drop(columns=cols_to_drop)

    filled_location = int(df["tweet_location"].isna().sum()) if "tweet_location" in df.columns else 0
    filled_timezone = int(df["user_timezone"].isna().sum()) if "user_timezone" in df.columns else 0
    filled_neg_reason = int(df["negativereason"].isna().sum()) if "negativereason" in df.columns else 0
    filled_neg_conf = (
        int(df["negativereason_confidence"].isna().sum())
        if "negativereason_confidence" in df.columns
        else 0
    )

    # Impute missing categorical/numeric metadata with explicit placeholders.
    if "tweet_location" in df.columns:
        df["tweet_location"] = df["tweet_location"].fillna("unknown")
    if "user_timezone" in df.columns:
        df["user_timezone"] = df["user_timezone"].fillna("unknown")
    if "negativereason" in df.columns:
        df["negativereason"] = df["negativereason"].fillna("none")
    if "negativereason_confidence" in df.columns:
        df["negativereason_confidence"] = df["negativereason_confidence"].fillna(0.0)

    stats = {
        "dropped_columns_count": len(cols_to_drop),
        "filled_tweet_location": filled_location,
        "filled_user_timezone": filled_timezone,
        "filled_negativereason": filled_neg_reason,
        "filled_negativereason_confidence": filled_neg_conf,
    }
    return df, stats


def filter_low_confidence(
    train_df: pd.DataFrame,
    enabled: bool = DROP_LOW_CONFIDENCE,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[pd.DataFrame, int]:
    """Optionally drop TRAIN rows with airline_sentiment_confidence < threshold."""
    if not enabled:
        return train_df, 0
    before = len(train_df)
    filtered = train_df[train_df["airline_sentiment_confidence"] >= threshold].reset_index(drop=True)
    return filtered, int(before - len(filtered))


# --- Block 3: Model-specific text normalization primitives ---
def strip_urls(text: str) -> str:
    """Replace http(s)/www URLs with a single space."""
    return URL_PATTERN.sub(" ", text)


def normalize_mentions(text: str, replacement: str = "@user") -> str:
    """Replace @username handles with a uniform token or whitespace."""
    return MENTION_PATTERN.sub(replacement, text)


def decode_html_and_normalize_ws(text: str) -> str:
    """Decode HTML entities (&amp; -> &) and collapse repeated whitespace."""
    decoded = html.unescape(text)
    return WHITESPACE_PATTERN.sub(" ", decoded).strip()


def clean_text_for_distilbert(text: str) -> str:
    """
    DistilBERT variant: preserve punctuation and emojis because transformer
    tokenization and attention use them; clean URLs, @mentions, HTML entities,
    and excess whitespace.
    """
    t = str(text)
    t = strip_urls(t)
    t = normalize_mentions(t, replacement="@user")
    t = decode_html_and_normalize_ws(t)
    return t


def clean_text_for_logreg(text: str) -> str:
    """
    LogReg (TF-IDF) variant: strip URLs, strip @mentions, decode HTML entities,
    expand common negation contractions, lowercase, remove punctuation/extra chars,
    and remove English stopwords while keeping negation words.
    """
    t = str(text)
    t = strip_urls(t)
    t = normalize_mentions(t, replacement=" ")
    t = decode_html_and_normalize_ws(t).lower()
    # Expand n't contractions before removing punctuation so "don't" -> "do not".
    t = re.sub(r"(\w+)n['’]t\b", r"\1 not", t)
    t = NON_ALPHA_PATTERN.sub(" ", t)
    tokens = [tok for tok in t.split() if tok not in STOPWORDS_KEEP_NEGATIONS and len(tok) > 1]
    return " ".join(tokens)


def count_pattern_matches(series: pd.Series, pattern: re.Pattern[str]) -> int:
    """Count how many rows in a text Series match a given regex pattern."""
    return int(series.fillna("").astype(str).apply(lambda s: bool(pattern.search(s))).sum())


# --- Block 4: End-to-end cleaning orchestrator and audit report generation ---
def run_cleaning(drop_low_confidence: bool = DROP_LOW_CONFIDENCE) -> tuple[Path, Path]:
    """Run the full cleaning pipeline on the fixed train/test split."""
    clean_dir = PROJECT_ROOT / "02_clean_pipeline" / "data"
    clean_dir.mkdir(parents=True, exist_ok=True)

    # Load exact pre-computed split IDs so test tweets stay 100% aligned with dirty pipeline.
    make_split(force=False)
    df = load_original_with_row_id()
    train_ids = pd.read_csv(TRAIN_IDS_PATH)["row_id"]
    test_ids = pd.read_csv(TEST_IDS_PATH)["row_id"]

    raw_train = df[df["row_id"].isin(train_ids)].reset_index(drop=True)
    raw_test = df[df["row_id"].isin(test_ids)].reset_index(drop=True)

    # Step 1: Duplicates (TRAIN ONLY — never drop test rows).
    clean_train, dup_stats = remove_train_duplicates(raw_train)

    # Step 2: Optional low-confidence filter (TRAIN ONLY, OFF by default).
    clean_train, low_conf_dropped = filter_low_confidence(
        clean_train, enabled=drop_low_confidence, threshold=CONFIDENCE_THRESHOLD
    )

    # Step 3: Missing value handling (applied symmetrically without dropping rows).
    clean_train, train_missing_stats = handle_missing_values(clean_train)
    clean_test, test_missing_stats = handle_missing_values(raw_test)

    # Step 4: Measure noise patterns in raw text prior to transformation.
    html_pat = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+);", re.IGNORECASE)
    train_url_rows = count_pattern_matches(clean_train["text"], URL_PATTERN)
    test_url_rows = count_pattern_matches(clean_test["text"], URL_PATTERN)
    train_mention_rows = count_pattern_matches(clean_train["text"], MENTION_PATTERN)
    test_mention_rows = count_pattern_matches(clean_test["text"], MENTION_PATTERN)
    train_html_rows = count_pattern_matches(clean_train["text"], html_pat)
    test_html_rows = count_pattern_matches(clean_test["text"], html_pat)

    # Step 5: Produce model-specific cleaned text variants (`text_bert` and `text_logreg`).
    clean_train["text_bert"] = clean_train["text"].apply(clean_text_for_distilbert)
    clean_test["text_bert"] = clean_test["text"].apply(clean_text_for_distilbert)

    clean_train["text_logreg"] = clean_train["text"].apply(clean_text_for_logreg)
    clean_test["text_logreg"] = clean_test["text"].apply(clean_text_for_logreg)

    # Track how many rows changed and whether any tweets became empty after LogReg cleaning.
    train_changed_bert = int((clean_train["text"] != clean_train["text_bert"]).sum())
    test_changed_bert = int((clean_test["text"] != clean_test["text_bert"]).sum())
    train_changed_logreg = int((clean_train["text"] != clean_train["text_logreg"]).sum())
    test_changed_logreg = int((clean_test["text"] != clean_test["text_logreg"]).sum())

    empty_logreg_train = int((clean_train["text_logreg"].str.strip() == "").sum())
    empty_logreg_test = int((clean_test["text_logreg"].str.strip() == "").sum())

    train_out = clean_dir / "clean_train.csv"
    test_out = clean_dir / "clean_test.csv"
    report_out = clean_dir / "cleaning_report.txt"

    clean_train.to_csv(train_out, index=False)
    clean_test.to_csv(test_out, index=False)

    # Write detailed audit report documenting exact counts changed at every step.
    report_lines = [
        "=== AIRLINE SENTIMENT DATA CLEANING REPORT ===",
        "",
        "1. Train/Test Split Integrity:",
        f"   - Raw train rows                  : {dup_stats['initial_train_rows']}",
        f"   - Raw test rows (never dropped)   : {len(raw_test)}",
        "",
        "2. Duplicate Removal (TRAIN ONLY):",
        f"   - Conflicting-sentiment texts     : {dup_stats['conflicting_unique_texts']} unique texts",
        f"   - Conflicting rows removed        : {dup_stats['conflicting_rows_removed']}",
        f"   - Exact duplicate rows removed    : {dup_stats['exact_duplicate_rows_removed']}",
        f"   - Train rows after deduplication  : {dup_stats['remaining_train_rows']}",
        "",
        f"3. Low-Confidence Filter (DROP_LOW_CONFIDENCE={drop_low_confidence}, threshold={CONFIDENCE_THRESHOLD}):",
        f"   - Train rows dropped              : {low_conf_dropped}",
        f"   - Final clean train rows          : {len(clean_train)}",
        f"   - Final clean test rows           : {len(clean_test)} (identical IDs to dirty_test.csv)",
        "",
        "4. Missing Value Handling:",
        "   - Dropped columns                 : tweet_coord, airline_sentiment_gold, negativereason_gold",
        f"   - Train missing location filled   : {train_missing_stats['filled_tweet_location']}",
        f"   - Train missing timezone filled   : {train_missing_stats['filled_user_timezone']}",
        f"   - Train missing neg_reason filled : {train_missing_stats['filled_negativereason']}",
        f"   - Test missing location filled    : {test_missing_stats['filled_tweet_location']}",
        f"   - Test missing timezone filled    : {test_missing_stats['filled_user_timezone']}",
        f"   - Test missing neg_reason filled  : {test_missing_stats['filled_negativereason']}",
        "",
        "5. Text Noise Detected & Cleaned:",
        f"   - Rows with URLs (train / test)          : {train_url_rows} / {test_url_rows}",
        f"   - Rows with @mentions (train / test)     : {train_mention_rows} / {test_mention_rows}",
        f"   - Rows with HTML entities (train / test) : {train_html_rows} / {test_html_rows}",
        f"   - Rows modified in text_bert (tr / te)   : {train_changed_bert} / {test_changed_bert}",
        f"   - Rows modified in text_logreg (tr / te) : {train_changed_logreg} / {test_changed_logreg}",
        f"   - Empty text_logreg after cleaning (tr/te): {empty_logreg_train} / {empty_logreg_test}",
        "",
        "6. Final Clean Train Class Distribution:",
    ]
    for label, count in clean_train["airline_sentiment"].value_counts().items():
        report_lines.append(f"   - {label:8s}: {count} ({count / len(clean_train) * 100:.2f}%)")

    report_text = "\n".join(report_lines) + "\n"
    with open(report_out, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"Saved clean datasets to {train_out} and {test_out}")
    return train_out, test_out


# --- Block 5: Standalone CLI entrypoint ---
def main() -> None:
    """Parse optional confidence-filtering flag and execute cleaning."""
    parser = argparse.ArgumentParser(description="Clean Twitter US Airline Sentiment train/test splits.")
    parser.add_argument(
        "--drop-low-confidence",
        action="store_true",
        help="Drop train rows with airline_sentiment_confidence < 0.6.",
    )
    args = parser.parse_args()
    run_cleaning(drop_low_confidence=args.drop_low_confidence or DROP_LOW_CONFIDENCE)


if __name__ == "__main__":
    main()
