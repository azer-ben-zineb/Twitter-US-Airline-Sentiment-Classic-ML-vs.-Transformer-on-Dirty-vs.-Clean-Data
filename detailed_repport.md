# Detailed Project Report & Complete File Guide

This report provides:
1. **Complete File-by-File Inventory** — what every single file and folder in `airline_sentiment_project/` is used for.
2. **Code Architecture Walkthrough** — how each Python script is structured block by block (all 10 Python scripts now also contain detailed `# --- Block N: ... ---` comments directly in the source code).
3. **Full Experimental Report** — dataset characteristics, hardware/GPU telemetry, all 4 quantitative results, dirty-vs-clean impact, data-leakage findings, interpretability weights, and error analysis.

---

## Part 1: Every File & What It Is Used For

### Root Files
| File | Purpose |
| --- | --- |
| `README.md` | Project overview, installation instructions (Python `.venv` + CUDA PyTorch), execution guide (`run_all.py` and standalone scripts), and GPU troubleshooting (Arch driver mismatch, CUDA mismatches, OOM, `nvidia-smi` monitoring). |
| `requirements.txt` | Lists Python package dependencies (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `transformers`, `datasets`, `accelerate`, `tqdm`). `torch` is installed separately via the CUDA wheel index. |
| `run_all.py` | Master pipeline orchestrator. Verifies GPU first (`check_gpu.py`), creates the split, runs dirty LogReg & DistilBERT, runs cleaning, runs clean LogReg & DistilBERT, and runs comparison. Supports `--quick`, `--no-fp16`, and `--drop-low-confidence`. |

### `original_data/`
| File | Purpose |
| --- | --- |
| `original_data/Tweets.csv` | Untouched copy of the provided 14,640-row Crowdflower Twitter US Airline Sentiment CSV. Never modified by any script. |

### `common/` (Shared Infrastructure)
| File | Purpose |
| --- | --- |
| `common/check_gpu.py` | Pre-flight CUDA gatekeeper. Prints `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, GPU name, and total VRAM, runs a 2×2 CUDA tensor matrix multiplication (`sum == 134.0`), and aborts with exit code 1 if CUDA is unavailable. |
| `common/make_split.py` | Loads `original_data/Tweets.csv`, assigns stable 0-based `row_id`, performs one stratified 80/20 split (`random_state=42`) before any cleaning, saves IDs only, and materializes `dirty_train.csv` / `dirty_test.csv`. |
| `common/metrics_utils.py` | Shared evaluation and plotting library. Computes Accuracy, Balanced Accuracy, MCC, Precision, Recall, F1 (per-class, macro, weighted), manual one-vs-rest `TP/FP/FN/TN` and **Specificity** from the confusion matrix, and writes `metrics.json`, `metrics_table.csv`, `classification_report.txt`, `predictions.csv`, confusion matrix PNGs, and `training_curves.png`. |
| `common/splits/train_ids.csv` | Single-column CSV storing the `11,712` stratified training `row_id`s (`80%`). |
| `common/splits/test_ids.csv` | Single-column CSV storing the `2,928` stratified test `row_id`s (`20%`), shared identically across all 4 experiments. |

### `01_dirty_pipeline/` (Raw Data Baseline)
| File | Purpose |
| --- | --- |
| `01_dirty_pipeline/data/dirty_train.csv` | Raw `11,712`-row training split with URLs, `@mentions`, HTML entities, duplicates, conflicting labels, and missing values untouched. |
| `01_dirty_pipeline/data/dirty_test.csv` | Raw `2,928`-row test split untouched. |
| `01_dirty_pipeline/code/train_logreg_dirty.py` | Trains `TfidfVectorizer(max_features=20000, ngram_range=(1,2))` + `LogisticRegression(max_iter=1000, random_state=42)` on CPU (`text` column), extracts top 15 positive/negative TF-IDF features, and exposes `run_logreg_experiment()` for reuse. |
| `01_dirty_pipeline/code/train_distilbert_dirty.py` | Fine-tunes `distilbert-base-uncased` on NVIDIA CUDA GPU with FP16 (`torch.amp`), VRAM-based batch sizing (`16` for ≤6 GB), automatic OOM batch-halving + gradient accumulation fallback, 10% train-only validation split, and exposes `run_distilbert_experiment()` for reuse. |
| `01_dirty_pipeline/models/logreg_model.joblib` | Saved `scikit-learn` TF-IDF vectorizer + Logistic Regression classifier trained on dirty tweets. |
| `01_dirty_pipeline/models/distilbert/` | Saved Hugging Face fine-tuned DistilBERT weights (`model.safetensors`, `config.json`) and WordPiece tokenizer (`tokenizer.json`, `tokenizer_config.json`) trained on dirty tweets. |
| `01_dirty_pipeline/results/{logreg,distilbert}/metrics.json` | Machine-readable JSON of all evaluation metrics, confusion matrix, hardware/GPU telemetry, timings, and (for LogReg) top 15 features / (for DistilBERT) per-epoch loss history. |
| `01_dirty_pipeline/results/{logreg,distilbert}/metrics_table.csv` | Tabular CSV with `overall` and per-class (`negative`, `neutral`, `positive`) metrics and `TP/FP/FN/TN` counts. |
| `01_dirty_pipeline/results/{logreg,distilbert}/classification_report.txt` | Human-readable summary report with sklearn classification report and manual OvR Specificity table. |
| `01_dirty_pipeline/results/{logreg,distilbert}/predictions.csv` | Row-by-row test predictions (`row_id`, `text`, `true_label`, `pred_label`, `correct`, and predicted class probabilities). |
| `01_dirty_pipeline/results/{logreg,distilbert}/confusion_matrix.png` | Raw count 3×3 confusion matrix heatmap. |
| `01_dirty_pipeline/results/{logreg,distilbert}/confusion_matrix_normalized.png` | Row-normalized 3×3 confusion matrix heatmap (per-class recall percentages). |
| `01_dirty_pipeline/results/distilbert/training_curves.png` | Epoch-by-epoch training loss vs. validation loss plot for dirty DistilBERT. |

### `02_clean_pipeline/` (Preprocessed Data Pipeline)
| File | Purpose |
| --- | --- |
| `02_clean_pipeline/code/clean_data.py` | Modular cleaning pipeline: train-only deduplication (removing conflicting and exact duplicates), missing value dropping/imputation, optional confidence filter (`DROP_LOW_CONFIDENCE=False`), URL/HTML/@mention/whitespace normalization, and model-specific outputs `text_logreg` and `text_bert`. |
| `02_clean_pipeline/data/clean_train.csv` | Cleaned `11,563`-row training split (`149` duplicate/conflicting rows removed) containing both `text_logreg` and `text_bert`. |
| `02_clean_pipeline/data/clean_test.csv` | Cleaned `2,928`-row test split (`0` rows dropped; exact same `row_id`s as `dirty_test.csv`). |
| `02_clean_pipeline/data/cleaning_report.txt` | Audit log detailing exact row/value counts changed by every cleaning step. |
| `02_clean_pipeline/code/train_logreg_clean.py` | Thin wrapper loading `run_logreg_experiment()` from dirty LogReg and executing it on `clean_train.csv` / `clean_test.csv` (`text_logreg` column) with identical hyperparameters. |
| `02_clean_pipeline/code/train_distilbert_clean.py` | Thin wrapper loading `run_distilbert_experiment()` from dirty DistilBERT and executing it on `clean_train.csv` / `clean_test.csv` (`text_bert` column) on GPU with identical hyperparameters. |
| `02_clean_pipeline/models/` & `results/` | Mirror of `01_dirty_pipeline/` artifacts produced from the clean training run. |

### `03_comparison/` & `docs/`
| File | Purpose |
| --- | --- |
| `03_comparison/compare_results.py` | Aggregates all 4 `metrics.json` files and `predictions.csv` files into master tables, dirty→clean improvement deltas, LogReg-vs-DistilBERT gaps, data-leakage overlap counts, 10+10 error-analysis tweets, and 7 charts. |
| `03_comparison/comparison_table.csv` | Flat CSV containing all 4 experiments and all metrics/hardware columns. |
| `03_comparison/comparison_table.md` | Markdown comparison report (master table, per-class metrics, dirty→clean deltas, model-vs-model gaps, data-leakage check, and 20 error-analysis tweets). |
| `03_comparison/charts/*.png` | 7 publication-ready PNGs: `accuracy_comparison.png`, `macro_f1_comparison.png`, `per_class_f1_comparison.png`, `specificity_comparison.png`, `recall_comparison.png`, `training_time_and_gpu_memory.png`, `confusion_matrices_2x2.png`. |
| `docs/METRICS_FORMULAS.md` | Mathematical reference (LaTeX formulas, plain-English meanings, worked examples, multi-class OvR/macro/weighted rules, pitfalls, and ~63% negative class-imbalance majority baseline). |
| `docs/DOCUMENTATION.md` | Full 11-section university presentation report grounded in the real executed numbers, embedded PNG links, top 15 +/- LogReg words, error analysis, and a 10-point class cheat sheet. |

---

## Part 2: Code Architecture (Block-by-Block Summary)

Every Python file in the project is organized into numbered `# --- Block N: ... ---` sections:
1. **`common/check_gpu.py`**: (1) Imports → (2) `torch.cuda.is_available()` check + GPU name/VRAM lookup → (3) `2×2` CUDA `matmul` + `torch.cuda.synchronize()` smoke test.
2. **`common/make_split.py`**: (1) Paths & `SEED=42` → (2) `load_original_with_row_id()` → (3) `make_split()` stratified 80/20 ID export → (4) `build_dirty_datasets()`.
3. **`common/metrics_utils.py`**: (1) Headless `Agg` backend & canonical `LABELS` → (2) `compute_one_vs_rest_stats()` manual `TN/(TN+FP)` specificity → (3) `plot_confusion_matrix()` → (4) `save_training_curves()` → (5) `evaluate_and_save_results()` writing all 6 outputs per experiment.
4. **`01_dirty_pipeline/code/train_logreg_dirty.py`**: (1) Config & `SEED=42` → (2) `set_seeds()` & `extract_top_features()` → (3) `run_logreg_experiment()` (TF-IDF + LogisticRegression on CPU + joblib save) → (4) CLI `main()`.
5. **`01_dirty_pipeline/code/train_distilbert_dirty.py`**: (1) Config (`lr=2e-5`, `USE_FP16=True`) → (2) `set_all_seeds()`, `TweetDataset`, `get_initial_batch_size()` → (3) `_train_with_batch_size()` (DataLoader with `pin_memory=True`, `AdamW`, linear warmup, `GradScaler`, `autocast("cuda")`, 10% train-only validation loop) → (4) `run_distilbert_experiment()` (CUDA guard, tokenizer with `local_files_only` offline fallback, automatic OOM retry halving batch size + doubling accumulation) → (5) GPU test inference, model save, `torch.cuda.empty_cache()` → (6) CLI `main()`.
6. **`02_clean_pipeline/code/clean_data.py`**: (1) Precompiled regexes & `STOPWORDS_KEEP_NEGATIONS` → (2) `remove_train_duplicates()`, `handle_missing_values()`, `filter_low_confidence()` → (3) `clean_text_for_distilbert()` (keeps punctuation/emojis) & `clean_text_for_logreg()` (expands `n't`, strips punctuation & non-negation stopwords) → (4) `run_cleaning()` + `cleaning_report.txt` → (5) CLI `main()`.
7. **`02_clean_pipeline/code/train_logreg_clean.py` & `train_distilbert_clean.py`**: (1) Path setup → (2) `_load_module()` via `importlib` → (3) CLI `main()` auto-cleaning if needed and calling the shared dirty trainer with identical hyperparameters.
8. **`03_comparison/compare_results.py`**: (1) Experiment registry → (2) `load_experiment_metrics()` & `build_master_dataframe()` → (3) Chart generators → (4) `compute_dirty_to_clean_table()`, `compute_model_vs_model_table()`, `check_data_leakage()`, `run_error_analysis()` → (5) `main()`.
9. **`run_all.py`**: (1) Imports & root resolution → (2) fail-fast `run_step()` → (3) CLI flags & 8-stage sequential execution.

---

## Part 3: Full Experimental Report

### 1. Hardware & Execution Environment
- **GPU**: `NVIDIA GeForce RTX 3060 Laptop GPU` (`5.69 GB` VRAM reported by PyTorch / `6144 MiB` in `nvidia-smi`), Driver `620.73.04`, CUDA UMD `13.5`, PyTorch `2.6.0+cu124`.
- **Precision & Memory**: `USE_FP16=True`, `batch_size=16`, `gradient_accumulation_steps=1` (no OOM fallback triggered), peak VRAM allocated: **`1,315.07 MB`** (dirty) and **`1,316.39 MB`** (clean).
- **Total Pipeline Runtime (`run_all.py`)**: **`306.30 s`** (~5.1 minutes).

### 2. Quantitative Results Across All 4 Experiments (`n_test = 2,928`)
| Experiment | Device | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | MCC | Macro Spec | Train Time | Infer Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogReg (Dirty)** | CPU | 0.8009 | 0.6789 | 0.7186 | 0.7871 | 0.6074 | 0.8504 | 6.11 s | 0.10 s |
| **DistilBERT (Dirty)** | CUDA | 0.8296 | 0.7853 | 0.7831 | 0.8313 | 0.6856 | 0.9020 | 89.84 s | 1.29 s |
| **LogReg (Clean)** | CPU | 0.7855 | 0.6572 | 0.6943 | 0.7680 | 0.5748 | 0.8385 | **5.69 s** | **0.09 s** |
| **DistilBERT (Clean)** | CUDA | **0.8340** | **0.7904** | **0.7882** | **0.8348** | **0.6924** | **0.9029** | 84.74 s | 1.11 s |

### 3. Key Findings
1. **DistilBERT (Clean) wins overall**: Beats Clean LogReg by **+4.85 pp Accuracy**, **+9.39 pp Macro F1**, **+13.32 pp Balanced Accuracy**, and **+0.1175 MCC**. Its main strength is balanced recall across `neutral` (`0.7016` vs. `0.4355`) and `positive` (`0.7759` vs. `0.5793`), plus cutting `negative` false positives by >60% (`Negative Specificity: 0.8417` vs. `0.5938`).
2. **Where DistilBERT does not win**: LogReg trains ~15× faster on CPU (`5.69 s` vs. `84.74 s` on GPU), provides transparent per-word coefficients, and achieved slightly higher `Macro Precision` (`0.7932` vs. `0.7821`) and `Negative Recall` (`0.9586` vs. `0.8883`) on dirty data by defaulting heavily toward `negative`.
3. **Why Cleaning Helped DistilBERT (+0.51 pp Macro F1) but Hurt LogReg (-2.43 pp Macro F1)**:
   - `text_bert` kept punctuation (`?`, `!`) and emojis while stripping URLs, HTML entities, `@mention` handle bias, and `149` duplicate/conflicting training rows.
   - `text_logreg` stripped punctuation, `@mentions`, and stopwords, removing key `neutral` question cues (`?`, `why`, `your`), producing **`16` empty test vectors** (`""`), and eliminating the **`74` exact** (`132` near-duplicate) train–test overlaps that inflated dirty LogReg memorization.
4. **Epoch Dynamics**: Both DistilBERT runs reached lowest validation loss at **Epoch 2** (`0.3901` dirty, `0.4022` clean) before slight overfitting at Epoch 3 (`0.4362` / `0.4216`).
