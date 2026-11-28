# ✈️ Twitter US Airline Sentiment: Classic ML vs. Transformer on Dirty vs. Clean Data

A reproducible university machine learning project comparing **Logistic Regression (TF-IDF, CPU)** and **DistilBERT (`distilbert-base-uncased`, NVIDIA CUDA GPU)** on both the raw ("dirty") and preprocessed ("clean") versions of the Twitter US Airline Sentiment dataset.

> **Bottom Line:** DistilBERT (Clean) wins across all major metrics — **83.4% Accuracy**, **0.788 Macro F1**, **0.692 MCC** — but Logistic Regression trains in **5.7 seconds on CPU** and provides fully transparent feature weights. Cleaning helped the transformer but *hurt* the linear model.

---

## 📋 Table of Contents

- [Dataset Overview](#dataset-overview)
- [Experiment Design](#experiment-design)
- [Algorithm Comparison](#algorithm-comparison)
- [Results Summary](#results-summary)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [GPU Setup & Troubleshooting](#gpu-setup--troubleshooting)
- [Reproducibility](#reproducibility)
- [Documentation](#documentation)

---

## 📊 Dataset Overview

| Property | Value |
| --- | --- |
| **Source** | Twitter US Airline Sentiment (Crowdflower / Kaggle) |
| **File** | `original_data/Tweets.csv` (untouched copy) |
| **Rows** | **14,640** tweets about 6 US airlines |
| **Target** | `airline_sentiment` — 3 classes |
| **Split** | Stratified 80/20 → **11,712 train** / **2,928 test** (seed 42) |

### Class Distribution (Imbalanced)

| Class | Count | Percentage |
| ---: | ---: | ---: |
| `negative` | 9,178 | **62.69%** |
| `neutral` | 3,099 | 21.17% |
| `positive` | 2,363 | 16.14% |

> [!WARNING]
> A model that blindly predicts `negative` every time would score **62.7% accuracy** with **0.00 MCC**. This is why we evaluate using Macro F1, Balanced Accuracy, MCC, and per-class Specificity — not just accuracy.

### Catalog of "Nasty" Data Issues

| Issue | Count / Rate | Impact on ML |
| --- | --- | --- |
| **Severe class imbalance** | 62.7% negative | Models over-predict `negative`; accuracy is misleading |
| **Exact & conflicting duplicates** | 213 duplicate texts (25 conflicting labels) | Data leakage across train/test; contradictory gradients |
| **Raw URLs** | 1,173 tweets | High-cardinality `t.co` hashes bloat TF-IDF vocabulary |
| **@Mentions** | 100% of tweets | Airline handles leak airline-level priors, not linguistic sentiment |
| **HTML entities** | 720 tweets (`&amp;`, `&lt;`, etc.) | Tokenize into junk subwords (`amp`) |
| **Unicode emojis** | 487 tweets | Carry pure sentiment — naive punctuation stripping destroys them |
| **Noisy labels** | 238 tweets with confidence < 0.6 | Cap maximum achievable accuracy |
| **Sarcasm & negation** | Frequent | Bag-of-words sees `"great"` and predicts positive in `"great job guys!"` after `"no response"` |
| **Near-empty columns** | `tweet_coord` (93% null), `*_gold` (99%+ null) | Pipelines using metadata fail without column dropping |

---

## 🔬 Experiment Design

A **2 × 2 factorial experiment**: 2 models × 2 data versions = **4 experiments**, all evaluated on the **exact same 2,928 test tweets**.

```
                    ┌──────────────┐    ┌──────────────┐
                    │  Dirty Data  │    │  Clean Data  │
  ┌─────────────┐   ├──────────────┤    ├──────────────┤
  │   LogReg    │   │ Experiment 1 │    │ Experiment 3 │
  │  (TF-IDF)   │   │   CPU, 6.1s  │    │   CPU, 5.7s  │
  └─────────────┘   └──────────────┘    └──────────────┘
  ┌─────────────┐   ┌──────────────┐    ┌──────────────┐
  │ DistilBERT  │   │ Experiment 2 │    │ Experiment 4 │
  │   (GPU)     │   │  GPU, 89.8s  │    │  GPU, 84.7s  │
  └─────────────┘   └──────────────┘    └──────────────┘
```

**Key Controls:**
- **Same split**: Stratified 80/20, `seed=42`, split *before* any cleaning
- **Same test set**: All 2,928 test tweets are identical across all 4 experiments (zero test rows dropped during cleaning)
- **Same hyperparameters**: Identical between dirty and clean versions, so the **only variable is the data**

---

## 🤖 Algorithm Comparison

### Model A: TF-IDF + Logistic Regression (Classic ML, CPU)

1. **TF-IDF Vectorization**: `TfidfVectorizer(max_features=20000, ngram_range=(1,2))` — converts text into sparse unigram/bigram feature vectors weighted by term importance
2. **Multinomial Logistic Regression**: Learns one weight vector per class and classifies via softmax over linear scores
3. **Limitation**: Pure bag-of-words — `"not good"` only works if the exact bigram exists in the vocabulary; long-range negation and sarcasm often fail

### Model B: DistilBERT (Transformer, GPU)

1. **WordPiece Tokenization**: Breaks words into subword pieces, avoiding out-of-vocabulary blind spots for typos and hashtags
2. **Self-Attention**: Every token attends to every other token — `"great"` can attend to `"no response"` to resolve sarcasm
3. **Pre-trained Knowledge**: 66M parameters pre-trained on English Wikipedia + BooksCorpus, then fine-tuned on our airline tweets (3 epochs, lr=2e-5, FP16 mixed precision)
4. **GPU**: Runs on CUDA with automatic batch size selection (16 for ≤6 GB VRAM) and OOM fallback

| Dimension | TF-IDF + Logistic Regression | DistilBERT |
| --- | --- | --- |
| **Context understanding** | Bag-of-words (misses sarcasm, long-range negation) | Full bidirectional self-attention |
| **Training time** | **5.7–6.1 seconds** (CPU) | 84.7–89.8 seconds (GPU) |
| **Inference (2,928 tweets)** | **0.09–0.10 seconds** | 1.11–1.29 seconds |
| **Hardware** | Standard CPU | NVIDIA CUDA GPU (1.32 GB peak VRAM) |
| **Interpretability** | **High**: exact per-word weights | Low: distributed across 66M parameters |
| **Robustness to noise** | Sensitive to OOV, URLs, vocabulary fragmentation | Subword tokenization handles typos gracefully |

---

## 📈 Results Summary

### Overall Performance (2,928 Identical Test Tweets)

| Experiment | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | MCC | Train Time | Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LogReg (Dirty) | 0.8009 | 0.6789 | 0.7186 | 0.7871 | 0.6074 | 6.11s | CPU |
| DistilBERT (Dirty) | 0.8296 | 0.7853 | 0.7831 | 0.8313 | 0.6856 | 89.84s | CUDA |
| LogReg (Clean) | 0.7855 | 0.6572 | 0.6943 | 0.7680 | 0.5748 | 5.69s | CPU |
| **DistilBERT (Clean)** | **0.8340** | **0.7904** | **0.7882** | **0.8348** | **0.6924** | 84.74s | CUDA |

### Per-Class F1 Scores

| Experiment | Negative F1 | Neutral F1 | Positive F1 |
| --- | ---: | ---: | ---: |
| LogReg (Dirty) | 0.8786 | 0.6011 | 0.6760 |
| DistilBERT (Dirty) | 0.8976 | 0.6816 | 0.7702 |
| LogReg (Clean) | 0.8704 | 0.5310 | 0.6816 |
| **DistilBERT (Clean)** | **0.8991** | **0.6888** | **0.7767** |

### GPU & Memory Usage (DistilBERT)

| Property | Dirty Run | Clean Run |
| --- | --- | --- |
| Batch Size | 16 | 16 |
| FP16 Mixed Precision | ✅ Enabled | ✅ Enabled |
| Peak GPU Memory | 1,315.07 MB | 1,316.39 MB |
| OOM Fallback Triggered | No | No |

---

## 🔑 Key Findings

### 1. DistilBERT Wins Overall
DistilBERT (Clean) is the best model across **all major metrics**: +4.85 pp Accuracy, +9.39 pp Macro F1, +13.32 pp Balanced Accuracy, and +0.1175 MCC vs. LogReg (Clean).

### 2. Cleaning Helped DistilBERT but Hurt LogReg
- **DistilBERT**: Cleaning improved *every* metric (Accuracy +0.44 pp, Macro F1 +0.51 pp, MCC +0.0068)
- **LogReg**: Cleaning **dropped** Macro F1 by −2.43 pp and Accuracy by −1.54 pp

**Why the difference?**
- DistilBERT benefited from removing duplicates, URLs, and HTML while **keeping punctuation and emojis** intact
- LogReg suffered because stripping @mentions, punctuation (like `?`), and stopwords removed cues that separate neutral questions from complaints, and left **16 test tweets completely empty**

### 3. Data Leakage Discovered
**74 exact** and **132 near-duplicate** test tweets overlapped with `dirty_train.csv`. Deduplication in the clean pipeline removed this memorization advantage, explaining part of LogReg's dirty → clean performance drop.

### 4. Specificity Tells the Real Story
LogReg's `Negative Specificity` is only **~60%** — it mislabels ~40% of non-negative tweets as negative. DistilBERT reaches **~84%**, cutting false over-prediction by more than half.

### 5. Sarcasm & Negation Are the Differentiator
LogReg sees `"great job guys!"` and predicts positive; DistilBERT reads `"still no response from AA. great job guys!"` and correctly predicts negative. See the full error analysis in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md#9-error-analysis-clean-pipeline-test-tweets).

### 6. CPU vs. GPU: Different Worlds
LogReg trains in **5.7s on CPU**; DistilBERT takes **84.7s on GPU**. This is not an apples-to-apples speed benchmark — LogReg optimizes a sparse linear model while DistilBERT updates 66M deep transformer weights.

---

## 📁 Project Structure

```text
airline_sentiment_project/
├── README.md                           ← You are here
├── requirements.txt                    ← Python dependencies (excluding PyTorch)
├── run_all.py                          ← End-to-end pipeline orchestrator (8 stages)
├── .gitignore                          ← Git exclusions for generated files
├── original_data/
│   └── Tweets.csv                      ← Untouched copy of the raw dataset
├── common/
│   ├── check_gpu.py                    ← Verifies PyTorch + CUDA + VRAM, runs test tensor op
│   ├── make_split.py                   ← Stratified 80/20 train/test split (seed 42)
│   ├── metrics_utils.py                ← Shared metrics: manual OvR specificity, plots, JSON/CSV export
│   └── splits/                         ← Generated: train_ids.csv, test_ids.csv
├── 01_dirty_pipeline/
│   ├── data/                           ← Generated: dirty_train.csv, dirty_test.csv
│   ├── code/
│   │   ├── train_logreg_dirty.py       ← TF-IDF + LogReg on raw text (CPU)
│   │   └── train_distilbert_dirty.py   ← DistilBERT fine-tuning on raw text (GPU, FP16)
│   ├── models/                         ← Saved .joblib (LogReg) and safetensors (DistilBERT)
│   └── results/
│       ├── logreg/                     ← metrics.json, confusion_matrix.png, predictions.csv, ...
│       └── distilbert/                 ← Same + training_curves.png
├── 02_clean_pipeline/
│   ├── data/                           ← Generated: clean_train.csv, clean_test.csv, cleaning_report.txt
│   ├── code/
│   │   ├── clean_data.py               ← Modular cleaning: dedup, URLs, @mentions, HTML, stopwords
│   │   ├── train_logreg_clean.py       ← TF-IDF + LogReg on cleaned text (CPU)
│   │   └── train_distilbert_clean.py   ← DistilBERT on cleaned text (GPU, FP16)
│   ├── models/
│   └── results/
│       ├── logreg/
│       └── distilbert/
├── 03_comparison/
│   ├── compare_results.py              ← Aggregates all 4 experiments, generates charts & error analysis
│   ├── comparison_table.csv            ← All metrics in one CSV
│   ├── comparison_table.md             ← Markdown-formatted comparison
│   └── charts/                         ← 7 comparison charts (bar charts, confusion matrices, timing)
└── docs/
    ├── DOCUMENTATION.md                ← Full 11-section project report with analysis & error examples
    └── METRICS_FORMULAS.md             ← Every metric: formula (LaTeX), worked example, failure modes
```

### Generated Charts in `03_comparison/charts/`

| Chart | What It Shows |
| --- | --- |
| `accuracy_comparison.png` | Grouped bar chart of Accuracy across all 4 experiments |
| `macro_f1_comparison.png` | Grouped bar chart of Macro F1 |
| `per_class_f1_comparison.png` | Per-class (neg/neu/pos) F1 scores side by side |
| `recall_comparison.png` | Per-class Recall comparison |
| `specificity_comparison.png` | Per-class Specificity (manual OvR) comparison |
| `training_time_and_gpu_memory.png` | Training time and peak GPU VRAM bar chart |
| `confusion_matrices_2x2.png` | 2×2 grid of all 4 confusion matrices |

---

## ⚙️ Installation

### Prerequisites

- **Python** 3.10–3.12 (tested with 3.11.18)
- **NVIDIA GPU** with CUDA support (tested on RTX 3060 Laptop, 6 GB VRAM)
- **NVIDIA driver** ≥ 525.60 with CUDA ≥ 12.1 support

### Step 1: Create Virtual Environment

```bash
cd airline_sentiment_project
python3.11 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install CUDA-Enabled PyTorch

> [!IMPORTANT]
> Do **NOT** install CPU-only PyTorch. Check your CUDA version with `nvidia-smi` (top-right corner) and install the matching wheel.

```bash
# For CUDA 12.4 (works with RTX 3060 + CUDA 12.x/13.x drivers)
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Step 3: Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify GPU Access

```bash
python common/check_gpu.py
```

This script prints PyTorch version, CUDA version, GPU name, total VRAM, and runs a test tensor multiplication on the GPU. It **exits with an error** if CUDA is unavailable — it will never silently fall back to CPU.

---

## 🚀 How to Run

### Full Pipeline (Recommended)

```bash
python run_all.py
```

This executes all 8 stages in order:
1. GPU check → 2. Data split → 3. Dirty LogReg → 4. Dirty DistilBERT → 5. Data cleaning → 6. Clean LogReg → 7. Clean DistilBERT → 8. Comparison

**Expected total time:** ~5 minutes on RTX 3060 (6 GB), ~300 seconds observed.

### Optional Flags

| Flag | Effect |
| --- | --- |
| `--quick` | Fast smoke test: `max_length=48`, 2,000-row stratified subset, 2 epochs. **Never use for final results.** |
| `--no-fp16` | Disable FP16 mixed precision for DistilBERT |
| `--drop-low-confidence` | Drop train rows with `airline_sentiment_confidence < 0.6` during cleaning |

### Run Individual Scripts

Every script resolves paths relative to the project root:

```bash
python common/check_gpu.py
python common/make_split.py
python 01_dirty_pipeline/code/train_logreg_dirty.py
python 01_dirty_pipeline/code/train_distilbert_dirty.py
python 02_clean_pipeline/code/clean_data.py
python 02_clean_pipeline/code/train_logreg_clean.py
python 02_clean_pipeline/code/train_distilbert_clean.py
python 03_comparison/compare_results.py
```

---

## 🔧 GPU Setup & Troubleshooting

### 1. Arch Linux Driver / Library Version Mismatch

If `nvidia-smi` fails with `Failed to initialize NVML: Driver/library version mismatch`:

```bash
# Check installed packages vs. loaded kernel module
pacman -Q | grep -i nvidia
cat /proc/driver/nvidia/version
```

Align both the kernel driver (`nvidia-open-dkms` or `nvidia-dkms`) and userspace utilities (`nvidia-utils`) to the **same version**, rebuild initramfs if needed, and **reboot**.

### 2. CUDA Version Mismatch Between PyTorch and Driver

- `nvidia-smi` top-right `CUDA Version: XX.Y` = maximum CUDA supported by your driver
- Install a PyTorch CUDA wheel (`cu121`, `cu124`, `cu126`) with version ≤ driver's CUDA version
- Verify:
  ```bash
  python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
  ```

### 3. Out-of-Memory (CUDA OOM) on 6 GB GPUs

The DistilBERT scripts automatically:
- Pick `batch_size=16` when VRAM ≤ 6 GB (32 for ≥ 8 GB)
- Enable FP16 mixed precision (`torch.amp`)
- Call `torch.cuda.empty_cache()` between experiments
- **Auto-retry** on OOM: halve `batch_size` and double `gradient_accumulation_steps` to preserve effective batch size

> [!TIP]
> Close GPU-heavy background apps (Chrome hardware acceleration, local LLMs, compositors) before training if VRAM is tight.

### 4. Monitor GPU Usage Live

```bash
watch -n 1 nvidia-smi
```

---

## 🔒 Reproducibility

| Aspect | Detail |
| --- | --- |
| **Random seeds** | `random`, `numpy`, `torch`, `torch.cuda` all set to **42** |
| **cuDNN** | `deterministic=True`, `benchmark=False` |
| **Data split** | Single stratified 80/20 on `airline_sentiment`, `random_state=42` |
| **Split ordering** | Split performed *before* any cleaning to prevent data leakage |
| **Test set** | Same 2,928 tweets in all 4 experiments (zero test rows dropped) |
| **Hyperparameters** | Identical between dirty and clean versions |

### Software Versions Used

| Package | Version |
| --- | --- |
| Python | 3.11.18 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 5.24.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| datasets | 5.2.0 |
| accelerate | 1.16.0 |

> [!NOTE]
> Minor run-to-run differences can occur on GPU due to non-deterministic CUDA atomic operations, even with all seeds fixed and cuDNN determinism enabled.

---

## 📖 Documentation

| Document | Contents |
| --- | --- |
| [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) | Full 11-section project report: dataset analysis, algorithm explanations, cleaning pipeline details, results tables, per-class breakdowns, embedded charts, error analysis with real tweet examples, interpretability (top 15 LogReg features), conclusions, and "how to explain this in class" cheat sheet |
| [docs/METRICS_FORMULAS.md](docs/METRICS_FORMULAS.md) | Every evaluation metric with: plain-English meaning, LaTeX formula, worked numerical example, multi-class extension (OvR, macro, weighted), and when it is misleading. Covers: confusion matrix, accuracy, precision, recall, specificity, F1, balanced accuracy, MCC |

---

## 📄 License

This project uses the [Twitter US Airline Sentiment dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (Crowdflower, CC BY-NC-SA 4.0). This project code is for educational purposes.
