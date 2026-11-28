# Twitter US Airline Sentiment Analysis: Logistic Regression (TF-IDF) vs. DistilBERT on Dirty vs. Clean Data

**Course / Project Report** — Reproducible Local GPU Machine Learning Experiment

---

## 1. Introduction and Project Objective

Real-world text data collected from social media is rarely ready for machine learning. Tweets contain URLs, `@mentions`, HTML escape sequences, emojis, slang, sarcasm, duplicate posts, missing metadata, and noisy human annotations.

The objective of this project is to conduct a **strictly controlled, reproducible 2 × 2 factorial experiment** comparing:
- **Two Machine Learning Paradigms**:
  1. **Model A (Classic Linear ML)**: TF-IDF + Multinomial Logistic Regression (`scikit-learn`, running on CPU).
  2. **Model B (Pre-trained Transformer)**: Fine-tuned `distilbert-base-uncased` (`transformers` + `PyTorch`, running on an NVIDIA RTX 3060 GPU with CUDA and FP16 mixed precision).
- **Two Data Conditions**:
  1. **Dirty (Raw) Data**: Tweet text fed directly as collected, including URLs, `@mentions`, HTML entities, duplicate tweets, and conflicting labels.
  2. **Clean Data**: Deduplicated training set (zero test-set row drops) with model-appropriate text normalization.

By keeping the **exact same 2,928 test tweets** and **identical hyperparameters** across data versions, every performance difference can be traced directly to either the **algorithm** or the **data cleaning**.

---

## 2. The Dataset & Catalog of "Nasty" Problems

- **Source**: Twitter US Airline Sentiment (Crowdflower / Kaggle, provided locally in `original_data/Tweets.csv`).
- **Size**: **14,640 rows × 15 columns** covering 6 major US airlines: United (3,822), US Airways (2,913), American (2,759), Southwest (2,420), Delta (2,222), and Virgin America (504).
- **Target (`airline_sentiment`)**:
  - `negative`: **9,178** (**62.69%**)
  - `neutral`: **3,099** (**21.17%**)
  - `positive`: **2,363** (**16.14%**)

### Catalog of Real "Nasty" Issues Observed in `Tweets.csv`

| Issue Category | Observed Count / Rate | Real Example from `Tweets.csv` | Why It Hurts ML Models |
| --- | --- | --- | --- |
| **Severe Class Imbalance** | 62.69% negative vs. 16.14% positive | Majority baseline = 62.69% accuracy | Models over-predict `negative`; accuracy becomes misleading. |
| **Missing Values** | `negativereason_gold` (14,608 nulls), `airline_sentiment_gold` (14,600), `tweet_coord` (13,621), `user_timezone` (4,820), `tweet_location` (4,733), `negativereason` (5,462), `negativereason_confidence` (4,118) | Most auxiliary columns are >30%–99% empty | Pipelines using metadata fail or require column dropping / imputation. |
| **Exact & Conflicting Duplicates** | **213** duplicate `text` rows (**188** identical `(text, sentiment)`, **25** conflicting labels across 2+ sentiments) | `'@AmericanAir @Clarkey_19 we done it with 1 truck... No biggie 😄'` labeled both `neutral` (conf 1.0) and `positive` (conf 1.0) | Duplicates split across train/test cause **data leakage**; conflicting labels teach contradictory gradients. |
| **Raw URLs** | **1,173** tweets contain `http://`, `https://`, or `t.co/` links | `'@VirginAmerica Really missed a prime opportunity for Men Without Hats parody, there. https://t.co/mWpG7grEZP'` | High-cardinality random `t.co` hashes bloat TF-IDF vocabulary without generalizable sentiment signal. |
| **@Mentions** | **14,640** tweets (100% contain `@mention`) | `'@VirginAmerica What @dhepburn said.'` | Airline handles (`@united`, `@VirginAmerica`) leak airline-level sentiment priors rather than linguistic sentiment. |
| **HTML Entities** | **720** tweets contain `&amp;`, `&lt;`, `&gt;`, etc. | `'@VirginAmerica it\'s really aggressive to blast obnoxious "entertainment" in your guests\' faces &amp; they have little recourse'` | Raw `&amp;` tokenizes into junk subwords/n-grams (`amp`) instead of `&`. |
| **Unicode Emojis** | **487** tweets contain Unicode emojis | `'I ❤️ flying @VirginAmerica. ☺️👍'` | Stripping punctuation naively destroys emojis that carry pure sentiment. |
| **Noisy Crowdsourced Labels** | **238** tweets have `airline_sentiment_confidence < 0.6` | `'@VirginAmerica plus you\'ve added commercials to the experience... tacky.'` labeled `positive` (confidence `0.3486`) | Label noise caps maximum achievable test accuracy and confuses decision boundaries. |
| **Sarcasm & Negation** | Frequent in customer complaints | `'@AmericanAir still no response from AA. great job guys!'` (`negative`) | Bag-of-words sees `"great"` and `"job"` and predicts `positive`. |

---

## 3. How Each Algorithm Works

### 3.1 Model A: TF-IDF + Logistic Regression (Classic ML, CPU)
1. **Bag of Words & N-Grams**: `TfidfVectorizer(max_features=20000, ngram_range=(1, 2))` splits text into unigrams (`"delayed"`) and bigrams (`"on hold"`), discarding word order beyond 2-word neighbors.
2. **TF-IDF Weighting**: Each term $t$ in document $d$ across corpus $D$ is weighted by Term Frequency × Inverse Document Frequency:
   $$\text{tfidf}(t, d, D) = \text{tf}(t, d) \times \log\left(\frac{1 + |D|}{1 + \text{df}(t)}\right) + 1$$
   Common filler words get down-weighted; distinctive words get boosted.
3. **Multinomial Logistic Regression (Softmax)**: Learns one weight vector $\mathbf{w}_c$ and bias $b_c$ per sentiment class $c \in \{\text{neg}, \text{neu}, \text{pos}\}$:
   $$P(y = c \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_c^\top \mathbf{x} + b_c)}{\sum_{k=1}^{3} \exp(\mathbf{w}_k^\top \mathbf{x} + b_k)}$$
4. **Why It Ignores Context**: The score is purely a linear sum of independent feature weights. `"not good"` only works if the exact bigram `"not good"` appears in the top 20,000 vocabulary; long-range negation (`"not ideal sitting for an hour, but staff is great"`) and sarcasm (`"great job guys!"` after `"no response"`) often fail.

### 3.2 Model B: DistilBERT (`distilbert-base-uncased`, Transformer, GPU)
1. **WordPiece Tokenization**: Breaks words (and rare typos/hashtags) into subword pieces (`[CLS]`, subwords, `[SEP]`), avoiding out-of-vocabulary blind spots.
2. **Input Embeddings + Positional Encoding**: Each token receives a learned semantic embedding **plus** a positional embedding so word order is preserved.
3. **Multi-Head Self-Attention**: Every token attends to every other token in the tweet simultaneously:
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
   This allows `"great"` to attend directly to `"no response"` or `"not"`, resolving negation and sarcasm dynamically in context.
4. **Knowledge Distillation**: DistilBERT is a 6-layer student model (~66M parameters) trained to mimic the 12-layer BERT-base teacher (~110M parameters) via masked-language and cosine-distance distillation losses—retaining ~97% of BERT's accuracy at ~40% smaller size and ~60% faster speed, making it ideal for a 6 GB GPU.
5. **Pre-training vs. Fine-tuning**: Pre-trained on BooksCorpus + English Wikipedia to learn general grammar and semantics, then fine-tuned end-to-end (`lr = 2e-5`, 3 epochs) with a 3-way classification head on the `[CLS]` representation.

### 3.3 Side-by-Side Comparison of the Two Algorithms

| Dimension | TF-IDF + Logistic Regression | DistilBERT (`distilbert-base-uncased`) |
| --- | --- | --- |
| **How text is read** | Sparse vector of unigram/bigram counts weighted by TF-IDF | Dense sequence of WordPiece subword tokens (max length 64) |
| **Word order & context** | Bag-of-words (only local 2-word pairs; misses long-range negation/sarcasm) | Full bidirectional self-attention + positional embeddings |
| **Data requirements** | Performs strongly even on small datasets (thousands of rows) | Benefits from large pre-training; fine-tunes well on ~10k tweets |
| **Training speed** | **5.69–6.11 seconds** (CPU) | **84.74–89.84 seconds** (RTX 3060 GPU, FP16) |
| **Inference speed (2,928 tweets)** | **0.09–0.10 seconds** (CPU) | **1.11–1.29 seconds** (GPU) |
| **Hardware target** | Standard CPU, minimal RAM | NVIDIA CUDA GPU (1.32 GB peak VRAM at batch size 16) |
| **Interpretability** | **High**: exact per-word/bigram weights inspectable directly | **Low**: distributed attention weights across 66M parameters |
| **Robustness to noise** | Sensitive to OOV typos, URLs, and vocabulary fragmentation; sensitive to aggressive stopword removal | Subword tokenization handles typos gracefully; benefits from preserving punctuation/emojis |

---

## 4. Dirty vs. Clean Data & Differential Impact

1. **Split First (`common/make_split.py`)**: Stratified 80/20 split (`seed=42`) into **11,712 train** and **2,928 test** IDs *before* any cleaning to prevent test-set leakage.
2. **Cleaning Steps (`02_clean_pipeline/code/clean_data.py`)**:
   - **Train-Only Deduplication**: Removed **16 conflicting-sentiment texts** (**35 rows**) and **114 exact duplicate rows** from train (`11,712 → 11,563` rows). **0 rows were dropped from test** (`2,928` rows preserved identically).
   - **Missing Values**: Dropped near-empty columns (`tweet_coord`, `airline_sentiment_gold`, `negativereason_gold`); filled `tweet_location` (3,758 train / 935 test), `user_timezone` (3,795 / 973), and `negativereason` (4,280 / 1,093).
   - **Low-Confidence Filter (`DROP_LOW_CONFIDENCE = False`)**: Optional flag kept OFF by default so noisy real-world labels remain part of the benchmark unless explicitly filtered.
   - **URL & HTML Cleaning**: Removed URLs in 921 train / 244 test rows; decoded HTML entities (`&amp;` → `&`) in 579 train / 137 test rows; normalized whitespace.
   - **Model-Specific Text Variants**:
     - `text_bert`: Replaced `@mentions` with `@user` and **kept punctuation and emojis**, because self-attention reads `"!"`, `"???"`, and `"😃"` as sentiment cues.
     - `text_logreg`: Stripped `@mentions`, lowercased, expanded `n't` contractions to `not`, stripped punctuation, and removed English stopwords while **keeping negation words** (`not`, `no`, `never`, `none`, `nothing`, etc.).

**Why Cleaning Affects the Two Models Differently**:
- **DistilBERT** benefited because removing conflicting duplicates, URLs, and HTML artifacts reduced noise while keeping punctuation and emojis intact.
- **Logistic Regression** suffered slightly on `neutral` tweets after cleaning because stripping `@mentions`, punctuation (like `?`), and function stopwords (`why`, `your`, `because` — all top negative features in dirty LogReg!) removed cues separating neutral inquiries from complaints, and left **31 train / 16 test tweets empty** (`""`) after stopword/punctuation removal (forcing majority-class fallback). Meanwhile, removing the 74 exact train-test duplicate overlaps eliminated memorization in the dirty split.

---

## 5. Experimental Setup & Reproducibility

- **Split**: Single stratified 80/20 split on `airline_sentiment` (`random_state=42`), stored in `common/splits/train_ids.csv` (11,712) and `test_ids.csv` (2,928).
- **Validation**: DistilBERT uses an internal 10% stratified validation split from `train` only (`1,172` dirty / `1,157` clean) for epoch loss monitoring; test data is never touched during training.
- **Hyperparameters**:
  - **Logistic Regression**: `TfidfVectorizer(max_features=20000, ngram_range=(1, 2))`, `LogisticRegression(max_iter=1000, class_weight=None, random_state=42)`.
  - **DistilBERT**: `distilbert-base-uncased`, `max_length=64`, `epochs=3`, `learning_rate=2e-5`, `weight_decay=0.01`, linear warmup (10%), `batch_size=16`, `USE_FP16=True`.
- **Determinism**: `random`, `numpy`, `torch`, `torch.cuda` seeded to `42`; `torch.backends.cudnn.deterministic=True`, `benchmark=False`. *(Note: minor non-determinism can still occur across different GPU architectures or CUDA atomic kernels.)*
- **Software Versions**: Python `3.11.18`, `torch 2.6.0+cu124`, `transformers 5.24.1`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.4.6`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `datasets 5.2.0`, `accelerate 1.16.0`.
- **Reproduce Everything**:
  ```bash
  source .venv/bin/activate
  python run_all.py
  ```

---

## 6. Hardware and GPU Details

| Property | Value |
| --- | --- |
| **GPU Model** | NVIDIA GeForce RTX 3060 Laptop GPU |
| **Total VRAM** | 5.69 GB (6,144 MiB) |
| **NVIDIA Driver Version** | 620.73.04 (CUDA UMD 13.5) |
| **PyTorch CUDA Build** | `2.6.0+cu124` (CUDA 12.4) |
| **Mixed Precision (`USE_FP16`)** | `True` (`torch.amp.autocast` + `GradScaler`) |
| **Batch Size Used** | `16` (auto-selected for $\le 6\text{ GB}$ VRAM; OOM fallback never needed) |
| **Peak GPU Memory Allocated** | **1,315.07 MB** (Dirty) / **1,316.39 MB** (Clean) |

**Important Timing Note (CPU vs. GPU)**: Logistic Regression trains on **CPU** (closed-form/L-BFGS optimization over a sparse TF-IDF matrix), whereas DistilBERT fine-tunes **66M neural parameters on GPU**. Comparing 5.7s (CPU) vs. 84.7s (GPU) reflects fundamentally different compute workloads and hardware devices—not an apples-to-apples speed benchmark of the same hardware.

---

## 7. Results (All 4 Experiments on 2,928 Identical Test Tweets)

### 7.1 Overall Performance & Resource Summary

| Experiment | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | MCC | Macro Prec | Macro Rec | Macro Spec | Device | Peak VRAM | Train Time | Infer Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **LogReg (Dirty)** | 0.8009 | 0.6789 | 0.7186 | 0.7871 | 0.6074 | **0.7932** | 0.6789 | 0.8504 | CPU | N/A | 6.11s | 0.10s |
| **DistilBERT (Dirty)** | 0.8296 | 0.7853 | 0.7831 | 0.8313 | 0.6856 | 0.7821 | 0.7853 | 0.9020 | CUDA | 1,315.07 MB | 89.84s | 1.29s |
| **LogReg (Clean)** | 0.7855 | 0.6572 | 0.6943 | 0.7680 | 0.5748 | 0.7687 | 0.6572 | 0.8385 | CPU | N/A | **5.69s** | **0.09s** |
| **DistilBERT (Clean)** | **0.8340** | **0.7904** | **0.7882** | **0.8348** | **0.6924** | 0.7862 | **0.7904** | **0.9029** | CUDA | 1,316.39 MB | 84.74s | 1.11s |

### 7.2 Per-Class Breakdown

| Experiment | Negative (P / R / Spec / F1) | Neutral (P / R / Spec / F1) | Positive (P / R / Spec / F1) |
| --- | --- | --- | --- |
| **LogReg (Dirty)** | 0.8110 / **0.9586** / 0.6249 / 0.8786 | **0.7165** / 0.5177 / **0.9450** / 0.6011 | **0.8521** / 0.5603 / **0.9813** / 0.6760 |
| **DistilBERT (Dirty)** | **0.9071** / 0.8883 / **0.8472** / 0.8976 | 0.6529 / **0.7129** / 0.8982 / 0.6816 | 0.7863 / 0.7548 / 0.9605 / 0.7702 |
| **LogReg (Clean)** | 0.7982 / 0.9569 / 0.5938 / 0.8704 | 0.6801 / 0.4355 / **0.9450** / 0.5310 | 0.8278 / 0.5793 / 0.9768 / 0.6816 |
| **DistilBERT (Clean)** | 0.9046 / 0.8937 / 0.8417 / **0.8991** | 0.6765 / 0.7016 / 0.9099 / **0.6888** | 0.7775 / **0.7759** / 0.9572 / **0.7767** |

### 7.3 Embedded Comparison & Training Charts

![Accuracy Comparison](../03_comparison/charts/accuracy_comparison.png)

![Macro F1 Comparison](../03_comparison/charts/macro_f1_comparison.png)

![Per-Class F1 Comparison](../03_comparison/charts/per_class_f1_comparison.png)

![Specificity Comparison](../03_comparison/charts/specificity_comparison.png)

![Recall Comparison](../03_comparison/charts/recall_comparison.png)

![Training Time and GPU Memory](../03_comparison/charts/training_time_and_gpu_memory.png)

![Side-by-Side Confusion Matrices](../03_comparison/charts/confusion_matrices_2x2.png)

#### DistilBERT Training & Validation Loss Curves

![DistilBERT Dirty Training Curves](../01_dirty_pipeline/results/distilbert/training_curves.png)

![DistilBERT Clean Training Curves](../02_clean_pipeline/results/distilbert/training_curves.png)

*(Note: Both DistilBERT runs reach their lowest validation loss at **Epoch 2** — `0.3901` dirty, `0.4022` clean — before slight overfitting in Epoch 3 as training loss keeps falling to `0.2404` / `0.2464`.)*

---

## 8. Comprehensive Comparison & Analysis

### 8.1 Model vs. Model (DistilBERT vs. Logistic Regression)
- On **Dirty** data, DistilBERT leads by **+2.87 pp Accuracy** (`0.8296` vs. `0.8009`), **+6.45 pp Macro F1** (`0.7831` vs. `0.7186`), **+10.65 pp Balanced Accuracy**, and **+0.0782 MCC**.
- On **Clean** data, DistilBERT's advantage widens to **+4.85 pp Accuracy** (`0.8340` vs. `0.7855`), **+9.39 pp Macro F1** (`0.7882` vs. `0.6943`), **+13.32 pp Balanced Accuracy**, and **+0.1175 MCC**.
- **Where DistilBERT does NOT win**:
  - **Dirty Macro Precision** (`0.7821` vs. LogReg's `0.7932`), **Positive Precision** (`0.7863` vs. `0.8521`), and **Negative Recall** (`0.8883` vs. `0.9586`). Why? LogReg defaults aggressively to `negative` (predicting `negative` 2,169/2,928 times in dirty = 74.1%), so it rarely misses a negative tweet and only predicts `positive` when high-weight keywords like `"thanks"` or `"great"` appear. That yields high `positive` precision at the cost of missing ~44% of real positive tweets!
  - **Training & Inference Time**: LogReg finishes in **5.7–6.1s** on CPU vs. **84.7–89.8s** on GPU for DistilBERT (~15× faster training, ~12× faster inference).

### 8.2 Dirty vs. Clean Impact & Data-Leakage Effect
- **DistilBERT**: Cleaning improved **every** overall metric (`Accuracy +0.44 pp`, `Macro F1 +0.51 pp`, `Balanced Acc +0.51 pp`, `MCC +0.0068`, `Macro Specificity +0.10 pp`) while reducing training time by ~5.1s.
- **Logistic Regression**: Cleaning improved `positive` F1 (`0.6760 → 0.6816`) and `positive` recall (`0.5603 → 0.5793`), but dropped `neutral` F1 (`0.6011 → 0.5310`), pulling overall `Accuracy` down by `-1.54 pp` (`0.8009 → 0.7855`) and `Macro F1` down by `-2.43 pp`.
  - **Why**: (1) **Data-leakage check** found **74 exact** and **132 near-duplicate** test tweets present in `dirty_train.csv` — deduplicating `clean_train.csv` removed easy memorization; (2) stripping `@mentions`, punctuation, and stopwords removed neutral-question cues (`?`, `why`, `your`, `because`) and produced **16 empty test vectors** (`text_logreg == ""`).

### 8.3 Confusion Matrix Patterns & Specificity vs. Accuracy
- Look at `Negative Specificity` (`TN / (TN + FP)` for `negative`):
  - **LogReg (Dirty / Clean)**: only **0.6249 / 0.5938** — meaning LogReg falsely labels **37.5%–40.6% of non-negative tweets as negative** (410 and 444 false negatives out of 1,093 non-negative test tweets)!
  - **DistilBERT (Dirty / Clean)**: **0.8472 / 0.8417** — cutting false-negative over-prediction by more than half (only 167 and 173 FP).
- This explains why Accuracy alone (`0.80` vs. `0.83`) hides how much better DistilBERT separates `neutral` and `positive` from the dominant `negative` class (`Balanced Accuracy: 0.7904 vs. 0.6572`).

### 8.4 Interpretability: Top 15 Positive & Negative Words Learned by Logistic Regression

| Rank | Dirty Top Positive (weight) | Clean Top Positive (weight) | Dirty Top Negative (weight) | Clean Top Negative (weight) |
| ---: | --- | --- | --- | --- |
| 1 | `thanks` (5.72) | `thanks` (5.23) | `not` (3.90) | `not` (4.94) |
| 2 | `great` (5.08) | `thank` (5.02) | `no` (3.59) | `hours` (3.62) |
| 3 | `thank` (3.70) | `great` (4.88) | `delayed` (3.56) | `delayed` (3.51) |
| 4 | `awesome` (3.64) | `awesome` (3.67) | `hours` (3.11) | `no` (3.43) |
| 5 | `love` (3.55) | `love` (3.60) | `your` (2.70) | `hold` (3.21) |
| 6 | `thank you` (3.24) | `best` (3.11) | `cancelled` (2.59) | `worst` (3.14) |
| 7 | `amazing` (3.16) | `amazing` (3.05) | `why` (2.58) | `hour` (3.08) |
| 8 | `best` (2.53) | `thx` (2.63) | `worst` (2.49) | `hrs` (2.72) |
| 9 | `thx` (2.49) | `appreciate` (2.48) | `delay` (2.39) | `nothing` (2.57) |
| 10 | `the best` (2.32) | `kudos` (2.12) | `hour` (2.32) | `delay` (2.43) |
| 11 | `appreciate` (2.26) | `happy` (2.12) | `on hold` (2.27) | `cancelled` (2.41) |
| 12 | `good` (2.23) | `good` (2.10) | `nothing` (2.14) | `luggage` (2.38) |
| 13 | `excellent` (1.84) | `excellent` (2.10) | `hold` (2.12) | `bag` (2.27) |
| 14 | `thanks for` (1.78) | `not wait` (1.99) | `again` (2.07) | `customers` (2.25) |
| 15 | `wonderful` (1.74) | `wonderful` (1.99) | `because` (2.05) | `lost` (2.20) |

Notice two compelling patterns:
1. Keeping negations during cleaning paid off: `"not wait"` (from `"can't wait"` / `"cannot wait"`) entered Clean Top Positive (#14, `1.99`), while `"not"` stayed #1 Negative (`4.94`).
2. Removing stopwords shifted Dirty's generic complaint words (`"your"`, `"why"`, `"because"`) out of Clean Top Negative and replaced them with concrete airline failure nouns (`"luggage"`, `"bag"`, `"customers"`, `"lost"`, `"hrs"`).

---

## 9. Error Analysis (Clean Pipeline Test Tweets)

### 9.1 Where Logistic Regression Failed and DistilBERT Succeeded (Sarcasm, Negation & Context)

| `row_id` | True | LogReg Pred | DistilBERT Pred | Tweet Text & Why |
| ---: | --- | --- | --- | --- |
| **13268** | `negative` | `positive` | `negative` | `@AmericanAir still no response from AA. great job guys!` — **Sarcasm**: LogReg sees `"great"` (+4.88); DistilBERT understands `"still no response"` overrides `"great job"`. |
| **7589** | `positive` | `negative` | `positive` | `@JetBlue yup we know, not your fault, just not ideal sittin for over an hour but as always your staff is great!` — **Complex Negation + Contrast**: Two `"not"`s and `"hour"` trigger LogReg negative, while DistilBERT attends to `"not your fault ... staff is great!"`. |
| **7738** | `positive` | `negative` | `positive` | `@JetBlue on the plane now! Hopefully no longer at the mercy of the playlist! Thanks!` — `"no"` pulls LogReg negative; DistilBERT reads `"no longer"` + `"Thanks!"` correctly. |
| **142** | `neutral` | `positive` | `neutral` | `@VirginAmerica Can you find us a flt out of LAX that is sooner than midnight on Monday? That would be great customer service 😃` — Polite request framed with `"great"`; DistilBERT recognizes the question structure as `neutral`. |
| **2750** | `negative` | `neutral` | `negative` | `@united Why haven't you released a travel advisory for IAD for tomorrow????!!!!!!!!` — Punctuation (`????!!!!!!!!`) preserved in `text_bert` signals clear frustration to DistilBERT, whereas LogReg lost punctuation. |

### 9.2 Where DistilBERT Failed and Logistic Regression Succeeded

| `row_id` | True | LogReg Pred | DistilBERT Pred | Tweet Text & Why |
| ---: | --- | --- | --- | --- |
| **6464** | `negative` | `negative` | `positive` | `@SouthwestAir thanks! I expected a wait... Just not that long. :)` — Subtle backhanded complaint with `"thanks!"` and `":)"` fools DistilBERT into `positive`, whereas LogReg's strong `"not"` + `"wait"` weights catch `negative`. |
| **3702** | `negative` | `negative` | `positive` | `@united thanks! Makes sense. Just annoying that it can't be determined better.` — Polite opening `"thanks! Makes sense."` outweighs `"annoying"` in DistilBERT's attention. |
| **12367** | `neutral` | `neutral` | `negative` | `@AmericanAir please can you tell me why DFW has a weather advisory and RDU does not? the entire state of NC has shut down from ice &amp; snow!` — DistilBERT reads `"shut down from ice & snow!"` as negative tone; Crowdflower annotated it as a neutral factual question. |
| **13579** | `neutral` | `neutral` | `negative` | `@AmericanAir Hello ! I cannot register for my tomorrow flight from Paris to Las Vegas "This feature is currently unavailable" appears ?` — Polite troubleshooting inquiry labeled `neutral` by annotators, predicted `negative` by DistilBERT due to `"cannot"` / `"unavailable"`. |
| **13755** | `positive` | `positive` | `neutral` | `@AmericanAir Thanks! Are they really open 3.30 am - 7 pm every day? Any way to check they are open before going all the way there? Thanks.` — Dual question marks make DistilBERT hedge to `neutral`, while two `"Thanks"` push LogReg to `positive`. |

*(See [03_comparison/comparison_table.md](../03_comparison/comparison_table.md) for the complete 10 + 10 tweet lists.)*

---

## 10. Conclusion, Limitations & Future Work

- **Overall Winner**: **DistilBERT (Clean)** wins on **Accuracy (`0.8340`)**, **Macro F1 (`0.7882`)**, **Weighted F1 (`0.8348`)**, **Balanced Accuracy (`0.7904`)**, **MCC (`0.6924`)**, and **Macro Specificity (`0.9029`)**.
- **Did Cleaning Help?** Yes for **DistilBERT** (`+0.51 pp` Macro F1, `+0.44 pp` Accuracy, `+0.0068` MCC, faster training), because removing duplicates/URLs/HTML entities while keeping punctuation and emojis matched transformer strengths. For **Logistic Regression**, aggressive cleaning (stopword + `@mention` + punctuation removal) actually **dropped Macro F1 (`0.7186 → 0.6943`)**, mostly because `neutral` recall fell from `51.8%` to `43.6%`, 16 test tweets became empty strings, and 74 exact duplicates in the dirty split were removed from training.
- **Trade-Offs**:
  - **DistilBERT**: Best minority-class recall and contextual understanding (sarcasm/negation), at the cost of GPU requirement (~1.32 GB VRAM), ~15× slower training (`84.7s` vs. `5.7s`), and lower interpretability.
  - **Logistic Regression**: Instant CPU training (`5.7s`), transparent feature weights, and high `positive` precision (`0.83–0.85`), at the cost of poor `neutral` recall (`0.44–0.52`) and heavy majority-class bias (`Negative Specificity ~0.59–0.62`).
- **Limitations**: Single 80/20 split (rather than 5-fold CV), single English airline dataset, crowdsourced noisy labels (238 low-confidence tweets, 25 conflicting duplicates), and fixed default hyperparameters (epoch 2 had slightly lower validation loss than epoch 3).
- **Future Work**: Test `class_weight="balanced"` for LogReg, preserve punctuation/question marks (`?`) and skip stopword removal for LogReg cleaning, add early stopping at epoch 2 for DistilBERT, or evaluate `DROP_LOW_CONFIDENCE=True` and `roberta-base` / `cardiffnlp/twitter-roberta-base-sentiment`.

---

## 11. "How to Explain This in Class" Cheat Sheet

1. **The Imbalance Trap**: Never trust accuracy alone here—62.7% of tweets are `negative`, so a model that blindly guesses `negative` every time already scores 62.7% accuracy with 0.00 MCC. That's why we emphasize **Macro F1**, **Balanced Accuracy**, **MCC**, and **Negative Specificity**.
2. **Same Test Set, Fair Comparison**: We split the data 80/20 *before* cleaning (`seed=42`) and never dropped test rows, so all 4 models were graded on the exact same 2,928 tweets.
3. **Why DistilBERT Beat LogReg**: Bag-of-words adds independent word weights, so `"great job guys!"` after `"still no response"` fools LogReg into predicting `positive`. DistilBERT's self-attention reads the whole sentence together (`Macro F1: 0.788` vs. `0.694`).
4. **Cleaning Isn't One-Size-Fits-All**: Cleaning helped DistilBERT (`0.783 → 0.788` Macro F1) because we kept emojis and punctuation. Aggressive stopword/punctuation removal hurt LogReg (`0.719 → 0.694` Macro F1) because neutral tweets rely on question marks and function words (`why`, `your`), and 16 test tweets became empty!
5. **The Leakage Discovery**: 74 test tweets (and 132 near-duplicates) also existed in the dirty training set—meaning dirty scores get a slight artificial boost from memorization.
6. **Specificity Tells the Real Story**: LogReg's `Negative Specificity` is only ~60% (it mislabels ~40% of neutral/positive tweets as negative), whereas DistilBERT reaches ~84–85%.
7. **Hardware & FP16**: DistilBERT ran locally on an RTX 3060 (6 GB VRAM) using FP16 mixed precision, peaking at only **1.32 GB VRAM** and finishing 3 epochs in **~85 seconds**.
8. **CPU vs. GPU Timing Caveat**: LogReg took 5.7s on CPU vs. 84.7s on GPU for DistilBERT—not a direct hardware race, because LogReg optimizes a sparse linear model while DistilBERT updates 66M deep transformer weights.
9. **Best Epoch Insight**: DistilBERT's validation loss bottomed out at Epoch 2 (`~0.39–0.40`) before creeping up slightly in Epoch 3, showing classic fine-tuning overfitting after 2 passes.
10. **Bottom Line**: Use **TF-IDF + LogReg** when you need explainable feature weights in 5 seconds on a CPU; use **DistilBERT** when minority-class recall (`neutral`/`positive`), sarcasm handling, and overall F1 (+9.4 pp) matter.
