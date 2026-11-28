# Evaluation Metrics & Formulas Reference

This document defines every evaluation metric used across the four experiments (`Logistic Regression` and `DistilBERT` on `Dirty` and `Clean` data), including plain-English intuition, exact mathematical formulas, worked numerical examples, multi-class extensions, and failure modes.

---

## 1. Confusion Matrix (and One-vs-Rest Decomposition)

### Plain-English Meaning
A confusion matrix is a table comparing the model's **predicted labels** (columns) against the **true labels** (rows). Correct predictions sit on the main diagonal; every off-diagonal cell reveals a specific mistake (for example, predicting `negative` when the tweet was actually `neutral`).

### Binary Form & One-vs-Rest Multi-Class Extraction
In a binary task with Positive (`+`) and Negative (`-`) classes:
- **TP (True Positive)**: True `+`, predicted `+`.
- **FN (False Negative)**: True `+`, predicted `-` (missed positive).
- **FP (False Positive)**: True `-`, predicted `+` (false alarm).
- **TN (True Negative)**: True `-`, predicted `-`.

For a $K$-class problem ($K = 3$: `negative`, `neutral`, `positive`), let $C$ be the $K \times K$ confusion matrix where $C_{i,j}$ is the count of samples with true class $i$ predicted as class $j$, and $N = \sum_{i,j} C_{i,j}$. For any single class $c \in \{1,\dots,K\}$ treated in a **one-vs-rest (OvR)** manner ("class $c$" vs. "not class $c$"):

$$
\text{TP}_c = C_{c,c}, \qquad
\text{FP}_c = \sum_{i \neq c} C_{i,c}, \qquad
\text{FN}_c = \sum_{j \neq c} C_{c,j}, \qquad
\text{TN}_c = N - (\text{TP}_c + \text{FP}_c + \text{FN}_c)
$$

### Worked Numerical Example
Suppose we evaluate $N = 100$ tweets across 3 classes:

| True \ Predicted | negative | neutral | positive | Row Total (Support) |
| --- | ---: | ---: | ---: | ---: |
| **negative** | **55** | 4 | 1 | 60 |
| **neutral** | 6 | **12** | 2 | 20 |
| **positive** | 3 | 2 | **15** | 20 |
| **Column Total** | 64 | 18 | 18 | **100** |

For class `positive`:
- $\text{TP}_{\text{pos}} = 15$
- $\text{FP}_{\text{pos}} = 1 + 2 = 3$
- $\text{FN}_{\text{pos}} = 3 + 2 = 5$
- $\text{TN}_{\text{pos}} = 100 - (15 + 3 + 5) = 77$

### Row-Normalized Confusion Matrix
Dividing each row by its true support turns counts into per-class recall rates:

$$
\tilde{C}_{i,j} = \frac{C_{i,j}}{\sum_{k=1}^{K} C_{i,k}}
$$

### When It Is Misleading
Raw counts alone can look deceptively small or large on imbalanced datasets: 10 errors in `positive` (out of 20) is a 50% error rate, whereas 10 errors in `negative` (out of 60) is only 16.7%. Always inspect the **row-normalized** matrix alongside raw counts.

---

## 2. Accuracy

### Plain-English Meaning
The fraction of all test tweets that the model classified correctly.

### Formula
Binary:

$$
\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}
$$

Multi-class:

$$
\text{Accuracy} = \frac{\sum_{c=1}^{K} C_{c,c}}{N}
$$

### Worked Example
From the $100$-tweet matrix above:

$$
\text{Accuracy} = \frac{55 + 12 + 15}{100} = \frac{82}{100} = 0.8200 \text{ (82.0\%)}
$$

### When It Is Misleading
Accuracy is heavily biased toward the majority class. A trivial classifier that ignores the tweet text entirely can still score high accuracy if one class dominates (see Section 10).

---

## 3. Precision

### Plain-English Meaning
Out of all tweets the model *predicted* as class $c$, how many actually belonged to class $c$? Precision measures trustworthiness of positive predictions (low false alarms).

### Formula
$$
\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}
$$

### Worked Example
For `positive` above ($\text{TP}=15, \text{FP}=3$):

$$
\text{Precision}_{\text{pos}} = \frac{15}{15 + 3} = \frac{15}{18} = 0.8333
$$

### Multi-Class Extension
Computed one-vs-rest per class, then combined via **macro** or **weighted** averaging (Section 7).

### When It Is Misleading
A model can achieve $1.00$ precision by being ultra-conservative and predicting a class only once when completely certain, while missing 95% of real examples (terrible recall).

---

## 4. Recall (Sensitivity / True Positive Rate)

### Plain-English Meaning
Out of all tweets that *truly belong* to class $c$, how many did the model successfully catch?

### Formula
$$
\text{Recall}_c = \text{Sensitivity}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}
$$

### Worked Example
For `positive` above ($\text{TP}=15, \text{FN}=5$):

$$
\text{Recall}_{\text{pos}} = \frac{15}{15 + 5} = \frac{15}{20} = 0.7500
$$

### Multi-Class Extension
Computed per class from row $c$ of the confusion matrix, then averaged (macro recall equals Balanced Accuracy; weighted recall equals Accuracy).

### When It Is Misleading
A model that predicts `negative` for *every* tweet achieves $\text{Recall}_{\text{neg}} = 1.00$, while having terrible precision and zero recall on all other classes.

---

## 5. Specificity (True Negative Rate)

### Plain-English Meaning
Out of all tweets that do **not** belong to class $c$, how many did the model correctly *avoid* labeling as class $c$? Because scikit-learn has no built-in multi-class specificity function, our `common/metrics_utils.py` computes it manually from the confusion matrix via one-vs-rest.

### Formula
$$
\text{Specificity}_c = \frac{\text{TN}_c}{\text{TN}_c + \text{FP}_c}
$$

### Worked Example
For `positive` above ($\text{TN}=77, \text{FP}=3$):

$$
\text{Specificity}_{\text{pos}} = \frac{77}{77 + 3} = \frac{77}{80} = 0.9625
$$

For `negative` ($\text{TP}=55, \text{FP}=9, \text{FN}=5, \text{TN}=31$):

$$
\text{Specificity}_{\text{neg}} = \frac{31}{31 + 9} = \frac{31}{40} = 0.7750
$$

### Multi-Class Extension
Computed one-vs-rest per class, then averaged equally (Macro Specificity) or weighted by support (Weighted Specificity).

### When It Is Misleading
For a rare minority class (e.g., 16% `positive`), $\text{TN}_c$ is huge (84% of the dataset). Even a random or weak model can look like it has 90%+ specificity simply because most tweets are not `positive`. Notice how `Specificity_neg` ($0.7750$) is much more sensitive to false-negative over-prediction!

---

## 6. F1-Score

### Plain-English Meaning
The **harmonic mean** of Precision and Recall for class $c$. Unlike a simple arithmetic average, the harmonic mean punishes extreme imbalance between precision and recall—both must be high to get a high F1.

### Formula
$$
\text{F1}_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c} = \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}
$$

### Worked Example
For `positive` ($\text{Precision}=0.8333$, $\text{Recall}=0.7500$):

$$
\text{F1}_{\text{pos}} = \frac{2 \times 15}{2 \times 15 + 3 + 5} = \frac{30}{38} = 0.7895
$$

### Multi-Class Extension
Computed per class, then aggregated with Macro F1 or Weighted F1.

### When It Is Misleading
F1 ignores $\text{TN}_c$ completely, and weights Precision and Recall equally even in applications where one error type costs more than the other.

---

## 7. Macro vs. Weighted Averaging

### Plain-English Meaning
- **Macro average**: Computes the metric separately for each class and gives **every class equal weight** ($1/K$), regardless of how many samples exist.
- **Weighted average**: Weights each class's metric by its true support $N_c$ (how frequent that class is in the test set).

### Formulas
For any per-class metric $M_c$ (Precision, Recall, Specificity, or F1) with class supports $N_c$ and $N = \sum_{c=1}^{K} N_c$:

$$
M_{\text{macro}} = \frac{1}{K} \sum_{c=1}^{K} M_c, \qquad
M_{\text{weighted}} = \sum_{c=1}^{K} \frac{N_c}{N} M_c
$$

### Worked Example
Using our 3-class example with supports $N_{\text{neg}}=60$, $N_{\text{neu}}=20$, $N_{\text{pos}}=20$ and per-class F1 scores:
- $\text{F1}_{\text{neg}} = \frac{2(55)}{2(55)+9+5} = \frac{110}{124} = 0.8871$
- $\text{F1}_{\text{neu}} = \frac{2(12)}{2(12)+6+8} = \frac{24}{38} = 0.6316$
- $\text{F1}_{\text{pos}} = 0.7895$

Then:

$$
\text{Macro F1} = \frac{0.8871 + 0.6316 + 0.7895}{3} = 0.7694
$$

$$
\text{Weighted F1} = 0.60(0.8871) + 0.20(0.6316) + 0.20(0.7895) = 0.8165
$$

### When Each Is Misleading
- **Weighted F1** can hide failure on minority classes (`neutral` and `positive`) because `negative` makes up ~63% of the weight.
- **Macro F1** can over-emphasize an ultra-tiny noisy class if one class has only a handful of samples (though here `neutral` has 21.2% and `positive` has 16.1%, making Macro F1 essential).

---

## 8. Balanced Accuracy

### Plain-English Meaning
The average recall across all classes—equivalent to asking: *"If every sentiment class were equally common, what accuracy would this model achieve?"*

### Formula
$$
\text{Balanced Accuracy} = \frac{1}{K} \sum_{c=1}^{K} \text{Recall}_c = \frac{1}{K} \sum_{c=1}^{K} \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}
$$

### Worked Example
From the $100$-tweet matrix:
- $\text{Recall}_{\text{neg}} = 55/60 = 0.9167$
- $\text{Recall}_{\text{neu}} = 12/20 = 0.6000$
- $\text{Recall}_{\text{pos}} = 15/20 = 0.7500$

$$
\text{Balanced Accuracy} = \frac{0.9167 + 0.6000 + 0.7500}{3} = 0.7556
$$

Notice it is $0.7556$ instead of the overall accuracy of $0.8200$ because minority-class recall is lower.

### When It Is Misleading
Balanced accuracy ignores **Precision** (false alarms). Two models with identical per-class recalls have identical balanced accuracy even if one produces far fewer false positives.

---

## 9. Matthews Correlation Coefficient (MCC)

### Plain-English Meaning
A correlation coefficient between true and predicted labels ranging from $-1$ (total disagreement) through $0$ (random guessing / majority-class constant prediction) to $+1$ (perfect prediction). It is widely considered one of the single best summaries for imbalanced classification because it accounts for **all four** cells (TP, TN, FP, FN) simultaneously.

### Formulas
Binary:

$$
\text{MCC} = \frac{\text{TP}\cdot\text{TN} - \text{FP}\cdot\text{FN}}{\sqrt{(\text{TP}+\text{FP})(\text{TP}+\text{FN})(\text{TN}+\text{FP})(\text{TN}+\text{FN})}}
$$

Multi-class ($R_K$ statistic / Gorodkin generalization), with $c = \sum_k C_{k,k}$ total correct, $N$ total samples, $t_k = \sum_j C_{k,j}$ true count of class $k$, and $p_k = \sum_i C_{i,k}$ predicted count of class $k$:

$$
\text{MCC} = \frac{c \cdot N - \sum_{k=1}^{K} p_k t_k}{\sqrt{\left(N^2 - \sum_{k=1}^{K} p_k^2\right)\left(N^2 - \sum_{k=1}^{K} t_k^2\right)}}
$$

### Worked Example
Using our $100$-tweet matrix ($N=100, c=82$):
- True totals $t = [60, 20, 20]$, $\sum t_k^2 = 3600 + 400 + 400 = 4400$
- Predicted totals $p = [64, 18, 18]$, $\sum p_k^2 = 4096 + 324 + 324 = 4744$
- $\sum p_k t_k = 64(60) + 18(20) + 18(20) = 3840 + 360 + 360 = 4560$

$$
\text{MCC} = \frac{82 \times 100 - 4560}{\sqrt{(10000 - 4744)(10000 - 4400)}} = \frac{3640}{\sqrt{5256 \times 5600}} = \frac{3640}{5425.27} = 0.6709
$$

### When It Is Misleading
If a model never predicts one class ($p_k = 0$), MCC can drop sharply, and if *all* predictions fall into one class, the denominator becomes $0$ (defined as $\text{MCC} = 0$). Unlike F1, MCC treats every class symmetrically without specifying a single "positive" focus.

---

## 10. What Class Imbalance (~63% Negative) Means for Accuracy

In `Tweets.csv` (14,640 tweets total):
- `negative`: **9,178** tweets (**62.69%**)
- `neutral`: **3,099** tweets (**21.17%**)
- `positive`: **2,363** tweets (**16.14%**)

### Majority-Class Dummy Baseline
Consider a useless "dummy" classifier that ignores every word in the tweet and **always predicts `negative`**:
- **Accuracy**: **62.69%** (gets nearly two-thirds right without reading anything!)
- **Recall**: `negative` = $1.00$, `neutral` = $0.00$, `positive` = $0.00$
- **Balanced Accuracy**: $\frac{1 + 0 + 0}{3} = \mathbf{33.33\%}$
- **Macro F1**: $\frac{0.7707 + 0 + 0}{3} = \mathbf{25.69\%}$
- **Macro Specificity**: `negative` = $0.00$, `neutral` = $1.00$, `positive` = $1.00 \implies \mathbf{66.67\%}$
- **MCC**: $\mathbf{0.0000}$ (zero predictive skill!)

**Takeaway**: Accuracy alone starts at a **62.69% floor**. A model reaching 78% accuracy only improves 15.3 percentage points over guessing `negative` every time—and could still be weak on `neutral` and `positive`. That is why our project evaluates **Macro F1**, **Balanced Accuracy**, **MCC**, **per-class F1**, and **one-vs-rest Specificity** alongside Accuracy.
