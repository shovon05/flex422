# Software Code Quality Prediction (CSE422 Project)

**Course:** CSE422 — Artificial Intelligence, BRAC University, Fall 2026  
**Author:** shovon05 · **Section:** 07 · **Lab Group:** 02

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

*(Tip: middle-click or `Cmd`/`Ctrl`+click the badge to open Google Colab in a new tab. GitHub strips `target="_blank"` from README links automatically.)*

---

## Project Overview
This project tests whether eight basic source-code metrics can predict a software module's quality tier (`Quality_Label`: `Low`, `Medium`, or `High`). It runs two complementary tracks on the raw dataset (`cse422_sec07_labGroup_02.csv`, **1,600 modules**, **8 features**, **1 target**):

1. **Supervised Classification:** Trains and tunes five classifiers against a majority-class baseline to predict `Quality_Label`.
2. **Unsupervised Clustering:** Drops `Quality_Label` completely and runs K-means clustering to check whether the raw code metrics naturally form groups matching the quality tiers.

The notebook is committed with its explanations/headings intact and **all pre-saved outputs cleared** (no embedded tables or images). Whenever you click **Run all**, it loads the CSV (local file if present, otherwise live from this GitHub repository, with Colab upload fallback) and computes every table, metric, and plot fresh without saving any files.

---

## How the Code & Pipeline Work
1. **Load & inspect:** Reads `cse422_sec07_labGroup_02.csv` (local disk first, else `https://raw.githubusercontent.com/shovon05/flex422/main/cse422_sec07_labGroup_02.csv`, else Colab upload). Checks shape, column types, missing values (`240` blanks across `229` rows in `Lines_of_Code`, `Code_Churn`, `Comment_Density`), `31` negative `Code_Churn` values (treated as missing under a documented assumption), `0` exact duplicates, summary statistics, and skewness.
2. **EDA & correlation checks:** Plots class balance (`Low`: `533`, `Medium`: `501`, `High`: `566`; `Has_Unit_Tests`: `820` No / `780` Yes), missing values, numeric histograms, feature-by-class boxplots/shares, a Pearson heatmap, and Pearson/Spearman/Kendall target correlations.
3. **Leakage-free preprocessing:** Encodes `Has_Unit_Tests` (`0/1`) and `Quality_Label` (`0/1/2`), performs a **stratified 70/30 split** (`1,120` train / `480` test, `random_state=42`), then fits every downstream step strictly on training data via scikit-learn `ColumnTransformer` + `Pipeline`:
   - Median imputation for the 7 numeric features (`most_frequent` for `Has_Unit_Tests`).
   - Training-only feature selection (ANOVA F-tests for numeric features, chi-square for `Has_Unit_Tests`); keeps all 8 features because none are duplicates or strongly predictive.
   - `StandardScaler` on the 7 continuous numeric features only, leaving binary `Has_Unit_Tests` unscaled (`0/1`) for supervised pipelines (K-means scales all 8 features equally for Euclidean distance).
4. **Tuning & refitting:** Runs 5-fold stratified `GridSearchCV` (`f1_macro`) for classical models inside the pipeline. For the Keras Neural Network, selects architecture strictly by lowest inner `val_loss` (`896` train / `224` val, aligned with `EarlyStopping`) and refits on all `1,120` training rows for `best_epoch`.
5. **Evaluation & diagnostics:** Evaluates on the `480`-row test set (accuracy, macro precision/recall/F1, macro one-vs-rest AUC, per-class `classification_report`, confusion matrices, and ROC curves), plus a train-vs-test overfitting check, 100-shuffle 5-fold `permutation_test_score` diagnostics, and Decision Tree Gini feature importances.

---

## How Each Model Learns
| Model | How It Learns | Selected Settings (CV / Val F1) |
|---|---|---|
| **Logistic Regression** | Fits a linear decision boundary per class by minimizing regularized cross-entropy loss on scaled continuous features + binary `Has_Unit_Tests`. | `alpha=10.0` (`C=0.1`, CV `0.324`) |
| **K-Nearest Neighbors (KNN)** | Lazy learner: memorizes scaled training points and classifies each test module by majority vote of its `K` closest neighbors. | `n_neighbors=21` (CV `0.321`) |
| **Decision Tree** | Recursively splits features (no scaling needed) to reduce Gini impurity at each node until reaching leaf constraints. | `max_depth=None, min_samples_leaf=5` (CV `0.327`) |
| **Gaussian Naive Bayes** | Probabilistic model (no scaling): estimates each feature's class-conditional Gaussian mean/variance assuming feature independence, then applies Bayes' rule. | `default` (CV `0.304`) |
| **Neural Network (Keras)** | Small feedforward MLP (`Dense` ReLU hidden layers + 3-class softmax) trained with Adam (`lr=0.001`) and sparse categorical cross-entropy; selected by `val_loss` and refit on all `1,120` training rows. | `hidden layers=(8,), epochs=40` (val `0.361`) |
| **Majority Baseline** | Dummy classifier that ignores all features and always predicts the most frequent training class (`High`). | `most_frequent` |
| **K-Means (Unsupervised)** | Ignores `Quality_Label`, scales all 8 features, and groups modules into `k` spherical clusters by iteratively minimizing squared Euclidean distance to centroids. | `k=2..10` sweep; inspected at `k=3` |

---

## How Much Did the Models Actually Learn?
### Test-Set Results (`n = 480`; Precision, Recall, F1 are macro averages; AUC is macro OvR)
| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.354 | 0.348 | 0.346 | 0.333 | 0.512 |
| KNN | 0.321 | 0.321 | 0.320 | 0.320 | 0.477 |
| Decision Tree | 0.319 | 0.317 | 0.318 | 0.317 | 0.489 |
| **Gaussian Naive Bayes** | **0.358** | **0.352** | **0.352** | **0.343** | **0.520** |
| Neural Network | 0.308 | 0.291 | 0.302 | 0.289 | 0.481 |
| Majority Baseline | 0.354 | 0.118 | 0.333 | 0.174 | 0.500 |

### Key Takeaway
**Very little predictive signal exists in these eight metrics for `Quality_Label`:**
- **Gaussian Naive Bayes** ranks highest by macro F1 (`0.343`, accuracy `0.358`, AUC `0.520`), getting only **2 more** test modules right than always guessing `High` (`172/480` vs. `170/480`).
- **Overfitting vs. underfitting:** Logistic Regression (`0.336` train vs. `0.333` test F1, gap `0.003`) and Gaussian Naive Bayes (`0.356` vs. `0.343`, gap `0.014`) stay flat near chance on both splits, while the deep Decision Tree memorizes training noise (`0.707` vs. `0.317`, gap `0.391`). KNN (`0.413` vs. `0.320`) and the Neural Network (`0.380` vs. `0.289`) show modest variance gaps.
- **No detectable signal beyond chance:** Label-permutation tests (5-fold CV, 100 shuffles, `f1_macro`) give `p = 0.505` for Logistic Regression (`0.322` vs. null `0.321 ± 0.020`) and `p = 0.703` for Decision Tree (`0.297` vs. null `0.306 ± 0.020`).
- **Weak correlations & overlapping clusters:** Max Pearson `|r| = 0.035`, Spearman `|ρ| = 0.035`, Kendall `|τ| = 0.033`; K-means peaks at silhouette `0.131` (`k = 2`), and `k = 3` gives silhouette `0.109` with ARI = `-0.0005` against `Quality_Label`.
- **Decision Tree Gini importance bias:** High-cardinality continuous features sit above the `1/8 = 0.125` equal-share line (`Comment_Density` `0.202`, `Num_Functions` `0.194`, `Code_Churn` `0.152`, `Cyclomatic_Complexity` `0.144`, `Lines_of_Code` `0.139`), while low-cardinality features fall below (`Code_Owner_Experience` `0.069`, `Num_Bugs` `0.056`, `Has_Unit_Tests` `0.043`) — consistent with Gini split bias rather than generalizable signal.

Overall, the eight supplied metrics carry **very weak predictive signal** for `Quality_Label` (though this does not prove the labels are random).

---

## How to Run
- **Google Colab:** Click the **Open In Colab** badge at the top (middle-click / `Cmd`/`Ctrl`+click for a new tab), then select **Runtime → Run all**. Because Colab does not contain the local CSV, it automatically downloads `cse422_sec07_labGroup_02.csv` directly from this GitHub repository and computes every result live.
- **Local environment:**
  ```bash
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
  Open `CSE422_Project_Notebook.ipynb` in Jupyter or VS Code and run all cells from top to bottom. It uses the local CSV beside it and saves no files.

## Folder Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Leakage-free project notebook with markdown intact and outputs cleared (runs live, saves no files) |
| `cse422_sec07_labGroup_02.csv` | Raw project dataset (unchanged; also fetched directly from GitHub in Colab) |
| `report/CSE422_Project_Report.pdf` | Compiled 6-page IEEE-format project report |
| `report/latex/` | LaTeX source (`main.tex`, `generated_metrics.tex`) and `figures/` |
| `README.md` | Project overview and run instructions |
| `requirements.txt` | Python dependencies for the notebook |
| `.gitignore` | Git ignore rules |
