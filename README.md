# Software Code Quality Prediction Using Supervised Classifiers and K-Means Clustering

**Course:** CSE422 — Artificial Intelligence, BRAC University, Fall 2026  
**Author:** shovon05  
**Section:** 07 · **Lab Group:** 02

## Project Aim
Reviewing every software module manually is slow in large codebases. This project tests whether eight basic source-code metrics can predict a discrete three-class quality label (`Quality_Label`: `Low`, `Medium`, or `High`). It trains and compares five supervised classifiers against a simple majority-class baseline, and also removes the target label to run unsupervised K-means clustering.

## Dataset
- **File:** `cse422_sec07_labGroup_02.csv` (unchanged raw dataset)
- **Size:** `1,600` rows, `8` input features, `1` target column (`Quality_Label`)
- **Features:**
  - Numeric: `Lines_of_Code`, `Cyclomatic_Complexity`, `Num_Functions`, `Code_Churn`, `Comment_Density`, `Num_Bugs`, `Code_Owner_Experience`
  - Categorical (binary): `Has_Unit_Tests` (`No`: `820`, `Yes`: `780`)
- **Target (`Quality_Label`):** `Low`: `533` (`33.3%`), `Medium`: `501` (`31.3%`), `High`: `566` (`35.4%`)
- **Observed data issues:**
  - `80` missing values each in `Lines_of_Code`, `Code_Churn`, and `Comment_Density` (`240` blank cells across `229` rows)
  - `31` negative values in `Code_Churn` (lowest `-64.28`)
  - `0` exact duplicate rows

## Step-by-Step Workflow
1. **Load and inspect:** Load `cse422_sec07_labGroup_02.csv` from local disk first, then fall back to GitHub (and only use Colab upload when running inside Google Colab). Display a data preview (first five rows), column types, missing counts, unique values, split numeric summary tables (`count/mean/std/min` and `25%/50%/75%/max`), and a skewness table.
2. **Exploratory data analysis (EDA):** Plot class balance and missing values, numeric histograms in compact `1×2` pairs (plus one single-panel plot for the seventh numeric feature), boxplots and unit-test shares across classes, a Pearson correlation heatmap, and a table comparing Pearson, Spearman, and Kendall correlations with ordinal-mapped `Quality_Label` (`0/1/2`).
3. **Null and duplicate check:** Work on a copy of the data, verify `0` exact duplicates, and treat the `31` negative `Code_Churn` entries as missing (`NaN`) under the assumption that code churn should be non-negative.
4. **Encoding:** Map `Has_Unit_Tests` (`No → 0`, `Yes → 1`) and `Quality_Label` (`Low → 0`, `Medium → 1`, `High → 2`).
5. **Stratified train/test split:** Split 70/30 (`1,120` training rows, `480` test rows) with `random_state=42`, stratified on the original `Quality_Label` so both splits keep matching class proportions.
6. **Feature selection (training data only):** Impute missing values using training medians inside a `ColumnTransformer`, then compute ANOVA F-test p-values (numeric features), a chi-square p-value (`Has_Unit_Tests`), and Pearson `|r|` with the target to check non-monotonic class differences. Keep all 8 features because none duplicate each other and none show strong individual signal.
7. **Feature scaling (training data only):** Inside `ColumnTransformer`, apply `StandardScaler` only to the 7 continuous numeric features while leaving binary `Has_Unit_Tests` unscaled as `0/1` for supervised models (confirming numeric mean `0.00` / std `1.00` and binary mean `0.49` / std `0.50`). Scale all 8 features for Euclidean-distance K-means.
8. **Supervised model training and tuning (training data only):** Use 5-fold stratified cross-validation (`GridSearchCV`, scored by macro F1) with preprocessing inside a `Pipeline` so each fold learns its own imputation/scaling. Use version-safe `LogisticRegression` (`alpha` on scikit-learn 1.10+, `C` on older Colab builds). For the Keras Neural Network, select architecture by lowest inner `val_loss` (`896` inner train / `224` inner val, aligned with `EarlyStopping`), record `best_epoch`, and refit on all `1,120` training rows before test evaluation.
9. **Unsupervised K-means clustering:** Drop `Quality_Label`, impute and scale all 8 features without labels, inspect elbow (inertia) and silhouette curves for `k = 2..10`, then run `k = 3` and compare cluster IDs with true labels afterwards via a contingency table, Adjusted Rand Index (ARI), and a 2D PCA plot.
10. **Evaluation and diagnostics (test set):** Score all five classifiers and the Majority Baseline on accuracy, macro precision, macro recall, macro F1, and macro one-vs-rest AUC; print per-class `classification_report` tables; plot a grouped bar chart, paired `1×2` confusion matrices, and macro-averaged ROC curves; and run a train-vs-test overfitting check, 100-shuffle 5-fold `permutation_test_score` diagnostics, and a tuned Decision Tree Gini feature-importance table/chart.

## Test-Set Results (`n = 480`)
Precision, recall, and F1 are **macro averages**; AUC is **macro one-vs-rest**.

| Model | Accuracy | Precision | Recall | F1 | AUC | Selected Settings (CV / Val F1) |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.354 | 0.348 | 0.346 | 0.333 | 0.512 | `alpha=10.0` (`0.324`) |
| KNN | 0.321 | 0.321 | 0.320 | 0.320 | 0.477 | `n_neighbors=21` (`0.321`) |
| Decision Tree | 0.319 | 0.317 | 0.318 | 0.317 | 0.489 | `max_depth=None, min_samples_leaf=5` (`0.327`) |
| **Gaussian Naive Bayes** | **0.358** | **0.352** | **0.352** | **0.343** | **0.520** | `default` (`0.304`) |
| Neural Network | 0.308 | 0.291 | 0.302 | 0.289 | 0.481 | `hidden layers=(8,), epochs=40` (`0.361`) |
| Majority Baseline | 0.354 | 0.118 | 0.333 | 0.174 | 0.500 | always predicts `High` |

### Unsupervised K-means & Signal Diagnostics
- **K-means:** Best silhouette across `k = 2..10`: `0.131` (at `k = 2`); fixed `k = 3`: silhouette `0.109`, ARI vs. `Quality_Label` = `-0.0005`.
- **Train-vs-test overfitting check:** Logistic Regression (`0.336` train vs. `0.333` test F1, gap `+0.003`) and Gaussian Naive Bayes (`0.356` vs. `0.343`, gap `+0.014`) stay flat near chance; Decision Tree memorizes noise (`0.707` vs. `0.317`, gap `+0.391`); KNN (`0.413` vs. `0.320`) and Neural Network (`0.380` vs. `0.289`) show modest variance gaps.
- **Label-permutation tests (5-fold CV, 100 shuffles, `f1_macro`):** Logistic Regression observed `0.322` vs. null `0.321 ± 0.020` (`p = 0.505`); Decision Tree observed `0.297` vs. null `0.306 ± 0.020` (`p = 0.703`).
- **Decision Tree feature importance (Gini, `max_depth=None, min_samples_leaf=5`, test acc. `0.319`):** High-cardinality continuous metrics sit above the `1/8 = 0.125` equal-share baseline (`Comment_Density` `0.202`, `Num_Functions` `0.194`, `Code_Churn` `0.152`, `Cyclomatic_Complexity` `0.144`, `Lines_of_Code` `0.139`), while low-cardinality features sit well below (`Code_Owner_Experience` `0.069`, `Num_Bugs` `0.056`, `Has_Unit_Tests` `0.043`) — consistent with high-cardinality Gini split bias rather than strong generalizable signal.

## What the Results Mean
**Gaussian Naive Bayes** ranks highest by test-set macro F1 (`0.343`, accuracy `0.358`, macro AUC `0.520`), predicting only `2` more test rows correctly than always guessing `High` (`172/480` vs. `170/480`). **No model beats random guessing in a strong or reliable way**:
- All ROC curves hug the random diagonal (macro AUC `0.477–0.520`).
- Linear and rank correlations are very weak (max Pearson `|r| = 0.035`, Spearman `|ρ| = 0.035`, Kendall `|τ| = 0.033`), classes overlap heavily in boxplots and 2D PCA, and K-means clusters do not align with labels (`ARI = -0.0005`).
- Non-significant permutation tests and flat train-vs-test scores for Logistic Regression and Gaussian Naive Bayes show the low accuracy reflects weak predictive signal in the data rather than a pipeline bug.

Overall, the eight supplied metrics carry **very weak predictive signal** for `Quality_Label`. This finding does not prove that the labels are random.

## Limitations
- **Weak feature signal and missing domain context:** Exact units for `Code_Churn` and `Code_Owner_Experience`, the timing of `Num_Bugs`, and the labeling rubric for `Quality_Label` are not documented with the CSV.
- **Negative `Code_Churn` assumption:** Treating negative churn values as missing is an assumption; a different sign convention (such as net change) could be interpreted differently.
- **Finite sample size:** With `480` test rows, small gaps of a few percentage points can easily arise from sampling variation.
- **K-means geometry:** K-means looks for compact spherical clusters, so low silhouette scores rule out crisp spherical separation rather than every possible nonlinear pattern.
- **Report PNG figures:** The figures inside `report/latex/figures/` are saved static assets for LaTeX compilation; the notebook itself saves no files and displays fresh plots inline when executed.

## How to Run
### Google Colab (Recommended)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

1. Click the badge above (or upload `CSE422_Project_Notebook.ipynb` to Google Colab).
2. Select **Runtime → Run all**. The notebook checks local disk first, then fetches `cse422_sec07_labGroup_02.csv` from GitHub, and only prompts for a manual upload if running in Colab without download access.

### Local Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Open `CSE422_Project_Notebook.ipynb` in Jupyter or VS Code and run all cells from top to bottom. All outputs are saved in the notebook with zero warnings and zero errors.

## Folder Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Executed, leakage-free project notebook (saves no files) |
| `cse422_sec07_labGroup_02.csv` | Raw project dataset |
| `report/CSE422_Project_Report.pdf` | Compiled IEEE-format project report |
| `report/latex/` | LaTeX source (`main.tex`, `generated_metrics.tex`) and `figures/` |
| `README.md` | Project documentation and instructions |
| `requirements.txt` | Python packages required by the notebook |
| `.gitignore` | Git ignore rules |
