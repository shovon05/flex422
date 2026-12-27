# Software Code Quality Prediction (CSE422 Lab Project)

- **Course:** CSE422 — Artificial Intelligence, BRAC University, Fall 2026
- **Author:** Imtiaz Ahmed Shovon
- **Student ID:** 24101341
- **Section:** 07 · **Lab Group:** 02

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/simplify-viva-ready/CSE422_Project_Notebook.ipynb)

## Overview
This project tests whether eight source-code metrics can predict a software module's quality tier (`Quality_Label`: `Low`, `Medium`, or `High`). It implements five supervised models (**Logistic Regression**, **KNN**, **Decision Tree**, **Gaussian Naive Bayes**, and a **TensorFlow/Keras Sequential Neural Network**), a **Majority Baseline**, and unsupervised **K-means clustering**.

## Dataset
- **File:** `cse422_sec07_labGroup_02.csv` (`1,600` rows, `8` features, `1` target; kept unchanged on disk)
- **Features:** `Lines_of_Code`, `Cyclomatic_Complexity`, `Num_Functions`, `Code_Churn`, `Comment_Density`, `Num_Bugs`, `Has_Unit_Tests` (`Yes`/`No`), `Code_Owner_Experience`
- **Target (`Quality_Label`):** `Low` = `533` (`33.3%`), `Medium` = `501` (`31.3%`), `High` = `566` (`35.4%`)
- **Data issues found:**
  - `80` missing values each in `Lines_of_Code`, `Code_Churn`, and `Comment_Density` (`240` cells across `229` rows)
  - `31` negative `Code_Churn` values (treated as missing under the assumption that churn is non-negative)
  - `0` duplicate rows

## Workflow
1. Load CSV and inspect shape, column types, and summary statistics.
2. EDA: class balance, missing values, histograms, correlation heatmap, and features compared across classes.
3. Check null and duplicate values; replace negative `Code_Churn` with `NaN`.
4. Stratified 70/30 train/test split (`random_state=42`: `1,120` train, `480` test) before fitting anything.
5. Median imputation fitted on training data only.
6. Encoding (`Has_Unit_Tests`: `No→0, Yes→1`; `Quality_Label`: `Low→0, Medium→1, High→2`).
7. Feature selection check on training data (correlation, ANOVA F-score, Chi-square) — kept all 8 features.
8. `StandardScaler` fitted on training data only (used for Logistic Regression, KNN, Neural Network, and K-means; not needed for Decision Tree or Gaussian Naive Bayes).
9. Model training with small cross-validation grids (imputer and scaler inside each CV fold) and Keras `EarlyStopping` on a 20% inner validation split (`896` train / `224` val).
10. Unsupervised K-means clustering (`k = 2..10` elbow and silhouette plots, then `k = 3` compared afterwards with `Quality_Label` via contingency table, ARI, and 2D PCA plot).
11. Evaluation on the 480-row test set (table, bar chart, confusion matrices, and ROC curves).

## Test-Set Results (`n = 480`)

All values are generated directly by [`CSE422_Project_Notebook.ipynb`](CSE422_Project_Notebook.ipynb) and stored in [`artifacts/results.json`](artifacts/results.json).

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.352 | 0.347 | 0.345 | 0.334 | 0.512 |
| KNN | 0.335 | 0.334 | 0.339 | 0.330 | 0.490 |
| Decision Tree | 0.317 | 0.315 | 0.316 | 0.315 | 0.483 |
| Gaussian Naive Bayes | 0.358 | 0.352 | 0.352 | 0.343 | 0.520 |
| **Neural Network** | **0.379** | **0.378** | **0.376** | **0.375** | **0.521** |
| Majority Baseline | 0.354 | 0.118 | 0.333 | 0.174 | 0.500 |

### K-means Summary (Target Removed)
- Best silhouette score across `k = 2..10`: `k = 2` (`0.131`)
- Fixed `k = 3`: silhouette = `0.109`, Adjusted Rand Index (ARI) vs. `Quality_Label` = `-0.0005`

### Conclusion
The **Neural Network** achieves the highest test-set Macro F1 (`0.375`, Accuracy `0.379`, Macro AUC `0.521`). However, **no model beats random guessing in a strong or reliable way**: the Neural Network scored only `0.332` Macro F1 on its inner validation split, its test AUC (`0.521`) is barely above `0.500`, and `182/480` correct predictions is only `12` more than always guessing `High` (`170/480`). Weak correlations, overlapping class distributions, and near-zero K-means ARI show that the predictive signal in these eight metrics is very weak (not that the labels are proven random).

## Repository Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Standalone Colab-ready notebook with plain-English explanations and saved outputs |
| `cse422_sec07_labGroup_02.csv` | Unchanged raw project dataset |
| `artifacts/results.json` | Single JSON file of all computed metrics used by the report and tests |
| `report/CSE422_Project_Report.pdf` | Compiled IEEE journal-format project report |
| `report/latex/` | `main.tex`, auto-generated `generated_metrics.tex`, and 300-dpi `figures/` |
| `VIVA_NOTES.md` | Plain-language step-by-step guide and likely viva Q&A |
| `tests/test_project.py` | Automated checks for dataset facts, metrics, confusion matrices, and report assets |
| `requirements.txt` | Exact tested Python 3.12 package versions |

## How to Run Locally
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CSE422_Project_Notebook.ipynb
pytest -v
```
