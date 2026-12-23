# CSE422 Lab Project: Software Code Quality Prediction

**Course:** CSE422 Artificial Intelligence · BRAC University · Fall 2026  
**Section:** 07 · **Lab Group:** 02

## Overview
This project explores whether common source-code metrics can predict a module's quality tier (`Quality_Label`: *Low*, *Medium*, or *High*). Alongside five supervised classifiers, we also drop the labels and run K-Means clustering to see whether the metrics form natural groups on their own.

- **Dataset:** `cse422_sec07_labGroup_02.csv` (1,600 code modules, 8 features + 1 target)
  - Class split: *Low* = 533 (33.3%), *Medium* = 501 (31.3%), *High* = 566 (35.4%)
  - Data quality: 80 missing values each in `Lines_of_Code`, `Code_Churn`, and `Comment_Density`; 31 negative `Code_Churn` entries (impossible for change volume); 0 duplicates
- **Pre-processing:** Stratified 70/30 split (`random_state = 42`) done *before* fitting anything. Negative `Code_Churn` values are recoded as missing, imputed with the training-set median, categoricals are encoded, and features are standardized with `StandardScaler`.
- **Models:** Neural Network (TensorFlow/Keras `Sequential`), Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes, a majority-class baseline, and unsupervised K-Means (`k = 2..10`, evaluated at `k = 3`).
- **Evaluation:** Confusion matrices, macro-averaged accuracy, precision, recall, F1, ROC curves and AUC (with 95% bootstrap CIs), threshold sensitivity, exact binomial tests against the majority baseline, and five-fold cross-validation.

## Key Results (Held-Out Test Set, *n* = 480)
| Model | Accuracy | Precision | Recall | Macro F1 | AUC | 5-Fold CV Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.269 | 0.250 | 0.263 | 0.250 | 0.467 | 0.338 |
| KNN | 0.323 | 0.323 | 0.323 | 0.317 | 0.491 | 0.336 |
| Decision Tree | 0.317 | 0.299 | 0.310 | 0.296 | 0.471 | 0.339 |
| Naive Bayes | 0.296 | 0.291 | 0.291 | 0.286 | 0.463 | 0.339 |
| Neural Network (Keras) | 0.338 | 0.330 | 0.332 | 0.325 | 0.489 | 0.349 |
| Dummy (majority) | 0.354 | 0.118 | 0.333 | 0.174 | 0.500 | 0.354 |

- **K-Means (`k = 3`, unsupervised):** Silhouette = 0.109, ARI = −0.0005, NMI = 0.0006, matched accuracy = 0.349.
- **Takeaway:** The Neural Network ranks highest among the five trained models by macro F1 (0.325), while KNN edges it slightly on test AUC (0.491 vs. 0.489). Both gaps sit well inside sampling noise. None of the classifiers beat the 0.354 majority-class baseline (*p* ≥ 0.791 across all models), and both EDA and clustering confirm that these eight metrics carry very little usable signal for predicting `Quality_Label`.

## Repository Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Executed notebook with saved outputs and plots (EDA, pre-processing, modeling, K-Means, evaluation, conclusion) |
| `cse422_sec07_labGroup_02.csv` | Project dataset (1,600 modules, 9 columns) |
| `report/CSE422_Project_Report.pdf` | Compiled 5-page IEEE-format report |
| `report/latex/` | LaTeX source (`main.tex`) and 300-dpi report figures |
| `requirements.txt` | Python dependencies |

---

## Quick Run & Links (For Evaluation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

| Resource | Link |
|---|---|
| Interactive Notebook (Google Colab) | [Open in Google Colab](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb) |
| Notebook on GitHub (saved outputs) | [CSE422_Project_Notebook.ipynb](https://github.com/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb) |
| IEEE Report (PDF) | [report/CSE422_Project_Report.pdf](https://github.com/shovon05/flex422/blob/main/report/CSE422_Project_Report.pdf) |
| IEEE Report LaTeX Source | [report/latex/main.tex](https://github.com/shovon05/flex422/blob/main/report/latex/main.tex) |
| Dataset (Direct CSV Download) | [cse422_sec07_labGroup_02.csv](https://raw.githubusercontent.com/shovon05/flex422/main/cse422_sec07_labGroup_02.csv) |

### Run in Google Colab (One-Click)
1. Click **Open In Colab** above.
2. Select **Runtime → Run all**.

The dataset downloads automatically from this repository (with a manual file-upload fallback if the repo is private or offline).

### Run Locally
Python 3.10–3.12 is recommended (TensorFlow is needed for the neural network).

```bash
git clone https://github.com/shovon05/flex422.git
cd flex422
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook CSE422_Project_Notebook.ipynb
```

All random operations use `random_state = 42` for reproducibility. Re-running the notebook writes `figures/` and `results.json` at the repo root (both git-ignored).
