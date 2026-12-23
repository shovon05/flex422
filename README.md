# CSE422 Lab Project: Software Code Quality Prediction

**Course:** CSE422 Artificial Intelligence · BRAC University · Fall 2026  
**Section:** 07 · **Lab Group:** 02

## Overview
A group submission evaluating multi-class classification to predict software code-module quality (`Quality_Label`: Low / Medium / High) from eight source-code metrics, alongside an unsupervised K-Means clustering analysis.

- **Dataset:** `cse422_sec07_labGroup_02.csv` (1,600 modules, 8 features + 1 target)
  - Target distribution: Low = 533 (33.3%), Medium = 501 (31.3%), High = 566 (35.4%)
  - Data quality: 80 missing values each in `Lines_of_Code`, `Code_Churn`, and `Comment_Density`; 31 invalid negative `Code_Churn` values; 0 duplicates
- **Pre-processing:** Negative `Code_Churn` treated as missing, median imputation, binary/ordinal encoding, and `StandardScaler` (all fitted on the training set only) after a 70/30 stratified split (`random_state=42`)
- **Models:** Neural Network (TensorFlow/Keras `Sequential`, as in the course Neural Networks lab), Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes, majority-class baseline, and K-Means (`k = 2..10`, evaluated at `k = 3`)
- **Evaluation:** Confusion matrices, macro-averaged accuracy/precision/recall/F1, ROC curves and AUC (with 95% bootstrap CIs), threshold shifting, exact binomial test against majority baseline, and 5-fold cross-validation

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
- **Conclusion:** By macro F1, the Neural Network ranks highest among the five trained models, but its lead is within sampling noise (KNN has a marginally higher test AUC, 0.491 vs 0.489). None of the models outperform the majority-class baseline (0.354; exact binomial test *p* > 0.791 for all models), and both EDA and clustering show near-zero relationship between the input features and `Quality_Label`. The empirical evidence indicates that these features do not carry usable predictive signal for `Quality_Label`.

## Repository Structure
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Complete executed notebook with outputs and plots (EDA, pre-processing, modeling, K-Means, evaluation, conclusion) |
| `cse422_sec07_labGroup_02.csv` | Assigned project dataset |
| `report/CSE422_Project_Report.pdf` | Compiled IEEE-format report |
| `report/latex/` | IEEE-format LaTeX report source (`main.tex`) and figures |
| `requirements.txt` | Python package requirements |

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

The dataset loads automatically from this repository (no manual upload required when the repository is public; if offline or private, the notebook falls back to a Colab file-upload prompt).

### Run Locally
Python 3.10–3.12 is recommended (TensorFlow is required for the neural network).

```bash
git clone https://github.com/shovon05/flex422.git
cd flex422
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook CSE422_Project_Notebook.ipynb
```

All random operations use `random_state = 42` for reproducibility. Re-running the notebook regenerates `figures/` and `results.json` (both excluded via `.gitignore`).
