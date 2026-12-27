# Software Code Quality Prediction

**Course:** CSE422 — Artificial Intelligence, BRAC University, Fall 2026  
**Author:** Imtiaz Ahmed Shovon (ID: 24101341)  
**Section:** 07 · **Lab Group:** 02

## Overview
This submission evaluates whether eight source-code metrics can predict a discrete three-tier quality label (`Quality_Label`: `Low`, `Medium`, or `High`) using five supervised classifiers (Logistic Regression, KNN, Decision Tree, Gaussian Naive Bayes, and a TensorFlow/Keras Sequential Neural Network), a Majority Baseline, and unsupervised K-means clustering.

## Dataset
- **File:** `cse422_sec07_labGroup_02.csv` (`1,600` modules, `8` features, `1` target)
- **Features:** `Lines_of_Code`, `Cyclomatic_Complexity`, `Num_Functions`, `Code_Churn`, `Comment_Density`, `Num_Bugs`, `Has_Unit_Tests` (`Yes`/`No`), `Code_Owner_Experience`
- **Target (`Quality_Label`):** `Low` (`533`), `Medium` (`501`), `High` (`566`)

## Running in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

1. Open the notebook via the badge above (or upload `CSE422_Project_Notebook.ipynb` to Google Colab).
2. Run **Runtime → Run all**. The notebook loads `cse422_sec07_labGroup_02.csv` automatically from GitHub and prompts for a manual upload if downloading is unavailable.

For local execution, install the dependencies listed in `requirements.txt` and run the notebook in Jupyter.

## Folder Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Executable code-only project notebook |
| `cse422_sec07_labGroup_02.csv` | Raw project dataset |
| `report/CSE422_Project_Report.pdf` | Compiled IEEE-format project report |
| `report/latex/` | LaTeX source (`main.tex`, `generated_metrics.tex`) and `figures/` |
| `README.md` | Project overview and instructions |
| `requirements.txt` | Python packages required by the notebook |
| `.gitignore` | Git ignore rules |
