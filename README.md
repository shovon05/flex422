# CSE422 Lab Project: Software Code Quality Prediction (Flex422)

**Course:** CSE422 Artificial Intelligence · BRAC University · Fall 2026  
**Section:** 07 · **Lab Group:** 02  
**Author / Handle:** `shovon05`

## Overview
This study evaluates whether eight supplied source-code metrics can predict a module's ordered quality tier (`Quality_Label`: *Low* = 0 < *Medium* = 1 < *High* = 2) using the five required supervised classifiers (**Logistic Regression**, **KNN**, **Decision Tree**, **Gaussian Naive Bayes**, and a **TensorFlow/Keras Sequential Neural Network**), three chance baselines, and separate unsupervised **K-Means** clustering experiments.

- **Dataset:** `cse422_sec07_labGroup_02.csv` (`1,600` modules, `8` predictors + `1` target; unchanged on disk)
  - SHA-256: `e29be916638c2f14126e89a65f342cde977860743600486ddf9220cf0d6abc2c`
  - Class distribution: *Low* = `533` (`33.3%`), *Medium* = `501` (`31.3%`), *High* = `566` (`35.4%`)
  - Raw data audit: `240` missing cells across `229` incomplete rows; `31` negative `Code_Churn` values (`258` incomplete rows after recoding); `0` exact duplicates; `0` conflicting predictor-only duplicates
  - Provenance: supplier, unit definitions, `Num_Bugs` timing, and `Quality_Label` rubric are **UNKNOWN** (see [`docs/DATA_CARD.md`](docs/DATA_CARD.md)).
- **Revised Methodology (Leakage-Free Nested CV):**
  - Historical 70/30 stratified split (`random_state = 42`, `1,120` dev / `480` exposed test) is preserved for archival comparison only; the 480-row test split is **no longer an untouched holdout** because v0 used it to pick a winner.
  - All EDA diagnostics, 500-permutation signal tests, `Code_Churn`/`Num_Bugs` sensitivity checks, `F0`–`F5` feature ablation, `3×3` nested stratified CV tuning (**primary metric: `f1_macro`**), fold-safe Keras early stopping (`3` finalist seeds), paired bootstrap CIs (`2,000` replicates), McNemar + Holm tests, ordinal metrics, learning curves, and error analysis run strictly inside the **1,120-row development split**.
  - All learned preprocessing fits strictly inside each training fold; binary `Has_Unit_Tests` remains `0/1`; Decision Tree skips scaling.

## Key Revised Results (Development Nested 3×3 CV OOF, *n* = 1,120)

All values below are generated programmatically from [`artifacts/results.json`](artifacts/results.json).

### Default vs. Tuned (Shared Nested Outer Folds)
| Model | Default F1 | Tuned F1 (± SD) | Tuning Δ | Tuned Acc. | Tuned Bal. Acc. | Δ vs. Best Dummy | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.328 | 0.328 ± 0.014 | -0.001 | 0.340 | 0.335 | -0.005 | 0.2 |
| **KNN** | 0.310 | 0.346 ± 0.014 | +0.036 | 0.346 | 0.346 | +0.014 | 1.0 |
| Decision Tree | 0.290 | 0.331 ± 0.029 | +0.042 | 0.356 | 0.349 | -0.001 | 1.8 |
| Naive Bayes | 0.337 | 0.329 ± 0.009 | -0.009 | 0.342 | 0.337 | -0.004 | 0.3 |
| Neural Network | 0.348 | 0.339 ± 0.016 | -0.009 | 0.351 | 0.347 | +0.006 | 52.4 |

### Out-of-Fold Classification & Ordinal Metrics (Primary = Macro-F1)
| Model | Dev OOF Macro-F1 | Accuracy | Bal. Acc. | AUC | Log Loss | QWK | Ord. MAE | Extr. Err | Exposed v0-Split F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.328 | 0.340 | 0.335 | 0.506 | 1.107 | -0.018 | 0.936 | 0.276 | 0.248 |
| **KNN** | 0.346 | 0.346 | 0.346 | 0.497 | 5.704 | -0.027 | 0.917 | 0.263 | 0.302 |
| Decision Tree | 0.335 | 0.356 | 0.349 | 0.501 | 1.617 | 0.042 | 0.919 | 0.275 | 0.282 |
| Naive Bayes | 0.330 | 0.342 | 0.337 | 0.513 | 1.109 | -0.025 | 0.946 | 0.288 | 0.286 |
| Neural Network | 0.342 | 0.351 | 0.347 | 0.506 | 1.108 | 0.003 | 0.911 | 0.262 | 0.309 |
| Dummy (majority) | 0.174 | 0.354 | 0.333 | 0.500 | 22.327 | 0.000 | 0.979 | 0.333 | 0.174 |
| Dummy (stratified) | 0.311 | 0.313 | 0.312 | 0.484 | 23.715 | -0.047 | 0.948 | 0.262 | — |
| Dummy (uniform) | 0.352 | 0.353 | 0.352 | 0.500 | 1.099 | 0.044 | 0.870 | 0.222 | — |

- **Dev-selected model (by nested outer-CV Macro-F1):** **KNN** (OOF Macro-F1 = `0.346`, stratified dummy mean = `0.323` ± `0.015`, uniform dummy = `0.333`, majority dummy = `0.174`).
- **Permutation tests (`500` shuffles, Holm-adjusted):** Logistic Regression `p = 0.591` (obs `0.328`); Decision Tree `p = 0.591` (obs `0.320`).
- **McNemar vs. majority baseline (Holm-adjusted):** minimum `p = 1.000`.
- **K-Means (dev split, `n_init = 20`, 5 seeds):**
  - *Experiment A (natural `k`, no labels):* peak silhouette at `k = 2` (`0.131`, pairwise seed stability ARI = `1.000`).
  - *Experiment B (fixed `k = 3` correspondence):* silhouette = `0.103`, ARI = `0.0025`, NMI = `0.0026`, in-sample descriptive Hungarian accuracy = `0.361` (not classifier accuracy; dev→exposed-test mapped accuracy = `0.371`).
- **Takeaway:** Under leakage-free nested CV, no model clears the predeclared practical threshold (`+0.030` Macro-F1 over chance baselines with paired statistical support). Findings remain consistent with a **negative-result feasibility study**: the eight supplied metrics carry negligible detectable signal for `Quality_Label`.

### Historical v0 Benchmark (Exposed 480-Row Split, Archived)
The original pre-revision accuracy-tuned scores on the exposed 480-row split (`Logistic Regression: 0.269 acc / 0.250 F1`, `KNN: 0.323 / 0.317`, `Decision Tree: 0.317 / 0.296`, `Naive Bayes: 0.296 / 0.286`, `Neural Network: 0.338 / 0.325`, `Majority dummy: 0.354 / 0.174`) are preserved in [`artifacts/historical_baseline.json`](artifacts/historical_baseline.json). They are **not directly comparable** to the revised macro-F1 nested CV results because v0 used inner-CV pre-fitted scaling/imputation, accuracy tuning, and test-set winner selection.

## Repository Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Standalone Colab-compatible canonical notebook with saved outputs |
| `cse422_sec07_labGroup_02.csv` | Unchanged raw project dataset (`1,600` rows, `9` columns) |
| `artifacts/` | Single-source-of-truth outputs (`data_audit.json`, `split_indices.json`, `cv_results.csv`, `oof_predictions.csv`, `results.json`, `historical_baseline.json`, `figures/`) |
| `docs/` | [`DATA_CARD.md`](docs/DATA_CARD.md), [`EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md), [`LIMITATIONS.md`](docs/LIMITATIONS.md), [`IMPROVEMENT_AUDIT.md`](docs/IMPROVEMENT_AUDIT.md) |
| `tests/test_flex422.py` | Automated schema, leakage, Keras fold-isolation, probability, metric, and artifact tests |
| `report/CSE422_Project_Report.pdf` | Compiled IEEE-format report synced from `artifacts/results.json` |
| `report/latex/` | `main.tex`, auto-generated `generated_metrics.tex`, and 300-dpi `figures/` |
| `requirements.txt` | Exact tested Python 3.12 dependency versions |

## Quick Run & Verification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

### Local Reproduction
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CSE422_Project_Notebook.ipynb
pytest -v
```
All deterministic steps use `random_state = 42` (`BASELINE_SEEDS = [42, 123, 2026, 7, 101]`, `ANN_FINALIST_SEEDS = [42, 123, 2026]`).
