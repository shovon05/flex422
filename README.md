# Software Code Quality Prediction Using Supervised Classifiers and K-Means Clustering

**Course:** CSE422 — Artificial Intelligence, BRAC University, Fall 2026  
**Author:** Imtiaz Ahmed Shovon (ID: 24101341)  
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
1. **Load and inspect:** Download the CSV directly from GitHub (with a Colab upload fallback) and display column types, missing counts, unique values, and split numeric summary tables (`count/mean/std/min` and `25%/50%/75%/max`).
2. **Exploratory data analysis (EDA):** Plot class balance and missing values, numeric histograms in compact `1×2` pairs (plus one single-panel plot for the seventh numeric feature), boxplots and unit-test shares across classes, and a Pearson correlation heatmap.
3. **Null and duplicate check:** Work on a copy of the data, verify `0` exact duplicates, and treat the `31` negative `Code_Churn` entries as missing (`NaN`) under the assumption that code churn should be non-negative.
4. **Encoding:** Map `Has_Unit_Tests` (`No → 0`, `Yes → 1`) and `Quality_Label` (`Low → 0`, `Medium → 1`, `High → 2`).
5. **Stratified train/test split:** Split 70/30 (`1,120` training rows, `480` test rows) with `random_state=42`, stratified on the original `Quality_Label` so both splits keep matching class proportions.
6. **Feature selection (training data only):** Impute missing values using training medians, compute ANOVA F-test p-values for numeric features, a chi-square p-value for `Has_Unit_Tests`, and Pearson `|r|` with the target. Keep all 8 features because none duplicate each other and none show strong individual signal.
7. **Feature scaling (training data only):** Verify `StandardScaler` centers training features near mean `0` and standard deviation `1`.
8. **Supervised model training and tuning (training data only):** Use 5-fold stratified cross-validation (`GridSearchCV`, scored by macro F1) with preprocessing inside a `Pipeline` so each fold learns its own medians (and scaling, when used). Train the Neural Network on an 80/20 stratified inner split (`896` inner train / `224` inner validation) with `EarlyStopping`.
9. **Unsupervised K-means clustering:** Drop `Quality_Label`, impute and scale all 8 features without labels, inspect elbow (inertia) and silhouette curves for `k = 2..10`, then run `k = 3` and compare cluster IDs with true labels afterwards via a contingency table, Adjusted Rand Index (ARI), and a 2D PCA plot.
10. **Evaluation (test set):** Score all five classifiers and the Majority Baseline on accuracy, macro precision, macro recall, macro F1, and macro one-vs-rest AUC, then plot a grouped bar chart, paired `1×2` confusion matrices, and macro-averaged ROC curves.

## Why Each Pre-processing Step and Model Was Used
### Pre-processing Choices
- **Negative `Code_Churn` treated as missing:** Churn usually represents non-negative change; recoding negatives to `NaN` on a copy avoids distorting statistics while preserving the raw CSV.
- **Median imputation (`SimpleImputer(strategy="median")`):** Less sensitive to extreme values than the mean, and fitted only on training rows (or inside each CV fold) to prevent data leakage.
- **Encoding:** Machine learning algorithms require numeric values rather than strings (`No`/`Yes` and `Low`/`Medium`/`High`).
- **Stratified 70/30 split:** Keeps the same `Low`/`Medium`/`High` proportions in training and testing.
- **Keeping all 8 features:** No pair of features is redundant (weak feature-to-feature correlations), and dropping weak features would leave very few predictors.
- **Standard scaling (`StandardScaler`):** Prevents large-scale features such as `Lines_of_Code` (up to `9,998`) from dominating smaller-scale features such as `Comment_Density` (`0.1–1.0`) in distance-based (KNN, K-means) and gradient-based (Logistic Regression, Neural Network) models. Decision Tree and Gaussian Naive Bayes do not need scaling.

### Model Choices
- **Majority Baseline (`DummyClassifier`):** Always predicts `High`; sets a simple reference showing why accuracy alone can mislead.
- **Logistic Regression:** Simple linear baseline tuned over `C = [0.01, 0.1, 1, 10]` (scaled).
- **K-Nearest Neighbors (KNN):** Non-parametric distance-based classifier tuned over `K = [3, 5, 7, 11, 15, 21]` (scaled).
- **Decision Tree:** Rule-based model tuned over `max_depth = [2, 3, 5, 8, None]` and `min_samples_leaf = [5, 10, 20]` (unscaled).
- **Gaussian Naive Bayes:** Fast probabilistic model evaluated with default settings via 5-fold CV (unscaled).
- **Neural Network (TensorFlow/Keras `Sequential`):** Compact MLP with ReLU hidden layers, 3 softmax outputs, Adam (`lr = 0.001`), sparse categorical cross-entropy loss, and `EarlyStopping(patience=10, restore_best_weights=True)`. Compares `(8,)`, `(16,)`, and `(16, 8)` on the inner validation split (scaled).
- **K-means Clustering:** Tests whether the unlabeled feature space naturally groups into clusters matching `Quality_Label` (scaled).

## Test-Set Results (`n = 480`)
Precision, recall, and F1 are **macro averages**; AUC is **macro one-vs-rest**.

| Model | Accuracy | Precision | Recall | F1 | AUC | Selected Settings (CV / Val F1) |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.352 | 0.347 | 0.345 | 0.334 | 0.512 | `C=0.1` (`0.323`) |
| KNN | 0.335 | 0.334 | 0.339 | 0.330 | 0.490 | `n_neighbors=5` (`0.339`) |
| Decision Tree | 0.317 | 0.315 | 0.316 | 0.315 | 0.483 | `max_depth=None, min_samples_leaf=5` (`0.326`) |
| Gaussian Naive Bayes | 0.358 | 0.352 | 0.352 | 0.343 | 0.520 | `default` (`0.304`) |
| **Neural Network** | **0.379** | **0.378** | **0.376** | **0.375** | **0.521** | `hidden layers=(16,)` (`0.332`) |
| Majority Baseline | 0.354 | 0.118 | 0.333 | 0.174 | 0.500 | always predicts `High` |

### Unsupervised K-means Summary
- Best silhouette score across `k = 2..10`: `0.131` (at `k = 2`)
- Fixed `k = 3`: silhouette `0.109`, Adjusted Rand Index (ARI) vs. `Quality_Label` = `-0.0005`

## What the Results Mean
The **Neural Network** records the highest test-set macro F1 (`0.375`, accuracy `0.379`, macro AUC `0.521`). However, **no model beats random guessing in a strong or reliable way**:
- The Neural Network scored only `0.332` macro F1 on its own inner validation split (right around `1/3` chance).
- All ROC curves hug the random diagonal (macro AUC `0.483–0.521`).
- Feature-target correlations are very weak (strongest `|r| = 0.035`), classes overlap heavily in boxplots and 2D PCA, and K-means clusters do not align with the labels (`ARI = -0.0005`).
- Guessing `High` for every row reaches `0.354` accuracy but drops macro F1 to `0.174`, illustrating why macro F1 and AUC are needed alongside accuracy.

Overall, the eight supplied metrics carry **very weak predictive signal** for `Quality_Label`. This finding does not prove that the labels are random.

## Limitations
- **Weak feature signal and missing domain context:** Exact units for `Code_Churn` and `Code_Owner_Experience`, the timing of `Num_Bugs`, and the labeling rubric for `Quality_Label` are not documented with the CSV.
- **Negative `Code_Churn` assumption:** Treating negative churn values as missing is an assumption; a different sign convention (such as net change) could be interpreted differently.
- **Finite sample size:** With `480` test rows, small gaps of a few percentage points can easily arise from sampling variation.
- **No neural network file persistence / multi-seed averaging:** The notebook trains one fixed-seed run per candidate size for clarity and reproducibility in a course setting.
- **K-means geometry:** K-means looks for compact spherical clusters, so low silhouette scores rule out crisp spherical separation rather than every possible nonlinear pattern.
- **Report PNG figures:** The figures inside `report/latex/figures/` are saved static assets for LaTeX compilation; the notebook itself saves no files and displays fresh plots inline when executed.

## How to Run
### Google Colab (Recommended)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shovon05/flex422/blob/main/CSE422_Project_Notebook.ipynb)

1. Click the badge above (or upload `CSE422_Project_Notebook.ipynb` to Google Colab).
2. Select **Runtime → Run all**. The notebook fetches `cse422_sec07_labGroup_02.csv` automatically from GitHub and prompts for a manual upload if downloading fails.

### Local Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Open `CSE422_Project_Notebook.ipynb` in Jupyter or VS Code and run all cells from top to bottom. Note that `scikit-learn 1.10.0` prints a harmless `FutureWarning` for `LogisticRegression(C=...)`; keeping `C` preserves compatibility with older Colab versions and reproduces the exact results above.

## Folder Contents
| Path | Description |
|---|---|
| `CSE422_Project_Notebook.ipynb` | Clean, documented project notebook (outputs cleared, saves no files) |
| `cse422_sec07_labGroup_02.csv` | Raw project dataset |
| `report/CSE422_Project_Report.pdf` | Compiled 6-page IEEE-format project report |
| `report/latex/` | LaTeX source (`main.tex`, `generated_metrics.tex`) and `figures/` |
| `README.md` | Project documentation and instructions |
| `requirements.txt` | Python packages required by the notebook |
| `.gitignore` | Git ignore rules |
