# Experiment Protocol — Flex422 Flagship Revision

This protocol was established before running revised model selection or statistical tests on the Flex422 dataset (`cse422_sec07_labGroup_02.csv`, SHA-256 `e29be916638c2f14126e89a65f342cde977860743600486ddf9220cf0d6abc2c`).

## 1. Research Question

> **Can the eight supplied source-code metrics predict the supplied three-tier `Quality_Label` (`Low < Medium < High`) better than chance baselines under leakage-free, reproducible nested cross-validation?**

## 2. Historical Benchmark vs. Revised Development Validation

- **Original split preserved:** Stratified 70/30 split (`random_state=42`): `1,120` development rows (`train`), `480` historical test rows (`test`).
- **Exposure status:** The `480`-row historical test split was previously reported in `README.md`, `CSE422_Project_Notebook.ipynb`, and `report/CSE422_Project_Report.pdf`, and was used in v0 to pick `Neural Network` by test macro-F1. It is therefore **not** a pristine independent holdout.
- **No fabricated holdout:** No synthetic validation set or new random split is claimed as pristine.
- **Revised evaluation rule:** All EDA-guided diagnostics, permutation tests, feature ablations (`F0`–`F5`), sensitivity tests (`Code_Churn`, `Num_Bugs`), hyperparameter tuning, model selection, paired statistical comparisons, ordinal metrics, learning curves, and error analyses run **strictly inside the `1,120`-row development split**. Historical `480`-row test scores are retained strictly for transparent archival comparison and are not used for model selection or claimed as independent confirmation.

## 3. Predeclared Metrics & Decision Rule

- **Primary metric:** **Macro-F1** (`f1_macro`) across explicit class order `Low=0, Medium=1, High=2`.
  - Used consistently for inner-CV hyperparameter tuning, outer-CV evaluation, feature ablation, sensitivity tests, and final model ranking.
- **Secondary metrics:** Accuracy, balanced accuracy, per-class precision/recall/specificity/F1, macro one-vs-rest ROC-AUC, log loss, Quadratic Weighted Kappa (QWK), Ordinal MAE, and extreme `Low↔High` error rate.
- **Practical improvement threshold:** At least **+0.030 absolute macro-F1** above the best prespecified chance baseline on outer-fold out-of-fold (OOF) development predictions, supported by a 95% paired bootstrap confidence interval excluding 0 (and Holm-adjusted significance across planned model comparisons).
- **Simplicity tie-breaker:** When model differences sit within sampling noise / below practical threshold, prefer the simpler, better-calibrated, or lower-variance model rather than claiming a winner from tiny noise gaps.

## 4. Model Scope & Baselines (Course-Aligned)

**Five required supervised model families:**
1. Logistic Regression (`LogisticRegression`)
2. K-Nearest Neighbors (`KNeighborsClassifier`)
3. Decision Tree (`DecisionTreeClassifier`, unscaled)
4. Gaussian Naive Bayes (`GaussianNB`)
5. Feed-forward Neural Network (TensorFlow/Keras `Sequential`, dynamic input dimension, ReLU hidden layers, 3-class softmax, Adam, `SparseCategoricalCrossentropy`, inner-training-only `EarlyStopping`)

**Excluded model families:** Random Forest, SVM, boosting, DBSCAN, hierarchical clustering, and GMM are intentionally excluded to stay strictly within course scope.

**Three chance baselines** (evaluated on identical outer folds; stochastic baselines repeated over fixed seeds `[42, 123, 2026, 7, 101]`):
1. `most_frequent` (`DummyClassifier(strategy="most_frequent")`)
2. `stratified` (`DummyClassifier(strategy="stratified", random_state=s)`)
3. `uniform` (`DummyClassifier(strategy="uniform", random_state=s)`)

## 5. Nested Stratified Cross-Validation & Leakage Control

- **Design:** `3` outer folds × `3` inner folds (`StratifiedKFold(shuffle=True, random_state=42)` on `dev`, with inner seed `42 + outer_idx` for independent splits; identical outer folds across every model, feature set, and sensitivity check). *(3×3 balances runtime and stability on `n=1,120` development rows with Keras early stopping; all fold indices persisted to `artifacts/split_indices.json`.)*
- **Fold-safe preprocessing:** `ColumnTransformer` / `Pipeline` fitted strictly inside each training fold (never before inner CV). Binary `Has_Unit_Tests` stays encoded as a single `0/1` column. Decision Tree skips scaling. Keras holds out an internal validation slice (`15%` stratified) from the **current training fold only** before fitting its fold-local imputer/scaler for `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`.
- **Probability invariants:** Every estimator emits shape `(n, 3)` in explicit class order `[0, 1, 2]` with rows summing to `1.0` (verified by unit tests).

## 6. Diagnostics & Sensitivity Experiments

1. **Permutation tests:** `permutation_test_score` with `500` label permutations on the development split using fold-safe pipelines for two prespecified manageable models (`LogisticRegression` and `DecisionTreeClassifier`), `scoring="f1_macro"`, Holm-adjusted p-values.
2. **`Code_Churn` sign-convention sensitivity:** Recoded negative churn → `NaN` (with invalid indicator option) vs. retained signed negative churn on identical outer folds.
3. **`Num_Bugs` prediction-time leakage sensitivity:** All 8 original features vs. 7 features excluding `Num_Bugs` on identical outer folds.
4. **Controlled feature ablation (`F0`–`F5`):**
   - `F0`: Original 8 predictors
   - `F1`: `F0` + missing/invalid indicators (fold-local `SimpleImputer(add_indicator=True)` + `Code_Churn_was_negative`)
   - `F2`: `F0` + ratio features (`Bugs_per_KLOC`, `Avg_Function_Size`, `Complexity_per_Function`, `Churn_per_LOC`, zero denominators → `NaN`)
   - `F3`: `F2` + domain interactions (`Has_Unit_Tests * Cyclomatic_Complexity`, `Code_Owner_Experience * Cyclomatic_Complexity`)
   - `F4`: `F3` + `log1p` transforms of nonnegative skewed/size features (`Lines_of_Code`, `Code_Churn`, `Num_Bugs`, invalid negatives masked to `NaN` before `log1p`)
   - `F5`: Subset excluding `Num_Bugs` (leakage-safe subset; documented alongside `F0`)
5. **Paired statistical inference on development OOF predictions:** `2,000` paired bootstrap replicates for macro-F1 delta vs. `most_frequent` and expected `stratified` baseline; McNemar exact test on paired accuracy correctness vs. `most_frequent` baseline; Holm correction across the 5 classifiers.

## 7. Unsupervised K-Means Protocol

- **Experiment A (Natural clustering, dev split, no labels used):** `k=2..10`, `n_init=20`, seeds `[42, 123, 2026, 7, 101]`; report inertia, mean silhouette, repeated-seed stability (pairwise ARI), cluster sizes, and original-unit centroid profiles for the natural silhouette-selected `k`.
- **Experiment B (Label correspondence at fixed `k=3`):** Report ARI, NMI, homogeneity, completeness, contingency table, and **in-sample descriptive** Hungarian matched accuracy on development data. Separately evaluate out-of-sample cluster-to-label mapping accuracy by fitting K-Means + Hungarian mapping on `dev` and applying both unchanged to the historical `test` split (clearly separated from classifier accuracy).
