# Improvement Audit — Flex422

Mapping of every recommendation from `Flex422_Complete_Technical_Review.pdf` and `Flex422_FLAGSHIP_ROADMAP.md` against the pre-revision baseline (`ad7e423`) and this revision.

Status legend:
- **Already implemented** — verified working in baseline `ad7e423`; retained.
- **Fixed / Improved** — present in baseline with a flaw or gap; corrected in this revision.
- **Added** — missing from baseline; implemented in this revision.
- **Intentionally skipped / N/A** — excluded by task instructions, course scope, or data constraints.

| ID | Recommendation | Pre-revision status (`ad7e423`) | Revision status | Details / Rationale |
|---|---|---|---|---|
| P0-git | Inspect & preserve baseline SHA, raw CSV, v0 metrics | Clean repo at `ad7e423` | **Added** | Archived v0 numbers in `artifacts/historical_baseline.json`; raw CSV untouched (`SHA-256` verified); no auto-commit/push |
| D01 | Source, provenance & checksum data card | Missing | **Added** | `docs/DATA_CARD.md` with verified SHA-256 and explicit `UNKNOWN` entries where undocumented |
| D02 | `Quality_Label` definition & target validity | Missing | **Added** | Documented as `UNKNOWN` in `docs/DATA_CARD.md` & `docs/LIMITATIONS.md`; no label reconstruction |
| D03 | Signal diagnostics & permutation tests | Weak correlations/ANOVA/chi2 only | **Added** | Added 500-permutation tests (LR + DT), MI vs. shuffled reference, Holm-adjusted p-values + effect sizes, and local k-NN label agreement |
| D04 | Missingness, negative `Code_Churn`, schema audit | Partial (31 recoded, 0 dups checked) | **Fixed / Improved** | Recalculated dynamically into `artifacts/data_audit.json`; missing cells vs. incomplete rows separated; co-occurrence + missingness-by-class added; `Code_Churn` recode vs. signed sensitivity test |
| D05 | Row independence / predictor-only conflict check | Exact duplicates only | **Added** | Verified `0` conflicting predictor-only duplicates (`1,600` unique tuples); group/temporal limitation documented |
| D06 | Controlled `F0`–`F5` feature ablation | Ad-hoc 3-ratio check using RF (no imputer in CV) | **Fixed / Improved** | Removed RF; evaluated `F0`–`F5` (incl. `Num_Bugs` exclusion & `Code_Churn` invalid flag) inside identical fold-safe outer CV folds with LR & DT |
| M01 | Fold-safe preprocessing inside CV | **Broken** (fitted on full train before `GridSearchCV`) | **Fixed / Improved** | All imputation, indicators, scaling & transforms moved inside `Pipeline` / `ColumnTransformer` per fold; binary `Has_Unit_Tests` kept 0/1; DT unscaled; leakage unit tests added |
| M02 | Eliminate test-set winner selection | **Broken** (winner chosen on test macro-F1) | **Fixed / Improved** | Selection strictly on dev nested outer-CV macro-F1; historical 480-row test split clearly marked exposed & archived |
| M03 | Align tuning & selection metric | **Broken** (tuned on accuracy, picked on macro-F1) | **Fixed / Improved** | `f1_macro` predeclared & enforced consistently across tuning, ablation, sensitivity & ranking |
| M04 | Replace non-nested all-data CV | **Broken** (5-fold CV on all 1,600 with preselected params) | **Fixed / Improved** | Replaced with `3×3` nested stratified CV on `1,120`-row dev split; fold indices, inner results & OOF predictions persisted |
| M05 | Expand tuning ranges & compare default vs. tuned | Narrow grids; no default comparison | **Fixed / Improved** | Expanded LR (`C`, `lbfgs`/`saga`, L1/L2), KNN (`k=3..31`, weights, `p=1/2`, scaling), DT (depth/leaf/split/criterion/`ccp_alpha`), GNB (`var_smoothing`); full default-vs-tuned outer-fold table |
| M06 | Fold-safe Keras ANN with validation & multi-seed | **Broken** (no val split, no early stop, single seed) | **Fixed / Improved** | Dynamic input dim, inner-training-only val split fitted before scaler, `EarlyStopping(restore_best_weights=True)`, train+val loss curves, 3-seed finalist runs, controlled search budget |
| M07 | Separate K-Means natural `k` vs. `k=3` | **Broken** (`n_init=10`, single seed, mixed `k=2`/`k=3` & in-sample match vs test) | **Fixed / Improved** | Exp A (`k=2..10`, `n_init=20`, 5 seeds, stability ARI, original-unit centroids) separated from Exp B (`k=3`, ARI/NMI/contingency, in-sample descriptive match + dev→test mapped check) |
| E01 | Three chance baselines across fixed seeds | Majority dummy only (`strategy="prior"`) | **Fixed / Improved** | Added `most_frequent`, `stratified`, and `uniform` across seeds `[42, 123, 2026, 7, 101]` on shared folds |
| E02 | Paired bootstrap, McNemar & Holm correction | One-sided exact binomial test on test set | **Fixed / Improved** | Added 2,000-replicate paired bootstrap CIs, exact McNemar test, and Holm correction on development OOF predictions |
| E03 | Ordinal metrics (`Low < Medium < High`) | Missing | **Added** | Added Quadratic Weighted Kappa (QWK), Ordinal MAE, and extreme `Low↔High` error rate |
| E04 | Learning curves, error analysis, permutation importance | Missing | **Added** | Added learning curves (fixed outer val folds), dev-OOF error analysis with representative cases, log loss & calibration/reliability plot, and non-causal permutation importance |
| R01 | Single source of truth for notebook/README/LaTeX/PDF | Root `results.json` git-ignored; manual prose copy | **Fixed / Improved** | Canonical `artifacts/` outputs (`data_audit.json`, `split_indices.json`, `results.json`, `cv_results.csv`, `oof_predictions.csv`, `figures/`); programmatic README & LaTeX metrics sync (`generated_metrics.tex`) |
| R02 | Pinned deps, warning hygiene, automated tests | Unpinned `>=`; `warnings.filterwarnings("ignore")`; no tests | **Fixed / Improved** | Pinned tested versions in `requirements.txt` (from project-local `.venv`); removed blanket warning suppression; added `pytest` validation/leakage/metric tests |
| Keep-01 | Original 7 CSE422 sections & IEEEtran layout | Present | **Already implemented** | Preserved structure, visual palette, naming conventions & `shovon05` anonymous attribution |
| Keep-02 | Colab-friendly standalone notebook + loader fallback | Present | **Already implemented** | Preserved self-contained notebook with GitHub raw fetch + Colab upload fallback |
| Keep-03 | Manual OvR metric verification (20-row reference) | Present | **Already implemented** | Retained and covered by automated unit tests |
| Keep-04 | Honest negative-result scientific framing | Present | **Already implemented** | Preserved and strengthened with rigorous diagnostics |
| Skip-01 | Extra classifiers (RF, SVM, boosting) | RF used only in Cell 49 | **Intentionally skipped** | Removed RF from Cell 49 to strictly stay within the 5 required model families |
| Skip-02 | Extra clustering (DBSCAN, hierarchical, GMM) | Not present | **Intentionally skipped** | Excluded by task instructions & course scope |
| Skip-03 | Web/CLI prediction demo | Not present | **Intentionally skipped** | Excluded by task instructions; models show near-chance utility |
| Skip-04 | SMOTE / resampling | Not used (classes near balanced) | **Intentionally skipped** | Classes are `33.3% / 31.3% / 35.4%`; resampling unnecessary |
| Skip-05 | Rebuilding `src/` micro-modules / CI workflow | Not present | **Intentionally skipped** | Kept existing standalone Colab notebook architecture to avoid unnecessary reorganization |
| Skip-06 | New external dataset / synthetic holdout | Not available | **Intentionally skipped** | Excluded by task instructions; never invent a holdout |
| Skip-07 | Automatic `git commit` / `git push` | Not requested | **Intentionally skipped** | Excluded by task instructions |
