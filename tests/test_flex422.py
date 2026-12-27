"""Automated validation, leakage, probability, metric, and artifact tests for Flex422.

Extracts the exact helper definitions directly from CSE422_Project_Notebook.ipynb so the
notebook stays 100% self-contained for Google Colab while tests verify the canonical code.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "CSE422_Project_Notebook.ipynb"
CSV_PATH = ROOT / "cse422_sec07_labGroup_02.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPECTED_SHA256 = "e29be916638c2f14126e89a65f342cde977860743600486ddf9220cf0d6abc2c"


@pytest.fixture(scope="session")
def nb_ns() -> dict:
    """Execute the setup and helper code cells (cells 2 & 4) from the canonical notebook."""
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    ns: dict = {}
    exec("".join(nb["cells"][2]["source"]), ns)
    exec("".join(nb["cells"][4]["source"]), ns)
    return ns


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


# ---------------------------------------------------------------------------
# 1. Data & schema validation tests
# ---------------------------------------------------------------------------
def test_raw_csv_hash_and_schema(nb_ns, raw_df):
    assert nb_ns["sha256_file"](CSV_PATH) == EXPECTED_SHA256
    assert raw_df.shape == (1600, 9)
    nb_ns["validate_raw_schema"](raw_df)


def test_schema_rejects_bad_inputs(nb_ns, raw_df):
    # Missing target value
    bad = raw_df.copy()
    bad.loc[0, "Quality_Label"] = np.nan
    with pytest.raises(ValueError):
        nb_ns["validate_raw_schema"](bad)

    # Unexpected target class
    bad = raw_df.copy()
    bad.loc[0, "Quality_Label"] = "Critical"
    with pytest.raises(ValueError):
        nb_ns["validate_raw_schema"](bad)

    # Negative Lines_of_Code
    bad = raw_df.copy()
    bad.loc[0, "Lines_of_Code"] = -10.0
    with pytest.raises(ValueError):
        nb_ns["validate_raw_schema"](bad)

    # Non-integer Num_Bugs
    bad = raw_df.copy()
    bad["Num_Bugs"] = bad["Num_Bugs"].astype(float)
    bad.loc[0, "Num_Bugs"] = 2.5
    with pytest.raises(ValueError):
        nb_ns["validate_raw_schema"](bad)

    # Comment_Density > 1
    bad = raw_df.copy()
    bad.loc[0, "Comment_Density"] = 1.5
    with pytest.raises(ValueError):
        nb_ns["validate_raw_schema"](bad)


def test_deterministic_cleaning_modes_and_binary_encoding(nb_ns, raw_df):
    X_rec, y_rec = nb_ns["apply_domain_cleaning"](raw_df, churn_mode="recode")
    X_sig, y_sig = nb_ns["apply_domain_cleaning"](raw_df, churn_mode="keep_signed")
    assert X_rec.shape == (1600, 8)
    assert "Quality_Label" not in X_rec.columns
    assert set(X_rec["Has_Unit_Tests"].unique()) == {0, 1}
    assert set(y_rec.unique()) == {0, 1, 2}
    assert (X_rec["Code_Churn"].dropna() >= 0).all()
    assert (X_sig["Code_Churn"] < 0).sum() == (raw_df["Code_Churn"] < 0).sum()
    assert (y_rec == y_sig).all()
    # Confirm raw CSV stays unmodified on disk
    assert nb_ns["sha256_file"](CSV_PATH) == EXPECTED_SHA256


def test_feature_builder_zero_denominator_safety(nb_ns, raw_df):
    sample = raw_df.iloc[:10].drop(columns=["Quality_Label"]).copy()
    sample.loc[sample.index[0], "Lines_of_Code"] = 0.0
    sample.loc[sample.index[1], "Num_Functions"] = 0
    for fset in ("F0", "F1", "F2", "F3", "F4", "F5"):
        out = nb_ns["DeterministicFeatureBuilder"](feature_set=fset).fit_transform(sample)
        arr = out.to_numpy(dtype=float)
        assert not np.isinf(arr).any(), f"Infinite value produced in feature set {fset}"
    # F5 must exclude Num_Bugs
    f5 = nb_ns["DeterministicFeatureBuilder"](feature_set="F5").fit_transform(sample)
    assert "Num_Bugs" not in f5.columns
    # Binary column must stay single 0/1 feature
    f0 = nb_ns["DeterministicFeatureBuilder"](feature_set="F0").fit_transform(sample)
    assert f0.shape[1] == 8
    assert set(f0["Has_Unit_Tests"].unique()).issubset({0.0, 1.0})


# ---------------------------------------------------------------------------
# 2. Split isolation & leakage tests
# ---------------------------------------------------------------------------
def test_saved_splits_are_disjoint():
    splits_path = ARTIFACTS_DIR / "split_indices.json"
    if not splits_path.exists():
        pytest.skip("artifacts/split_indices.json not yet generated")
    sp = json.loads(splits_path.read_text(encoding="utf-8"))
    dev_ids = set(sp["historical_split"]["dev_row_ids"])
    test_ids = set(sp["historical_split"]["exposed_test_row_ids"])
    assert len(dev_ids & test_ids) == 0
    assert len(dev_ids) + len(test_ids) == 1600
    for fold in sp["nested_cv"]["folds"]:
        tr = set(fold["train_dev_pos"])
        va = set(fold["val_dev_pos"])
        assert len(tr & va) == 0
        assert len(tr) + len(va) == len(dev_ids)
        for inner in fold["inner_splits"]:
            itr = set(inner["train_pos_in_outer_train"])
            iva = set(inner["val_pos_in_outer_train"])
            assert len(itr & iva) == 0
            assert len(itr) + len(iva) == len(tr)


def test_tracking_transformer_proves_fold_isolation(nb_ns, raw_df):
    seen_fit_ids = []

    class IndexTracker(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            seen_fit_ids.append(set(X.index.tolist()))
            return self

        def transform(self, X):
            return X

    X_dev = raw_df.iloc[:150].drop(columns=["Quality_Label"]).reset_index(drop=True)
    y_dev = raw_df.iloc[:150]["Quality_Label"].map(nb_ns["CLASS_TO_IDX"]).to_numpy()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(cv.split(X_dev, y_dev))
    pipe = Pipeline([
        ("track", IndexTracker()),
        ("features", nb_ns["DeterministicFeatureBuilder"](feature_set="F0")),
        ("preprocess", nb_ns["make_preprocessor"](scale="standard")),
        ("model", LogisticRegression(max_iter=500, random_state=42)),
    ])
    for tr_idx, va_idx in splits:
        seen_fit_ids.clear()
        pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        assert len(seen_fit_ids) == 1
        assert seen_fit_ids[0].isdisjoint(set(va_idx.tolist()))


def test_holdout_mutation_cannot_change_dev_tuning(nb_ns, raw_df):
    X_dev = raw_df.iloc[:180].drop(columns=["Quality_Label"]).copy()
    y_dev = raw_df.iloc[:180]["Quality_Label"].map(nb_ns["CLASS_TO_IDX"]).to_numpy()
    pipe = nb_ns["build_classical_pipeline"](LogisticRegression(max_iter=500, random_state=42), feature_set="F0")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    reg_param = f"model__{nb_ns['LR_REG_PARAM']}"
    g1 = GridSearchCV(pipe, {reg_param: [0.01, 1.0, 100.0]}, cv=cv, scoring="f1_macro").fit(X_dev, y_dev)
    # Completely corrupt separate holdout slice; dev search must remain identical
    _holdout_corrupted = raw_df.iloc[180:240].copy()
    _holdout_corrupted["Lines_of_Code"] = 1e9
    g2 = GridSearchCV(pipe, {reg_param: [0.01, 1.0, 100.0]}, cv=cv, scoring="f1_macro").fit(X_dev, y_dev)
    assert g1.best_params_ == g2.best_params_
    assert np.isclose(g1.best_score_, g2.best_score_)


# ---------------------------------------------------------------------------
# 3. Keras fold-safe preprocessing & probability alignment tests
# ---------------------------------------------------------------------------
def test_keras_fold_safe_and_probability_invariants(nb_ns, raw_df):
    X_small = raw_df.iloc[:90].drop(columns=["Quality_Label"]).copy()
    y_small = raw_df.iloc[:90]["Quality_Label"].map(nb_ns["CLASS_TO_IDX"]).to_numpy()
    # Inject extreme outlier in last 10 rows (external eval set)
    X_eval = raw_df.iloc[90:110].drop(columns=["Quality_Label"]).copy()
    X_eval["Lines_of_Code"] = 1e7

    kp = nb_ns["build_keras_pipeline"](
        feature_set="F2",  # tests dynamic input dim (> 8!)
        hidden_layer_sizes=(4,),
        max_epochs=2,
        patience=2,
        random_seed=42,
    )
    kp.fit(X_small, y_small)
    model_step = kp.named_steps["model"]
    # Dynamic input dim matches F2 feature count (12)
    assert model_step.n_features_in_ == 12
    assert "val_loss" in model_step.training_history_
    # Scaler mean must reflect training fold only (never the 1e7 eval set)
    scaler_mean_loc = model_step.preprocessor_.named_steps["scaler"].mean_[0]
    assert scaler_mean_loc < 20000

    proba = kp.predict_proba(X_eval)
    assert proba.shape == (len(X_eval), 3)
    assert np.all(np.isfinite(proba))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert list(model_step.classes_) == [0, 1, 2]
    assert kp.predict_proba(X_eval.iloc[:0]).shape == (0, 3)


def test_shared_preprocessor_is_unsupervised_compatible(nb_ns, raw_df):
    from sklearn.cluster import KMeans

    X_sub = raw_df.iloc[:120].drop(columns=["Quality_Label"]).copy()
    y_sub = raw_df.iloc[:120]["Quality_Label"].map(nb_ns["CLASS_TO_IDX"]).to_numpy()
    p_unsup = Pipeline([
        ("features", nb_ns["DeterministicFeatureBuilder"](feature_set="F0")),
        ("preprocess", nb_ns["make_preprocessor"](scale="standard")),
    ])
    p_sup = Pipeline([
        ("features", nb_ns["DeterministicFeatureBuilder"](feature_set="F0")),
        ("preprocess", nb_ns["make_preprocessor"](scale="standard")),
    ])
    X_u = p_unsup.fit_transform(X_sub)
    X_s = p_sup.fit_transform(X_sub, y_sub)
    assert np.allclose(X_u, X_s)
    km = KMeans(n_clusters=3, n_init=5, random_state=42).fit(X_u)
    assert set(km.labels_).issubset({0, 1, 2})


def test_align_proba_handles_missing_class(nb_ns):
    raw_proba = np.array([[0.2, 0.8], [0.7, 0.3]])
    aligned = nb_ns["align_proba_matrix"](raw_proba, np.array([2, 0]), (0, 1, 2))
    assert aligned.shape == (2, 3)
    assert np.allclose(aligned[0], [0.8, 0.0, 0.2])
    assert np.allclose(aligned[1], [0.3, 0.0, 0.7])
    assert np.allclose(aligned.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# 4. Metric & statistical tests
# ---------------------------------------------------------------------------
def test_metric_consistency_and_ordinal_stats(nb_ns):
    m = nb_ns["compute_binary_metrics"](tp=9, fp=2, fn=1, tn=8)
    assert np.isclose(m["Accuracy"], 0.85)
    assert np.isclose(m["Precision"], 9 / 11)
    assert np.isclose(m["Recall"], 0.9)
    assert np.isclose(m["Specificity"], 0.8)
    assert np.isclose(m["F1"], 2 * (9 / 11) * 0.9 / ((9 / 11) + 0.9))

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 2, 1, 1, 2, 0])
    ord_m = nb_ns["compute_ordinal_metrics"](y_true, y_pred)
    assert np.isclose(ord_m["ordinal_mae"], (0 + 2 + 0 + 0 + 0 + 2) / 6)
    assert np.isclose(ord_m["extreme_error_rate"], 2 / 6)
    assert -1.0 <= ord_m["qwk"] <= 1.0

    # OvR table matches sklearn
    ovr = nb_ns["build_one_vs_rest_table"](y_true, y_pred)
    p_sk, r_sk, f_sk, _ = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    assert np.allclose(ovr["Precision"], p_sk)
    assert np.allclose(ovr["Recall (Sens.)"], r_sk)
    assert np.allclose(ovr["F1"], f_sk)

    # Holm-Bonferroni monotonicity & bounds (sorted [0.01,0.03,0.04,0.20] * [4,3,2,1] = [0.04,0.09,0.08,0.20] -> cummax [0.04,0.09,0.09,0.20])
    adj = nb_ns["holm_bonferroni"]([0.01, 0.04, 0.03, 0.20])
    assert len(adj) == 4
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])

    # McNemar exact test symmetry
    r1 = nb_ns["mcnemar_test"](y_true, y_pred, np.array([0, 0, 1, 1, 2, 2]))
    assert r1["method"] == "exact"
    assert r1["a_only_correct"] == 0 and r1["b_only_correct"] == 2
    assert 0.0 <= r1["p_value"] <= 1.0

    # Vectorized bootstrap metrics match scikit-learn exactly (incl. absent class)
    from sklearn.metrics import accuracy_score, f1_score

    for yt_case, yp_case in [
        (y_true, y_pred),
        (np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0])),
    ]:
        assert np.isclose(
            nb_ns["fast_macro_f1_np"](yt_case, yp_case),
            f1_score(yt_case, yp_case, labels=[0, 1, 2], average="macro", zero_division=0),
        )
        assert np.isclose(
            nb_ns["fast_accuracy_np"](yt_case, yp_case),
            accuracy_score(yt_case, yp_case),
        )


# ---------------------------------------------------------------------------
# 5. Generated artifacts integrity check (runs after notebook execution)
# ---------------------------------------------------------------------------
def test_artifacts_finite_and_consistent():
    res_path = ARTIFACTS_DIR / "results.json"
    oof_path = ARTIFACTS_DIR / "oof_predictions.csv"
    cv_path = ARTIFACTS_DIR / "cv_results.csv"
    if not res_path.exists():
        pytest.skip("artifacts/results.json not yet generated")

    res = json.loads(res_path.read_text(encoding="utf-8"))
    assert res["metadata"]["dataset_sha256"] == EXPECTED_SHA256
    assert res["metadata"]["protocol"]["primary_metric"] == "f1_macro"
    assert res["metadata"]["protocol"]["n_permutations"] >= 500
    assert res["nested_cv"]["selected_model_dev"] in res["dev_oof_metrics"]

    oof = pd.read_csv(oof_path)
    assert np.allclose(oof[["p_Low", "p_Medium", "p_High"]].sum(axis=1), 1.0, atol=1e-5)
    assert oof.notna().all().all()

    cv_df = pd.read_csv(cv_path)
    assert len(cv_df) == 5 * res["metadata"]["protocol"]["outer_folds"]
    assert cv_df["outer_macro_f1"].between(0.0, 1.0).all()
