"""Simple automated checks for the CSE422 project dataset, results, and assets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "cse422_sec07_labGroup_02.csv"
NOTEBOOK_PATH = ROOT / "CSE422_Project_Notebook.ipynb"
RESULTS_PATH = ROOT / "artifacts" / "results.json"
FIGURES_DIR = ROOT / "report" / "latex" / "figures"

EXPECTED_SHA256 = "e29be916638c2f14126e89a65f342cde977860743600486ddf9220cf0d6abc2c"
EXPECTED_MODELS = [
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Gaussian Naive Bayes",
    "Neural Network",
    "Majority Baseline",
]
EXPECTED_METRICS = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Macro AUC"]
EXPECTED_FIGURES = [
    "eda_class_balance.png",
    "eda_missing_values.png",
    "eda_histograms.png",
    "eda_correlation_heatmap.png",
    "eda_features_by_class.png",
    "nn_loss_curve.png",
    "kmeans_elbow_silhouette.png",
    "kmeans_pca.png",
    "model_comparison.png",
    "confusion_matrices.png",
    "roc_curves.png",
]


def test_raw_dataset_unchanged_and_verified():
    digest = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256

    df = pd.read_csv(CSV_PATH)
    assert df.shape == (1600, 9)
    assert df["Quality_Label"].value_counts().to_dict() == {"High": 566, "Low": 533, "Medium": 501}
    assert int(df["Lines_of_Code"].isna().sum()) == 80
    assert int(df["Code_Churn"].isna().sum()) == 80
    assert int(df["Comment_Density"].isna().sum()) == 80
    assert int((df["Code_Churn"] < 0).sum()) == 31
    assert int(df.duplicated().sum()) == 0


def test_results_json_complete_and_consistent():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    # Author info
    author = results["author"]
    assert author["name"] == "Imtiaz Ahmed Shovon"
    assert author["student_id"] == "24101341"
    assert author["section"] == "07"
    assert author["lab_group"] == "02"

    # Split sizes
    assert results["dataset"]["train_rows"] == 1120
    assert results["dataset"]["test_rows"] == 480
    assert results["dataset"]["duplicates"] == 0
    assert results["dataset"]["negative_churn_count"] == 31

    # Metrics and confusion matrix consistency
    for model_name in EXPECTED_MODELS:
        scores = results["test_metrics"][model_name]
        for metric_name in EXPECTED_METRICS:
            assert 0.0 <= scores[metric_name] <= 1.0

        matrix = results["confusion_matrices"][model_name]
        total = sum(sum(row) for row in matrix)
        correct = matrix[0][0] + matrix[1][1] + matrix[2][2]
        assert total == 480
        assert abs((correct / total) - scores["Accuracy"]) < 1e-9

    # Highest supervised model matches Macro F1
    supervised = {k: v["Macro F1"] for k, v in results["test_metrics"].items() if k != "Majority Baseline"}
    assert results["highest_model_by_macro_f1"] == max(supervised, key=supervised.get)

    # K-means contingency table accounts for all 1,600 rows
    ct_total = sum(sum(row.values()) for row in results["kmeans"]["contingency_table"].values())
    assert ct_total == 1600


def test_figures_exist_and_notebook_has_no_old_version_terms():
    for filename in EXPECTED_FIGURES:
        path = FIGURES_DIR / filename
        assert path.exists() and path.stat().st_size > 1000

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source_text = "\n".join("".join(cell["source"]) for cell in notebook["cells"]).lower()
    forbidden = [
        "v0",
        "revised scientific audit",
        "remediating leakage",
        "exposed test split",
        "permutation test",
        "mcnemar",
        "holm",
        "bootstrap",
        "quadratic weighted",
        "nested cv",
    ]
    for term in forbidden:
        assert term not in source_text, f"Found removed term in notebook: {term}"
