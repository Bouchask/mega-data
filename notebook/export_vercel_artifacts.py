import csv
import json
import shutil
from pathlib import Path
from typing import Any

import nltk
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "notebook" / "results"
OUTPUT_DIR = ROOT / "vercel_backend" / "artifacts"
NLTK_DATA_DIR = ROOT / "vercel_backend" / "nltk_data"

MODEL_SPECS = [
    {
        "id": "tfidf_nb",
        "name": "TF-IDF + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Aucune",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__naive_bayes_nb_model",
        "kind": "naive_bayes",
        "feature_set": "tfidf",
    },
    {
        "id": "tfidf_variance_nb",
        "name": "TF-IDF + Variance Threshold + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Variance Threshold",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__variance_threshold__naive_bayes_nb_model",
        "kind": "naive_bayes",
        "feature_set": "variance",
    },
    {
        "id": "tfidf_chi2_nb",
        "name": "TF-IDF + Chi-square + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Chi-square",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__chi-square__naive_bayes_nb_model",
        "kind": "naive_bayes",
        "feature_set": "chi2",
    },
    {
        "id": "tfidf_knn",
        "name": "TF-IDF + KNN",
        "representation": "TF-IDF",
        "selection": "Aucune",
        "classifier": "KNN",
        "artifact": "tf-idf__knn_knn.joblib",
        "kind": "knn",
        "feature_set": "tfidf",
    },
    {
        "id": "tfidf_variance_knn",
        "name": "TF-IDF + Variance Threshold + KNN",
        "representation": "TF-IDF",
        "selection": "Variance Threshold",
        "classifier": "KNN",
        "artifact": "tf-idf__variance_threshold__knn_knn.joblib",
        "kind": "knn",
        "feature_set": "variance",
    },
    {
        "id": "tfidf_chi2_knn",
        "name": "TF-IDF + Chi-square + KNN",
        "representation": "TF-IDF",
        "selection": "Chi-square",
        "classifier": "KNN",
        "artifact": "tf-idf__chi-square__knn_knn.joblib",
        "kind": "knn",
        "feature_set": "chi2",
    },
]

NAIVE_BAYES_ARTIFACTS = {
    "tfidf_nb": "tf-idf__naive_bayes_nb_model",
    "tfidf_variance_nb": "tf-idf__variance_threshold__naive_bayes_nb_model",
    "tfidf_chi2_nb": "tf-idf__chi-square__naive_bayes_nb_model",
}

KNN_ARTIFACTS = {
    "tfidf_knn": "tf-idf__knn_knn.joblib",
    "tfidf_variance_knn": "tf-idf__variance_threshold__knn_knn.joblib",
    "tfidf_chi2_knn": "tf-idf__chi-square__knn_knn.joblib",
}


def _single_parquet_row(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("part-*.parquet"))
    if len(files) != 1:
        raise ValueError(f"Expected one Parquet part in {directory}, found {len(files)}.")
    rows = pq.read_table(files[0]).to_pylist()
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {files[0]}, found {len(rows)}.")
    return rows[0]


def _metadata(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("part-*.txt"))
    if len(files) != 1:
        raise ValueError(f"Expected one metadata part in {directory}, found {len(files)}.")
    return json.loads(files[0].read_text(encoding="utf-8"))


def _dense_matrix_rows(matrix: dict[str, Any]) -> list[list[float]]:
    rows = matrix["numRows"]
    columns = matrix["numCols"]
    values = matrix["values"]
    if len(values) != rows * columns:
        raise ValueError("Naive Bayes theta has an unexpected number of values.")

    if matrix["isTransposed"]:
        return [
            [float(value) for value in values[row * columns : (row + 1) * columns]]
            for row in range(rows)
        ]

    return [
        [float(values[column * rows + row]) for column in range(columns)]
        for row in range(rows)
    ]


def _read_metrics() -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    with (RESULTS_DIR / "final_results.csv").open(
        newline="", encoding="utf-8-sig"
    ) as csv_file:
        for row in csv.DictReader(csv_file):
            metrics[row["Experiment"]] = {
                "accuracy": float(row["Accuracy"]),
                "precision_macro": float(row["Precision Macro"]),
                "recall_macro": float(row["Recall Macro"]),
                "f1_macro": float(row["F1 Macro"]),
            }
    return metrics


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def export_artifacts() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for resource in ("wordnet", "averaged_perceptron_tagger_eng"):
        if not nltk.download(resource, download_dir=str(NLTK_DATA_DIR), quiet=True):
            raise RuntimeError(f"Unable to download required NLTK resource: {resource}")

    labels = _single_parquet_row(RESULTS_DIR / "label_indexer_model" / "data")[
        "labelsArray"
    ][0]
    vocabulary = _single_parquet_row(
        next((RESULTS_DIR / "tfidf_pipeline_model" / "stages").glob(
            "2_CountVectorizer*"
        ))
        / "data"
    )["vocabulary"]
    idf = _single_parquet_row(
        next((RESULTS_DIR / "tfidf_pipeline_model" / "stages").glob("3_IDF*"))
        / "data"
    )["idf"]["values"]
    tokenizer = _metadata(
        next((RESULTS_DIR / "tfidf_pipeline_model" / "stages").glob(
            "0_RegexTokenizer*"
        ))
        / "metadata"
    )["paramMap"]
    stopwords = _metadata(
        next((RESULTS_DIR / "tfidf_pipeline_model" / "stages").glob(
            "1_StopWordsRemover*"
        ))
        / "metadata"
    )["paramMap"]["stopWords"]
    chi_features = _single_parquet_row(
        RESULTS_DIR / "chisq_selector_model" / "data"
    )["selectedFeatures"]

    if len(vocabulary) != len(idf):
        raise ValueError("TF-IDF vocabulary and IDF dimensions do not match.")

    naive_bayes = {}
    for model_id, artifact_name in NAIVE_BAYES_ARTIFACTS.items():
        row = _single_parquet_row(RESULTS_DIR / artifact_name / "data")
        theta = _dense_matrix_rows(row["theta"])
        if len(theta) != len(labels):
            raise ValueError(f"{model_id} has an unexpected number of classes.")
        naive_bayes[model_id] = {
            "pi": [float(value) for value in row["pi"]["values"]],
            "theta": theta,
        }

    feature_bundle = {
        "labels": labels,
        "vocabulary": vocabulary,
        "idf": [float(value) for value in idf],
        "chi_features": chi_features,
        "stopwords": stopwords,
        "tokenizer": tokenizer,
        "naive_bayes": naive_bayes,
    }
    _write_json(OUTPUT_DIR / "feature_bundle.json", feature_bundle)

    metrics = _read_metrics()
    model_catalog = []
    for spec in MODEL_SPECS:
        model = dict(spec)
        model["test_metrics"] = metrics.get(spec["name"])
        model_catalog.append(model)
    _write_json(OUTPUT_DIR / "models.json", {"models": model_catalog})

    for artifact_name in KNN_ARTIFACTS.values():
        shutil.copy2(RESULTS_DIR / artifact_name, OUTPUT_DIR / artifact_name)
    shutil.copy2(
        RESULTS_DIR / "variance_selector.joblib",
        OUTPUT_DIR / "variance_selector.joblib",
    )

    print(
        f"Exported {len(model_catalog)} model entries, "
        f"{len(vocabulary)} TF-IDF terms, and {len(chi_features)} Chi-square features."
    )


if __name__ == "__main__":
    export_artifacts()
