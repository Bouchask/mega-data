import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .preprocessing import prepare_document


LOGGER = logging.getLogger(__name__)
BACKEND_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BACKEND_ROOT / "notebook" / "results"

MODEL_SPECS = [
    {
        "id": "tfidf_nb",
        "name": "TF-IDF + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Aucune",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__naive_bayes_nb_model",
    },
    {
        "id": "tfidf_variance_nb",
        "name": "TF-IDF + Variance Threshold + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Variance Threshold",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__variance_threshold__naive_bayes_nb_model",
    },
    {
        "id": "tfidf_chi2_nb",
        "name": "TF-IDF + Chi-square + Naive Bayes",
        "representation": "TF-IDF",
        "selection": "Chi-square",
        "classifier": "Naive Bayes",
        "artifact": "tf-idf__chi-square__naive_bayes_nb_model",
    },
    {
        "id": "tfidf_knn",
        "name": "TF-IDF + KNN",
        "representation": "TF-IDF",
        "selection": "Aucune",
        "classifier": "KNN",
        "artifact": "tf-idf__knn_knn.joblib",
    },
    {
        "id": "tfidf_variance_knn",
        "name": "TF-IDF + Variance Threshold + KNN",
        "representation": "TF-IDF",
        "selection": "Variance Threshold",
        "classifier": "KNN",
        "artifact": "tf-idf__variance_threshold__knn_knn.joblib",
    },
    {
        "id": "tfidf_chi2_knn",
        "name": "TF-IDF + Chi-square + KNN",
        "representation": "TF-IDF",
        "selection": "Chi-square",
        "classifier": "KNN",
        "artifact": "tf-idf__chi-square__knn_knn.joblib",
    },
]


class ModelArtifactsError(RuntimeError):
    pass


def _ensure_java():
    candidates = [
        Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
        Path("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
    ]
    if not os.environ.get("JAVA_HOME"):
        java_home = next((path for path in candidates if path.exists()), None)
        if java_home is None:
            raise ModelArtifactsError(
                "Java 17 introuvable. Installez openjdk@17 et configurez JAVA_HOME."
            )
        os.environ["JAVA_HOME"] = str(java_home)
        os.environ["PATH"] = str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")


def available_models():
    if not ARTIFACTS_DIR.is_dir():
        return []
    available = []
    result_path = ARTIFACTS_DIR / "final_results.csv"
    metrics_by_name = {}
    if result_path.exists():
        result_df = pd.read_csv(result_path)
        metrics_by_name = {
            row["Experiment"]: {
                "accuracy": float(row["Accuracy"]),
                "precision_macro": float(row["Precision Macro"]),
                "recall_macro": float(row["Recall Macro"]),
                "f1_macro": float(row["F1 Macro"]),
            }
            for _, row in result_df.iterrows()
        }

    for spec in MODEL_SPECS:
        artifact_path = ARTIFACTS_DIR / spec["artifact"]
        if artifact_path.exists():
            available.append({
                **spec,
                "test_metrics": metrics_by_name.get(spec["name"]),
            })
    return available


@lru_cache(maxsize=1)
def _runtime():
    _ensure_java()
    from pyspark.ml.classification import NaiveBayesModel
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import ChiSqSelectorModel, StringIndexerModel
    from pyspark.sql import SparkSession

    required = [
        ARTIFACTS_DIR / "label_indexer_model",
        ARTIFACTS_DIR / "tfidf_pipeline_model",
        ARTIFACTS_DIR / "chisq_selector_model",
        ARTIFACTS_DIR / "variance_selector.joblib",
    ]
    missing = [str(path) for path in required if not path.exists()]
    missing.extend(
        str(ARTIFACTS_DIR / spec["artifact"])
        for spec in MODEL_SPECS
        if not (ARTIFACTS_DIR / spec["artifact"]).exists()
    )
    if missing:
        raise ModelArtifactsError(
            "Artefacts entraines manquants: " + ", ".join(missing)
        )

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("BBC-News-Classifier-API")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    runtime = {
        "spark": spark,
        "labels": StringIndexerModel.load(str(ARTIFACTS_DIR / "label_indexer_model")).labels,
        "tfidf": PipelineModel.load(str(ARTIFACTS_DIR / "tfidf_pipeline_model")),
        "chi2": ChiSqSelectorModel.load(str(ARTIFACTS_DIR / "chisq_selector_model")),
        "models": {},
        "variance": joblib.load(ARTIFACTS_DIR / "variance_selector.joblib"),
    }

    for spec in available_models():
        path = ARTIFACTS_DIR / spec["artifact"]
        if spec["classifier"] == "KNN":
            runtime["models"][spec["id"]] = joblib.load(path)
        else:
            runtime["models"][spec["id"]] = NaiveBayesModel.load(str(path))

    if not runtime["labels"]:
        raise ModelArtifactsError("L'indexeur de classes sauvegarde ne contient aucune etiquette.")
    return runtime


def _to_csr(vector):
    if hasattr(vector, "indices"):
        return sparse.csr_matrix(
            (vector.values, (np.zeros(len(vector.indices), dtype=np.int32), vector.indices)),
            shape=(1, vector.size),
            dtype=np.float64,
        )
    dense = np.asarray(vector, dtype=np.float64)
    return sparse.csr_matrix(dense.reshape(1, -1))


def _features_for_article(runtime, title, content):
    from pyspark.sql import functions as F

    prepared = prepare_document(title, content)
    if not prepared.strip():
        raise ValueError("Le titre et le contenu ne contiennent aucun terme exploitable.")

    spark = runtime["spark"]
    input_df = spark.createDataFrame([(prepared,)], ["text_prepared"])
    tfidf_df = runtime["tfidf"].transform(input_df).withColumn("_label", F.lit(0.0))
    tfidf_vector = tfidf_df.select("features").first().features
    chi_df = runtime["chi2"].transform(tfidf_df)
    chi_vector = chi_df.select("chi_features").first().chi_features

    return {
        "prepared": prepared,
        "tfidf_vector": tfidf_vector,
        "tfidf_sparse": _to_csr(tfidf_vector),
        "chi_vector": chi_vector,
        "chi_sparse": _to_csr(chi_vector),
    }


def predict_article(model_id, title, content):
    if model_id not in {spec["id"] for spec in MODEL_SPECS}:
        raise ValueError("Modele inconnu.")

    runtime = _runtime()
    if model_id not in runtime["models"]:
        raise ModelArtifactsError("Le modele demande n'est pas disponible.")

    features = _features_for_article(runtime, title, content)
    classifier = runtime["models"][model_id]
    spec = next(spec for spec in MODEL_SPECS if spec["id"] == model_id)

    if spec["classifier"] == "KNN":
        if spec["selection"] == "Variance Threshold":
            X = runtime["variance"].transform(features["tfidf_sparse"])
        elif spec["selection"] == "Chi-square":
            X = features["chi_sparse"]
        else:
            X = features["tfidf_sparse"]

        encoded_prediction = int(classifier.predict(X)[0])
        probability_map = {}
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(X)[0]
            probability_map = {
                int(label): float(probability)
                for label, probability in zip(classifier.classes_, probabilities)
            }
        confidence = probability_map.get(encoded_prediction)
    else:
        if spec["selection"] == "Chi-square":
            feature_df = runtime["spark"].createDataFrame(
                [(features["tfidf_vector"],)],
                ["features"],
            ).withColumn("_label", __import__("pyspark.sql.functions", fromlist=["lit"]).lit(0.0))
            feature_df = runtime["chi2"].transform(feature_df).select(
                F_col("chi_features").alias("features")
            )
        elif spec["selection"] == "Variance Threshold":
            selected = runtime["variance"].transform(features["tfidf_sparse"]).getrow(0)
            from pyspark.ml.linalg import Vectors

            vector = Vectors.sparse(
                selected.shape[1],
                selected.indices.tolist(),
                selected.data.tolist(),
            )
            feature_df = runtime["spark"].createDataFrame([(vector,)], ["features"])
        else:
            feature_df = runtime["spark"].createDataFrame(
                [(features["tfidf_vector"],)],
                ["features"],
            )

        prediction_row = classifier.transform(feature_df).select(
            "prediction", "probability"
        ).first()
        encoded_prediction = int(prediction_row.prediction)
        probabilities = prediction_row.probability.toArray()
        confidence = float(probabilities[encoded_prediction])
        probability_map = {
            index: float(probability)
            for index, probability in enumerate(probabilities)
        }

    if encoded_prediction < 0 or encoded_prediction >= len(runtime["labels"]):
        raise ModelArtifactsError("Le modele a retourne une classe hors de l'indexeur.")

    return {
        "model_id": model_id,
        "model_name": spec["name"],
        "category": runtime["labels"][encoded_prediction],
        "estimated_score": confidence,
        "class_scores": [
            {
                "category": label,
                "score": probability_map.get(index),
            }
            for index, label in enumerate(runtime["labels"])
        ],
        "processed_terms": len(features["prepared"].split()),
    }


def F_col(name):
    from pyspark.sql import functions as F

    return F.col(name)
