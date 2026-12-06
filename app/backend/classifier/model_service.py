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
        "name": "TF-IDF + KNN-LSH",
        "representation": "TF-IDF",
        "selection": "Aucune",
        "classifier": "KNN-LSH",
        "metric_name": "TF-IDF + KNN",
        "artifact": "tfidf_knn_lsh_model",
        "reference": "tfidf_knn_lsh_reference",
        "config": "tfidf_knn_lsh_config.json",
    },
    {
        "id": "tfidf_variance_knn",
        "name": "TF-IDF + Variance Threshold + KNN-LSH",
        "representation": "TF-IDF",
        "selection": "Variance Threshold",
        "classifier": "KNN-LSH",
        "metric_name": "TF-IDF + Variance Threshold + KNN",
        "artifact": "tfidf_variance_knn_lsh_model",
        "reference": "tfidf_variance_knn_lsh_reference",
        "config": "tfidf_variance_knn_lsh_config.json",
    },
    {
        "id": "tfidf_chi2_knn",
        "name": "TF-IDF + Chi-square + KNN-LSH",
        "representation": "TF-IDF",
        "selection": "Chi-square",
        "classifier": "KNN-LSH",
        "metric_name": "TF-IDF + Chi-square + KNN",
        "artifact": "tfidf_chi2_knn_lsh_model",
        "reference": "tfidf_chi2_knn_lsh_reference",
        "config": "tfidf_chi2_knn_lsh_config.json",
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
        ready = artifact_path.exists()
        if spec["classifier"] == "KNN-LSH":
            ready = ready and (ARTIFACTS_DIR / spec["reference"]).exists() and (ARTIFACTS_DIR / spec["config"]).exists()
        if ready:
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
        for spec in MODEL_SPECS if spec["classifier"] != "KNN-LSH"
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
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "0.0.0.0")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    from pyspark.ml.feature import BucketedRandomProjectionLSHModel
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
        if spec["classifier"] == "KNN-LSH":
            runtime["models"][spec["id"]] = BucketedRandomProjectionLSHModel.load(str(path))
            runtime.setdefault("references", {})[spec["id"]] = spark.read.parquet(str(ARTIFACTS_DIR / spec["reference"]))
            with (ARTIFACTS_DIR / spec["config"]).open(encoding="utf-8") as config_file:
                runtime.setdefault("knn_config", {})[spec["id"]] = json.load(config_file)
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

    if spec["classifier"] == "KNN-LSH":
        from pyspark.ml.linalg import Vectors
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import Window, functions as F

        if spec["selection"] == "Variance Threshold":
            selected = runtime["variance"].transform(features["tfidf_sparse"]).getrow(0)
            query_vector = Vectors.sparse(selected.shape[1], selected.indices.tolist(), selected.data.tolist())
        elif spec["selection"] == "Chi-square":
            query_vector = features["chi_vector"]
        else:
            query_vector = features["tfidf_vector"]
        query = spark.createDataFrame([(-1, query_vector)], ["_query_id", "features"])
        query_hashes = classifier.transform(query).select("_query_id", "features", "_hashes")
        reference = runtime["references"][model_id]
        q = query_hashes.select("_query_id", "features", F.posexplode("_hashes").alias("_table", "_hash"))
        q = q.withColumn("_bucket", F.to_json(vector_to_array(F.col("_hash"))))
        t = reference.select("_doc_id", "_label", "features", F.posexplode("_hashes").alias("_table", "_hash"))
        t = t.withColumn("_bucket", F.to_json(vector_to_array(F.col("_hash"))))
        pairs = (q.alias("q").join(t.alias("t"), (F.col("q._table") == F.col("t._table")) & (F.col("q._bucket") == F.col("t._bucket")))
            .select(F.col("q._query_id"), F.col("q.features").alias("_qv"), F.col("t._doc_id").alias("_neighbor_id"), F.col("t._label").alias("_neighbor_label"), F.col("t.features").alias("_nv"))
            .dropDuplicates(["_query_id", "_neighbor_id"]))
        pairs = pairs.withColumn("_dist2", F.aggregate(F.zip_with(vector_to_array("_qv"), vector_to_array("_nv"), lambda x, y: (x-y)*(x-y)), F.lit(0.0), lambda acc, x: acc+x))
        config = runtime["knn_config"][model_id]
        neighbor_window = Window.partitionBy("_query_id").orderBy(F.col("_dist2").asc(), F.col("_neighbor_id").asc())
        neighbors = pairs.withColumn("_rank", F.row_number().over(neighbor_window)).where(F.col("_rank") <= int(config["k"]))
        votes = neighbors.groupBy("_neighbor_label").agg(F.count("*").alias("_votes"), F.min("_dist2").alias("_nearest"))
        winner = votes.orderBy(F.desc("_votes"), F.asc("_nearest"), F.asc("_neighbor_label")).first()
        if winner is None:
            majority = reference.groupBy("_label").count().orderBy(F.desc("count"), F.asc("_label")).first()
            encoded_prediction = int(majority["_label"])
            probability_map = {encoded_prediction: 1.0}
        else:
            encoded_prediction = int(winner["_neighbor_label"])
            vote_rows = votes.collect()
            vote_total = sum(int(row["_votes"]) for row in vote_rows)
            probability_map = {int(row["_neighbor_label"]): int(row["_votes"]) / vote_total for row in vote_rows}
        confidence = probability_map.get(encoded_prediction, 0.0)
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
            {"category": label, "score": probability_map.get(index, 0.0)}
            for index, label in enumerate(runtime["labels"])
        ],
        "processed_terms": len(features["prepared"].split()),
    }


def F_col(name):
    from pyspark.sql import functions as F

    return F.col(name)
