import json
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
from scipy import sparse

from .catalog import ARTIFACTS_DIR, ModelArtifactsError, available_models
from .preprocessing import prepare_document


MODEL_SPECS = {
    "tfidf_nb": {"kind": "naive_bayes", "feature_set": "tfidf"},
    "tfidf_variance_nb": {"kind": "naive_bayes", "feature_set": "variance"},
    "tfidf_chi2_nb": {"kind": "naive_bayes", "feature_set": "chi2"},
    "tfidf_knn": {"kind": "knn", "feature_set": "tfidf"},
    "tfidf_variance_knn": {"kind": "knn", "feature_set": "variance"},
    "tfidf_chi2_knn": {"kind": "knn", "feature_set": "chi2"},
}
MAX_ARTICLE_LENGTH = 30_500


@lru_cache(maxsize=1)
def _runtime() -> dict[str, Any]:
    try:
        bundle = json.loads(
            (ARTIFACTS_DIR / "feature_bundle.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactsError("Les artefacts portables du modèle sont indisponibles.") from exc

    labels = bundle.get("labels")
    vocabulary = bundle.get("vocabulary")
    idf = bundle.get("idf")
    if (
        not isinstance(labels, list)
        or not labels
        or not isinstance(vocabulary, list)
        or len(vocabulary) != len(idf or [])
    ):
        raise ModelArtifactsError("Le vocabulaire TF-IDF exporté est invalide.")

    models: dict[str, Any] = {}
    catalog = {model["id"]: model for model in available_models()}
    naive_bayes = bundle.get("naive_bayes", {})
    for spec in catalog.values():
        model_id = spec["id"]
        details = MODEL_SPECS.get(model_id)
        if details is None:
            raise ModelArtifactsError(f"Configuration absente pour {model_id}.")
        if details["kind"] == "knn":
            artifact_path = ARTIFACTS_DIR / spec["artifact"]
            if not artifact_path.is_file():
                raise ModelArtifactsError(f"Artefact manquant : {spec['artifact']}.")
            models[model_id] = joblib.load(artifact_path)
        else:
            parameters = naive_bayes.get(model_id)
            if not isinstance(parameters, dict):
                raise ModelArtifactsError(f"Paramètres Naive Bayes absents pour {model_id}.")
            theta = np.asarray(parameters.get("theta"), dtype=np.float64)
            pi = np.asarray(parameters.get("pi"), dtype=np.float64)
            expected_features = (
                len(bundle["chi_features"])
                if details["feature_set"] == "chi2"
                else len(vocabulary)
            )
            if theta.shape != (len(labels), expected_features) or pi.shape != (len(labels),):
                raise ModelArtifactsError(f"Dimensions Naive Bayes invalides pour {model_id}.")
            models[model_id] = {"theta": theta, "pi": pi}

    try:
        variance_selector = joblib.load(ARTIFACTS_DIR / "variance_selector.joblib")
    except (OSError, ValueError, EOFError) as exc:
        raise ModelArtifactsError("Le sélecteur de variance est indisponible.") from exc

    return {
        "bundle": bundle,
        "labels": labels,
        "vocabulary_index": {term: index for index, term in enumerate(vocabulary)},
        "stopwords": set(bundle["stopwords"]),
        "models": models,
        "catalog": catalog,
        "variance": variance_selector,
    }


def _features_for_article(
    runtime: dict[str, Any],
    title: str,
    content: str,
) -> tuple[str, sparse.csr_matrix]:
    bundle = runtime["bundle"]
    prepared = prepare_document(title, content, runtime["stopwords"])
    if not prepared.strip():
        raise ValueError("Le titre et le contenu ne contiennent aucun terme exploitable.")

    tokenizer = bundle["tokenizer"]
    tokens = re.split(tokenizer["pattern"], prepared.lower())
    min_token_length = int(tokenizer["minTokenLength"])
    tokens = [
        token
        for token in tokens
        if len(token) >= min_token_length and token not in runtime["stopwords"]
    ]

    vocabulary_index = runtime["vocabulary_index"]
    idf = bundle["idf"]
    term_counts = Counter(tokens)
    indexed_counts = sorted(
        (
            (vocabulary_index[token], count * idf[vocabulary_index[token]])
            for token, count in term_counts.items()
            if token in vocabulary_index
        ),
        key=lambda item: item[0],
    )
    feature_count = len(bundle["vocabulary"])
    if indexed_counts:
        indices = np.fromiter((item[0] for item in indexed_counts), dtype=np.int32)
        values = np.fromiter((item[1] for item in indexed_counts), dtype=np.float64)
        vector = sparse.csr_matrix(
            (values, indices, np.array([0, len(indices)], dtype=np.int32)),
            shape=(1, feature_count),
        )
    else:
        vector = sparse.csr_matrix((1, feature_count), dtype=np.float64)

    return prepared, vector


def _selected_features(
    runtime: dict[str, Any],
    feature_set: str,
    tfidf_vector: sparse.csr_matrix,
) -> sparse.csr_matrix:
    if feature_set == "chi2":
        return tfidf_vector[:, runtime["bundle"]["chi_features"]]
    if feature_set == "variance":
        return runtime["variance"].transform(tfidf_vector)
    return tfidf_vector


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def predict_article(model_id: str, title: str, content: str) -> dict[str, Any]:
    details = MODEL_SPECS.get(model_id)
    if details is None:
        raise ValueError("Modele inconnu.")

    runtime = _runtime()
    classifier = runtime["models"].get(model_id)
    if classifier is None:
        raise ModelArtifactsError("Le modele demande n'est pas disponible.")

    prepared, tfidf_vector = _features_for_article(runtime, title, content)
    features = _selected_features(runtime, details["feature_set"], tfidf_vector)
    if details["kind"] == "knn":
        encoded_prediction = int(classifier.predict(features)[0])
        probabilities = classifier.predict_proba(features)[0]
        probability_map = {
            int(label): float(probability)
            for label, probability in zip(classifier.classes_, probabilities)
        }
    else:
        scores = classifier["pi"] + np.asarray(
            features @ classifier["theta"].T
        ).reshape(-1)
        probabilities = _softmax(scores)
        encoded_prediction = int(np.argmax(probabilities))
        probability_map = {
            index: float(probability)
            for index, probability in enumerate(probabilities)
        }

    labels = runtime["labels"]
    if encoded_prediction < 0 or encoded_prediction >= len(labels):
        raise ModelArtifactsError("Le modele a retourne une classe hors de l'indexeur.")

    return {
        "model_id": model_id,
        "model_name": runtime["catalog"][model_id]["name"],
        "category": labels[encoded_prediction],
        "estimated_score": probability_map.get(encoded_prediction),
        "class_scores": [
            {"category": label, "score": probability_map.get(index)}
            for index, label in enumerate(labels)
        ],
        "processed_terms": len(prepared.split()),
    }
