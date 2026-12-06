import json
from pathlib import Path
from typing import Any


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PUBLIC_MODEL_FIELDS = (
    "id",
    "name",
    "representation",
    "selection",
    "classifier",
    "artifact",
    "test_metrics",
)


class ModelArtifactsError(RuntimeError):
    pass


def available_models() -> list[dict[str, Any]]:
    catalog_path = ARTIFACTS_DIR / "models.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        models = catalog["models"]
        if not isinstance(models, list):
            raise TypeError("The models catalog must contain a list.")
        return [
            {key: model[key] for key in PUBLIC_MODEL_FIELDS}
            for model in models
        ]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ModelArtifactsError("Le catalogue de modèles est indisponible.") from exc


def health_payload() -> dict[str, Any]:
    required_files = (
        ARTIFACTS_DIR / "feature_bundle.json",
        ARTIFACTS_DIR / "models.json",
        ARTIFACTS_DIR / "variance_selector.joblib",
        ARTIFACTS_DIR / "tf-idf__knn_knn.joblib",
        ARTIFACTS_DIR / "tf-idf__variance_threshold__knn_knn.joblib",
        ARTIFACTS_DIR / "tf-idf__chi-square__knn_knn.joblib",
    )
    artifacts_available = all(path.is_file() for path in required_files)
    try:
        model_count = len(available_models())
    except ModelArtifactsError:
        model_count = 0
    models_ready = artifacts_available and model_count == 6

    return {
        "status": "ok" if models_ready else "error",
        "artifacts_available": artifacts_available,
        "models_ready": models_ready,
    }
