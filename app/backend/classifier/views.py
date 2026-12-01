import json
import logging

from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST

from .model_service import (
    ARTIFACTS_DIR,
    ModelArtifactsError,
    available_models,
    predict_article,
)


LOGGER = logging.getLogger(__name__)
MAX_ARTICLE_LENGTH = 30_500


@require_GET
def health(request):
    return JsonResponse({
        "status": "ok",
        "artifacts_available": ARTIFACTS_DIR.is_dir(),
        "models_ready": len(available_models()) > 0,
    })


@require_GET
def models(request):
    return JsonResponse({"models": available_models()})


@require_POST
def predict(request):
    if request.content_type != "application/json":
        return JsonResponse(
            {"error": "Le corps de la requete doit etre au format application/json."},
            status=415,
        )

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"error": "JSON invalide."}, status=400)

    if not isinstance(payload, dict):
        return JsonResponse({"error": "Le corps JSON doit etre un objet."}, status=400)

    model_id = payload.get("model_id")
    title = payload.get("title", "")
    content = payload.get("content", "")
    if not isinstance(model_id, str):
        return JsonResponse({"error": "Le champ model_id est obligatoire."}, status=400)
    if not isinstance(title, str) or not isinstance(content, str):
        return JsonResponse(
            {"error": "Les champs title et content doivent etre des chaines."},
            status=400,
        )
    if len(title) + len(content) > MAX_ARTICLE_LENGTH:
        return JsonResponse(
            {"error": f"L'article depasse la limite de {MAX_ARTICLE_LENGTH} caracteres."},
            status=413,
        )
    if not title.strip() and not content.strip():
        return JsonResponse(
            {"error": "Saisissez un titre ou un contenu d'article."},
            status=400,
        )

    try:
        result = predict_article(model_id, title.strip(), content.strip())
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except ModelArtifactsError as exc:
        LOGGER.error("Model artifacts unavailable: %s", exc)
        return JsonResponse(
            {"error": "Les artefacts du modele ne sont pas disponibles.", "detail": str(exc)},
            status=503,
        )
    except RuntimeError as exc:
        LOGGER.exception("Model runtime error")
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception:
        LOGGER.exception("Unexpected prediction failure")
        return JsonResponse(
            {"error": "La prediction a echoue. Consultez le journal du backend."},
            status=500,
        )

    return JsonResponse(result)
