import json
import logging
from http.server import BaseHTTPRequestHandler

from vercel_backend.catalog import ModelArtifactsError
from vercel_backend.http_utils import send_json
from vercel_backend.model_service import MAX_ARTICLE_LENGTH, predict_article


LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 1_000_000


class handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.headers.get_content_type() != "application/json":
            send_json(
                self,
                {"error": "Le corps de la requete doit etre au format application/json."},
                415,
            )
            return

        try:
            body_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            send_json(self, {"error": "En-tete Content-Length invalide."}, 400)
            return
        if body_length < 0:
            send_json(self, {"error": "En-tete Content-Length invalide."}, 400)
            return
        if body_length > MAX_BODY_BYTES:
            send_json(self, {"error": "La requete est trop volumineuse."}, 413)
            return

        try:
            raw_body = self.rfile.read(body_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            send_json(self, {"error": "JSON invalide."}, 400)
            return

        if not isinstance(payload, dict):
            send_json(self, {"error": "Le corps JSON doit etre un objet."}, 400)
            return

        model_id = payload.get("model_id")
        title = payload.get("title", "")
        content = payload.get("content", "")
        if not isinstance(model_id, str):
            send_json(self, {"error": "Le champ model_id est obligatoire."}, 400)
            return
        if not isinstance(title, str) or not isinstance(content, str):
            send_json(
                self,
                {"error": "Les champs title et content doivent etre des chaines."},
                400,
            )
            return
        if len(title) + len(content) > MAX_ARTICLE_LENGTH:
            send_json(
                self,
                {"error": f"L'article depasse la limite de {MAX_ARTICLE_LENGTH} caracteres."},
                413,
            )
            return
        if not title.strip() and not content.strip():
            send_json(self, {"error": "Saisissez un titre ou un contenu d'article."}, 400)
            return

        try:
            result = predict_article(model_id, title.strip(), content.strip())
        except ValueError as exc:
            send_json(self, {"error": str(exc)}, 400)
        except ModelArtifactsError as exc:
            LOGGER.error("Model artifacts unavailable: %s", exc)
            send_json(self, {"error": "Les artefacts du modele ne sont pas disponibles."}, 503)
        except RuntimeError as exc:
            LOGGER.exception("Model runtime error")
            send_json(self, {"error": str(exc)}, 503)
        except Exception:
            LOGGER.exception("Unexpected prediction failure")
            send_json(
                self,
                {"error": "La prediction a echoue. Consultez le journal du backend."},
                500,
            )
        else:
            send_json(self, result)
