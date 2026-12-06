from http.server import BaseHTTPRequestHandler
import logging

from vercel_backend.catalog import ModelArtifactsError, available_models
from vercel_backend.http_utils import send_json


LOGGER = logging.getLogger(__name__)


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        try:
            send_json(self, {"models": available_models()})
        except ModelArtifactsError:
            LOGGER.exception("Portable model catalog unavailable")
            send_json(self, {"error": "Le catalogue de modèles est indisponible."}, 503)
