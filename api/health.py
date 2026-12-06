from http.server import BaseHTTPRequestHandler

from vercel_backend.catalog import health_payload
from vercel_backend.http_utils import send_json


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        send_json(self, health_payload())
