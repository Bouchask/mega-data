import json
import threading
import unittest
from http.server import HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from api.health import handler as HealthHandler
from api.models import handler as ModelsHandler
from api.predict import handler as PredictHandler
from vercel_backend.catalog import available_models
from vercel_backend.model_service import predict_article


class APIHandlerTests(unittest.TestCase):
    def request(self, handler, method, path, payload=None):
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            request = Request(
                f"http://127.0.0.1:{server.server_port}{path}",
                data=body,
                method=method,
                headers={"Content-Type": "application/json"} if body else {},
            )
            try:
                with urlopen(request, timeout=30) as response:
                    return response.status, json.loads(response.read())
            except HTTPError as error:
                return error.code, json.loads(error.read())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_health_and_models_endpoints_report_all_models(self):
        health_status, health = self.request(HealthHandler, "GET", "/api/health")
        models_status, models = self.request(ModelsHandler, "GET", "/api/models")

        self.assertEqual(health_status, 200)
        self.assertTrue(health["models_ready"])
        self.assertEqual(models_status, 200)
        self.assertEqual(len(models["models"]), 6)

    def test_predict_endpoint_returns_normalized_class_scores(self):
        status, result = self.request(
            PredictHandler,
            "POST",
            "/api/predict",
            {
                "model_id": "tfidf_nb",
                "title": "Technology company announces new mobile phone",
                "content": (
                    "The company introduced a new smartphone today. The device uses "
                    "advanced technology and software."
                ),
            },
        )

        self.assertEqual(status, 200)
        self.assertIn(result["category"], {"business", "entertainment", "politics", "sport", "tech"})
        self.assertEqual(len(result["class_scores"]), 5)
        self.assertAlmostEqual(
            sum(score["score"] for score in result["class_scores"]),
            1.0,
            places=6,
        )

    def test_all_six_models_return_five_class_scores(self):
        for model in available_models():
            with self.subTest(model_id=model["id"]):
                result = predict_article(
                    model["id"],
                    "Technology company announces new mobile phone",
                    (
                        "The company introduced a new smartphone today. The device uses "
                        "advanced technology and software."
                    ),
                )
                self.assertEqual(len(result["class_scores"]), 5)
                self.assertAlmostEqual(
                    sum(score["score"] for score in result["class_scores"]),
                    1.0,
                    places=6,
                )

    def test_predict_endpoint_rejects_unknown_model(self):
        status, result = self.request(
            PredictHandler,
            "POST",
            "/api/predict",
            {"model_id": "unknown", "title": "An article", "content": "Some text"},
        )

        self.assertEqual(status, 400)
        self.assertEqual(result["error"], "Modele inconnu.")


if __name__ == "__main__":
    unittest.main()
