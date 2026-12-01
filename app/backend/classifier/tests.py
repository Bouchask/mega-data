import json

from django.test import SimpleTestCase


class PredictionApiTests(SimpleTestCase):
    def test_predict_requires_json(self):
        response = self.client.post(
            "/api/predict/",
            data="{}",
            content_type="text/plain",
        )

        self.assertEqual(response.status_code, 415)

    def test_predict_rejects_empty_article(self):
        response = self.client.post(
            "/api/predict/",
            data=json.dumps({"model_id": "tfidf_nb", "title": "", "content": ""}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("article", response.json()["error"])

    def test_predict_rejects_unknown_model(self):
        response = self.client.post(
            "/api/predict/",
            data=json.dumps({
                "model_id": "not-a-model",
                "title": "Headline",
                "content": "Article body",
            }),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("inconnu", response.json()["error"])
