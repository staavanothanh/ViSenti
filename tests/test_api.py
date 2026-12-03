"""Integration tests for Flask routes, HTML form, JSON API, and static assets."""

import unittest

from src.web import create_app


class TestFlaskAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def test_health_and_drift_endpoints(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertIn("drift_status", data)

        drift_res = self.client.get("/drift")
        self.assertEqual(drift_res.status_code, 200)
        drift_data = drift_res.get_json()
        self.assertIn("avg_oov_rate", drift_data)
        self.assertIn("status", drift_data)

    def test_landing_page_get_and_form_post(self):
        res_get = self.client.get("/")
        self.assertEqual(res_get.status_code, 200)
        html = res_get.get_data(as_text=True)
        self.assertIn("ViSenti", html)
        self.assertIn("id=\"backToTop\"", html)

        res_post = self.client.post("/", data={"comment": "Ship nhanh nhưng quality hơi fail"})
        self.assertEqual(res_post.status_code, 200)
        self.assertIn("Negative", res_post.get_data(as_text=True))

    def test_predict_json_api(self):
        res = self.client.post(
            "/predict",
            json={"comment": "sp okie lắm nha, nv rep tin nhắn nhanh, ko có j chê"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["sentiment"], "Positive")
        self.assertGreaterEqual(data["score"], 0.60)
        self.assertLessEqual(data["score"], 1.0)

    def test_predict_validation_errors(self):
        res_empty = self.client.post("/predict", json={})
        self.assertEqual(res_empty.status_code, 400)

        res_punct = self.client.post("/predict", json={"comment": "!!!"})
        self.assertEqual(res_punct.status_code, 422)

        res_long = self.client.post("/predict", json={"comment": "a" * 1001})
        self.assertEqual(res_long.status_code, 400)

    def test_static_assets_served(self):
        with self.client.get("/static/icons/python.svg") as res_icon:
            self.assertEqual(res_icon.status_code, 200)
        with self.client.get("/static/diagrams/diagram.js") as res_js:
            self.assertEqual(res_js.status_code, 200)
        with self.client.get("/favicon.ico") as res_fav:
            self.assertEqual(res_fav.status_code, 200)


if __name__ == "__main__":
    unittest.main()
