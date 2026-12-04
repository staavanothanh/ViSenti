"""Unit tests for Joblib continuous score [0, 1] regressor and SentimentService."""

import unittest

from src.config import MODEL_PATH, NEUTRAL_HIGH, NEUTRAL_LOW
from src.predictor import SentimentService


class TestSentimentModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = SentimentService(track_drift=False)

    def test_model_file_exists_and_loads(self):
        self.assertTrue(MODEL_PATH.exists())
        self.assertIsNotNone(self.service.model)
        self.assertIn("mae", self.service.metrics)
        self.assertIn("band_accuracy", self.service.metrics)

    def test_standard_vietnamese_continuous_scores(self):
        pos = self.service.predict("Sản phẩm xài rất mượt, pin trâu, đáng tiền")
        self.assertGreaterEqual(pos["score"], NEUTRAL_HIGH)
        self.assertLessEqual(pos["score"], 1.0)
        self.assertEqual(pos["sentiment"], "Positive")

        neu = self.service.predict("Sản phẩm bình thường, giao hàng đúng hẹn, tạm ổn trong tầm giá")
        self.assertGreater(neu["score"], NEUTRAL_LOW)
        self.assertLess(neu["score"], NEUTRAL_HIGH)
        self.assertEqual(neu["sentiment"], "Neutral")

        neg = self.service.predict("Giao hàng quá chậm, đóng gói sơ sài, rất thất vọng")
        self.assertLessEqual(neg["score"], NEUTRAL_LOW)
        self.assertGreaterEqual(neg["score"], 0.0)
        self.assertEqual(neg["sentiment"], "Negative")

    def test_code_mixing_and_sarcasm(self):
        codemix = self.service.predict("Ship nhanh nhưng quality hơi fail, không đáng tiền")
        self.assertEqual(codemix["zone"], "neg")

        sarcasm_neg = self.service.predict("Đẹp xuất sắc luôn á, mặc đúng 1 lần rách luôn")
        self.assertEqual(sarcasm_neg["zone"], "neg")

        sarcasm_pos = self.service.predict("Xấu điên đảo, lỡ tay mua hẳn 3 cái rồi")
        self.assertEqual(sarcasm_pos["zone"], "pos")

    def test_empty_after_cleaning_raises(self):
        with self.assertRaises(ValueError):
            self.service.predict("!!! ??? ...")

    def test_unaccented_and_semi_accented_vietnamese(self):
        unacc_sarcasm = self.service.predict("dep xuat sac luon a, moi mac 3 lan ma rach roi")
        self.assertEqual(unacc_sarcasm["zone"], "neg")

        mixed_unacc = self.service.predict("sp này khong dep lam mà cost hoi cao, mn k nên mua nhé")
        self.assertEqual(mixed_unacc["zone"], "neg")

        unacc_pos = self.service.predict("san pham xai rat muot, pin trau, dang tien")
        self.assertEqual(unacc_pos["zone"], "pos")


if __name__ == "__main__":
    unittest.main()
