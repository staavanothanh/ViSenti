"""Unit tests for Vietnamese text cleaning and normalization."""

import unittest

from src.preprocessing import clean_text


class TestPreprocessing(unittest.TestCase):
    def test_teencode_and_negation_binding(self):
        self.assertEqual(clean_text("sp okie lắm nha, ko có j chê"), "sản phẩm ok lắm nha không_có j chê")
        self.assertEqual(clean_text("nv rep nhanh, bin trâu"), "nhân viên trả lời nhanh pin trâu")
        self.assertEqual(clean_text("hàng chưa tốt lắm"), "hàng chưa_tốt lắm")

    def test_emoticon_preservation(self):
        self.assertIn("emo_laugh", clean_text("đẹp quá trời :)))"))
        self.assertIn("emo_sad", clean_text("hàng lỗi rồi :("))

    def test_elongated_chars_and_urls(self):
        cleaned = clean_text("đẹpppp failllll https://example.com/abc")
        self.assertNotIn("http", cleaned)
        self.assertEqual(cleaned, "đẹp fail")

    def test_invalid_and_empty_inputs(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   !!!   "), "")
        self.assertEqual(clean_text(None), "")


if __name__ == "__main__":
    unittest.main()
