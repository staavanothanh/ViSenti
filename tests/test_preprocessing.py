"""Unit tests for Vietnamese text cleaning and normalization."""

import unittest

from src.preprocessing import clean_text, strip_accents, strip_partial_accents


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

    def test_accent_stripping_and_unaccented_teencode(self):
        self.assertEqual(strip_accents("Đẹp xuất sắc luôn á"), "Dep xuat sac luon a")
        partial = strip_partial_accents("Sản phẩm đẹp xuất sắc luôn", ratio=0.5)
        self.assertNotEqual(partial, "Sản phẩm đẹp xuất sắc luôn")
        self.assertEqual(strip_accents(partial), "San pham dep xuat sac luon")
        self.assertEqual(clean_text("khong dep lam"), "không_dep lam")
        self.assertEqual(clean_text("mn bthg"), "mọi người bình thường")


if __name__ == "__main__":
    unittest.main()
