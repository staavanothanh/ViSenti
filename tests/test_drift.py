"""Unit tests for Data Drift monitoring core (continuous score telemetry)."""

import tempfile
import unittest
from pathlib import Path

from src.drift import DriftMonitor


class _DummyTfidf:
    vocabulary_ = {"sản": 0, "phẩm": 1, "tốt": 2, "đẹp": 3, "tệ": 4}


class _DummyFeatures:
    transformer_list = [("word_tfidf", _DummyTfidf())]


class _DummyPipeline:
    named_steps = {"features": _DummyFeatures()}


class TestDriftMonitor(unittest.TestCase):
    def test_oov_rate_and_warning_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "drift.jsonl"
            monitor = DriftMonitor(
                pipeline=_DummyPipeline(),
                metrics={"data_stats": {"positive_count": 60, "neutral_count": 20, "total_after_clean": 100}},
                log_path=log_file,
            )

            sig_clean = monitor.record("sản phẩm tốt", score=0.92, label=1)
            self.assertEqual(sig_clean["oov_rate"], 0.0)
            self.assertFalse(sig_clean["is_uncertain"])

            sig_drift = monitor.record("skibidi delulu flex", score=0.51, label=2)
            self.assertEqual(sig_drift["oov_rate"], 100.0)
            self.assertTrue(sig_drift["is_uncertain"])

            summary = monitor.get_summary()
            self.assertEqual(summary["total_requests"], 2)
            self.assertEqual(summary["status"], "warning")
            self.assertTrue(len(summary["alerts"]) >= 1)


if __name__ == "__main__":
    unittest.main()
