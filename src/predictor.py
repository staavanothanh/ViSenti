"""Model loading, calibrated continuous score [0, 1] inference, and Data Drift telemetry."""

import json
from pathlib import Path

import joblib

from src.config import DRIFT_LOG_PATH, METRICS_PATH, MODEL_PATH, NEUTRAL_HIGH, NEUTRAL_LOW
from src.drift import DriftMonitor
from src.modeling import probs_to_continuous_score
from src.preprocessing import clean_text


class SentimentService:
    """Encapsulates deserialized Joblib model, metrics, and Data Drift monitoring."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
        drift_log_path: Path = DRIFT_LOG_PATH,
        track_drift: bool = True,
    ):
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.model = joblib.load(self.model_path)
        self.metrics = (
            json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if self.metrics_path.exists()
            else {}
        )
        self.track_drift = track_drift
        self.drift_monitor = DriftMonitor(
            pipeline=self.model,
            metrics=self.metrics,
            log_path=drift_log_path,
        )

    def predict(self, raw_text: str) -> dict:
        """Clean text, compute expected continuous score in [0, 1], and map decision zone."""
        cleaned = clean_text(raw_text)
        if not cleaned:
            raise ValueError("Bình luận không hợp lệ hoặc không chứa ký tự có nghĩa sau khi làm sạch.")

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba([cleaned])
            classes = self.model.named_steps["clf"].classes_
            score = round(float(probs_to_continuous_score(proba, classes)[0]), 4)
        else:
            raw_pred = float(self.model.predict([cleaned])[0])
            score = round(float(min(1.0, max(0.0, raw_pred))), 4)
        score_pct = round(score * 100, 1)

        if score >= NEUTRAL_HIGH:
            label, zone, sentiment, sentiment_vi = 1, "pos", "Positive", "Tích cực"
        elif score <= NEUTRAL_LOW:
            label, zone, sentiment, sentiment_vi = 0, "neg", "Negative", "Tiêu cực"
        else:
            label, zone, sentiment, sentiment_vi = 2, "neu", "Neutral", "Trung lập"

        drift_signal = (
            self.drift_monitor.record(cleaned, score, label)
            if self.track_drift
            else {
                "oov_rate": round(self.drift_monitor.compute_oov_rate(cleaned) * 100, 1),
                "is_uncertain": False,
            }
        )

        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "score": score,
            "score_pct": score_pct,
            "label": label,
            "zone": zone,
            "sentiment": sentiment,
            "sentiment_vi": sentiment_vi,
            "thresholds": {
                "neutral_low": NEUTRAL_LOW,
                "neutral_high": NEUTRAL_HIGH,
            },
            "drift_signal": drift_signal,
        }

    def get_drift_summary(self) -> dict:
        return self.drift_monitor.get_summary()
