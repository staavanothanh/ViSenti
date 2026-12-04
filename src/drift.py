"""Data Drift monitoring core for continuous sentiment regression telemetry."""

from datetime import datetime, timezone
import json
from pathlib import Path

from src.config import DRIFT_LOG_PATH, NEUTRAL_HIGH, NEUTRAL_LOW, OOV_WARNING_THRESHOLD
from src.preprocessing import strip_accents


class DriftMonitor:
    """Tracks out-of-vocabulary (OOV) rate, average score shift, and uncertain predictions."""

    def __init__(
        self,
        pipeline,
        metrics: dict | None = None,
        log_path: Path = DRIFT_LOG_PATH,
    ):
        self.log_path = Path(log_path)
        self.vocab, self.unaccented_vocab = self._extract_vocabularies(pipeline)
        data_stats = (metrics or {}).get("data_stats", {})
        pos = data_stats.get("positive_count", 0)
        neu = data_stats.get("neutral_count", 0)
        total = data_stats.get("total_after_clean", 0)
        self.baseline_avg_score = round((pos + 0.5 * neu) / total, 3) if total else 0.5

    @staticmethod
    def _extract_vocabularies(pipeline) -> tuple[set[str], set[str]]:
        word_vocab: set[str] = set()
        unaccented_vocab: set[str] = set()
        try:
            features = pipeline.named_steps.get("features")
            if features is not None:
                for name, trans in features.transformer_list:
                    if name == "word_tfidf" and hasattr(trans, "vocabulary_"):
                        word_vocab = set(trans.vocabulary_.keys())
                    elif name == "unaccented_tfidf" and hasattr(trans, "vocabulary_"):
                        unaccented_vocab = set(trans.vocabulary_.keys())
        except Exception:
            pass
        return word_vocab, unaccented_vocab

    def compute_oov_rate(self, cleaned_text: str) -> float:
        tokens = cleaned_text.split()
        if not tokens or (not self.vocab and not self.unaccented_vocab):
            return 0.0
        unseen = sum(
            1
            for tok in tokens
            if (tok not in self.vocab) and (strip_accents(tok) not in self.unaccented_vocab)
        )
        return round(unseen / len(tokens), 3)

    def record(self, cleaned_text: str, score: float, label: int) -> dict:
        oov_rate = self.compute_oov_rate(cleaned_text)
        is_uncertain = (NEUTRAL_LOW < score < NEUTRAL_HIGH) and (oov_rate > OOV_WARNING_THRESHOLD)
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oov_rate": oov_rate,
            "score": round(score, 4),
            "label": label,
            "uncertain": is_uncertain,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return {
            "oov_rate": round(oov_rate * 100, 1),
            "is_uncertain": is_uncertain,
        }

    def get_summary(self, window: int = 100) -> dict:
        if not self.log_path.exists():
            return {
                "status": "healthy",
                "total_requests": 0,
                "avg_oov_rate": 0.0,
                "avg_score": self.baseline_avg_score,
                "baseline_avg_score": self.baseline_avg_score,
                "uncertain_rate": 0.0,
                "alerts": [],
            }

        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        recent = []
        for line in lines[-window:]:
            if not line.strip():
                continue
            item = json.loads(line)
            if "score" in item:
                recent.append(item)

        if not recent:
            return {
                "status": "healthy",
                "total_requests": 0,
                "avg_oov_rate": 0.0,
                "avg_score": self.baseline_avg_score,
                "baseline_avg_score": self.baseline_avg_score,
                "uncertain_rate": 0.0,
                "alerts": [],
            }

        n = len(recent)
        avg_oov = round(sum(r["oov_rate"] for r in recent) / n * 100, 1)
        avg_score = round(sum(r["score"] for r in recent) / n, 3)
        uncertain_rate = round(sum(1 for r in recent if r.get("uncertain")) / n * 100, 1)

        alerts = []
        if avg_oov > OOV_WARNING_THRESHOLD * 100:
            alerts.append(f"Tỷ lệ từ lạ (OOV) trung bình cao ({avg_oov}%).")
        if uncertain_rate > 35.0:
            alerts.append(f"Nhiều dự đoán rơi vào vùng nghi ngờ ({uncertain_rate}%).")

        return {
            "status": "warning" if alerts else "healthy",
            "total_requests": len(lines),
            "avg_oov_rate": avg_oov,
            "avg_score": avg_score,
            "baseline_avg_score": self.baseline_avg_score,
            "uncertain_rate": uncertain_rate,
            "alerts": alerts,
        }
