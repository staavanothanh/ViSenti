"""Centralized filesystem paths and configuration constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_sentiment.csv"
TEACHER_LABELS_PATH = DATA_DIR / "teacher_soft_labels.parquet"
LLM_TEACHER_LABELS_PATH = DATA_DIR / "llm_teacher_labels.parquet"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
DRIFT_LOG_PATH = MODELS_DIR / "drift_logs.jsonl"

LOW_CONFIDENCE_THRESHOLD = 65.0
OOV_WARNING_THRESHOLD = 0.35

# Continuous sentiment score [0.0, 1.0] decision thresholds
NEUTRAL_LOW = 0.40
NEUTRAL_HIGH = 0.60
MAX_COMMENT_LENGTH = 1000

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

RANDOM_STATE = 42
TEST_SIZE = 0.2
HOST = "127.0.0.1"
PORT = 5000
