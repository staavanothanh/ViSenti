"""Entrypoint to clean datasets, train/evaluate models, and persist with Joblib."""

from src.modeling import run_training

if __name__ == "__main__":
    run_training()
