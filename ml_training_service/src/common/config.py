"""Configuration loader."""

import json
import os
from dotenv import load_dotenv

load_dotenv()

def _parse_json_from_env(env_var: str, default: str) -> list | dict:
    """Helper to parse a JSON string from an environment variable."""
    value = os.getenv(env_var, default)
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        raise ValueError(f"Invalid JSON format for environment variable {env_var}")

class Settings:
    """Application settings, loaded from environment variables."""

    # --- Common settings ---
    model_registry_path: str = os.getenv(
        "MODEL_REGISTRY_PATH",
        "/app/model_registry",
    )
    random_seed: int = int(os.getenv("RANDOM_SEED", 1234))

    # Добавляем пути для файлов
    model_registry_filename: str = os.getenv("MODEL_REGISTRY_FILENAME", "registry.json")
    model_artifacts_dir: str = os.getenv("MODEL_ARTIFACTS_DIR", "models")
    model_file_extension: str = os.getenv("MODEL_FILE_EXTENSION", ".joblib")

    # --- Training settings ---
    train_data_path: str = os.getenv(
        "TRAIN_DATA_PATH",
        "data/raw/train.csv",
    )
    model_prefix_name: str = os.getenv(
        "MODEL_PREFIX_NAME",
        "mark_churn",
    )
    model_version: str = os.getenv("MODEL_VERSION", "1.0")

    metric_threshold: float = float(
        os.getenv("METRIC_THRESHOLD", 0.8)
    )

    score_mode: str = os.getenv("SCORE_MODE", "test")

    search_metric: str = os.getenv("SEARCH_METRIC", "roc_auc")

    gain_matrix: list[list[int]] = _parse_json_from_env(
        "GAIN_MATRIX",
        "[[0, -300], [-3000, 3000]]",
    )


settings = Settings()