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

    # Добавляем пути для файлов
    model_registry_filename: str = os.getenv("MODEL_REGISTRY_FILENAME", "registry.json")
    model_artifacts_dir: str = os.getenv("MODEL_ARTIFACTS_DIR", "models")
    model_file_extension: str = os.getenv("MODEL_FILE_EXTENSION", ".joblib")

    # --- Inference settings ---
    current_model_name: str | None = os.getenv("CURRENT_MODEL_NAME")
    scoring_data_path: str = os.getenv("SCORING_DATA_PATH", "/app/data/raw/scoring.csv")
    scoring_output_path: str = os.getenv("SCORING_OUTPUT_PATH", "/app/data/raw/scoring_with_preds.csv")


settings = Settings()