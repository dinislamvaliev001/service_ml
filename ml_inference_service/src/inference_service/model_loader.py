"""Model loading utilities."""

import json
import joblib
from pathlib import Path
from loguru import logger

from src.common.config import settings  # путь к модели и registry.json


class ModelLoader:
    """Loads and manages the ML model and its metadata."""

    def __init__(self):
        self.model = None
        self.current_model_metadata = None
        self.load_latest_model()

    def load_latest_model(self):
        """Load latest model from registry.json."""
        try:
            # registry_path = Path(settings.model_registry_path) / "registry.json"
            registry_path = Path(settings.model_registry_path) / settings.model_registry_filename
            logger.info(f"Reading registry: {registry_path}")

            if not registry_path.exists():
                # logger.warning("registry.json not found")
                logger.warning("registry.json not found")
                return

            with open(registry_path) as f:
                registry = json.load(f)

            if not registry:
                # logger.warning("registry.json empty")
                logger.warning(f"{settings.model_registry_filename} empty")
                return

            # Берём последнюю модель по дате создания
            latest = sorted(
                registry,
                key=lambda x: x["creation_date"],
                reverse=True,
            )[0]

            self.current_model_metadata = latest

            # Загружаем сам файл модели
            model_relative_path = latest["path"]
            self.load_model(model_relative_path)

        except Exception as e:
            logger.exception("Failed loading latest model")
            self.model = None

    def load_model(self, relative_path: str):
        """Load model using path from registry.json."""
        full_path = Path(settings.model_registry_path) / relative_path
        logger.info(f"Full model path: {full_path}")

        if not full_path.exists():
            raise FileNotFoundError(f"Model not found: {full_path}")

        self.model = joblib.load(full_path)
        logger.success(f"Model loaded: {relative_path}")


# Создаём глобальный экземпляр
model_loader = ModelLoader()