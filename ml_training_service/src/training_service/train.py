"""Training pipeline entrypoint."""

from time import perf_counter
from datetime import timedelta, datetime
import numpy as np
from loguru import logger

# Import the centralized settings and the main training function
from src.common.config import settings
from src.training_service.train_predict_tools import train_predict_churn
from src.common.logging import setup_logger

# Apply the centralized logging configuration
setup_logger()

np.random.seed(settings.random_seed)
# ----------------------------------------------------------------------
# Основной запуск
# ----------------------------------------------------------------------
if __name__ == "__main__":
    t1 = perf_counter()

    logger.info("Starting training pipeline...")
    logger.info(f"Configuration: score_mode={settings.score_mode}, model_version={settings.model_version}")

    # Call the main training function with parameters from the settings object
    train_predict_churn(
        score_mode=settings.score_mode,
        model_folder=settings.model_registry_path,
        model_prefix_name=settings.model_prefix_name,
        model_version=settings.model_version,
        rnd_state=settings.random_seed,
        gain_matrix=np.array(settings.gain_matrix),
        most_avail_dt_rep=datetime.now().strftime("%Y-%m-%d"),
        file_path=settings.train_data_path,
    )

    logger.info(
        f"Training task completed in: {timedelta(seconds=perf_counter() - t1)}"
    )