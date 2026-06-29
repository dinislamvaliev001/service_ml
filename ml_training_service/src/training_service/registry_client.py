"""Model registry operations."""

import json
import joblib
import os
import glob
from pathlib import Path
from datetime import datetime
from loguru import logger

from src.common.config import settings


def register_model(
    model_object,
    metrics: dict,
    model_prefix_name: str,
    model_version: str,
) -> str:
    """
    Saves a model artifact to the registry, cleans up old models,
    and updates the central registry.json file.
    """
    registry_base_path = Path(settings.model_registry_path)
    models_path = registry_base_path / settings.model_artifacts_dir
    registry_json_path = registry_base_path / settings.model_registry_filename
    
    os.makedirs(models_path, exist_ok=True)
    
    # 1. Generate filename and save the model artifact
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_filename = f"{model_prefix_name}_v{model_version}_{timestamp}{settings.model_file_extension}"
    model_filepath = models_path / model_filename

    try:
        joblib.dump(model_object, model_filepath)
        logger.info(f"Model artifact saved to: {model_filepath}")
    except Exception as e:
        logger.error(f"Failed to save model artifact: {e}")
        raise

    # 2. Clean up old model files (keep the latest 6)
    all_models = sorted(
        # glob.glob(str(models_path / f"{model_prefix_name}_*.joblib")),
        glob.glob(str(models_path / f"{model_prefix_name}_*{settings.model_file_extension}")),
        key=os.path.getmtime,
        reverse=True
    )
    if len(all_models) > 6:
        for old_model_path in all_models[6:]:
            try:
                os.remove(old_model_path)
                logger.info(f"Removed old model artifact: {old_model_path}")
            except OSError as e:
                logger.error(f"Error removing old model {old_model_path}: {e}")

    # 3. Update the central registry.json
    registry_data = []
    if os.path.exists(registry_json_path):
        try:
            with open(registry_json_path, "r") as f:
                registry_data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            # logger.warning("Could not read registry.json. A new one will be created.")
            logger.warning(f"Could not read {settings.model_registry_filename}. A new one will be created.")
            registry_data = []

    new_entry = {
        "model_name": model_filename,
        "version": model_version,
        "creation_date": datetime.now().isoformat(),
        "metrics": metrics,
        "path": str(model_filepath.relative_to(registry_base_path))
    }
    registry_data.append(new_entry)

    try:
        with open(registry_json_path, "w") as f:
            json.dump(registry_data, f, indent=4)
        logger.info(f"Updated model registry at: {registry_json_path}")
    except Exception as e:
        logger.error(f"Failed to update registry.json: {e}")
        raise
        
    return model_filename