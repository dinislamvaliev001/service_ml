# """Filesystem watcher to automatically reload models."""

# import os
# import time
# from loguru import logger
# from watchdog.observers import Observer
# from watchdog.events import FileSystemEventHandler

# from .model_loader import model_loader
# from src.common.config import settings

# class ModelUpdateHandler(FileSystemEventHandler):
#     """Event handler for new model files."""

#     def on_created(self, event):
#         if not event.is_directory and event.src_path.endswith(('.pkl', '.pickle', '.joblib')):
#             logger.info(f"New model file detected: {event.src_path}")
#             try:
#                 # Give the file a moment to be fully written
#                 time.sleep(1)
#                 filename = os.path.basename(event.src_path)
#                 model_loader.load_model(filename)
#                 logger.info(f"Successfully reloaded model: {filename}")
#             except Exception as e:
#                 logger.error(f"Failed to reload model {event.src_path}: {e}")

# def start_watcher():
#     """Starts the filesystem watcher in a background thread."""
#     # path = settings.MODEL_REGISTRY_PATH
#     path = settings.model_registry_path
#     if not os.path.exists(path):
#         logger.error(f"Model registry path does not exist: {path}. Watcher not started.")
#         return

#     event_handler = ModelUpdateHandler()
#     observer = Observer()
#     observer.schedule(event_handler, path, recursive=False)
#     observer.start()
#     logger.info(f"Started model watcher on directory: {path}")
#     return observer


"""Filesystem watcher to automatically reload models based on registry updates."""

import os
import time
import threading
from loguru import logger
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from src.common.config import settings
from .model_loader import model_loader


class RegistryUpdateHandler(FileSystemEventHandler):
    """Handles updates to registry.json and reloads the latest model."""

    def __init__(self, registry_filename: str = "registry.json", debounce_seconds: float = 0.5):
        super().__init__()
        self.registry_filename = registry_filename
        self.debounce_seconds = debounce_seconds
        self._last_reload_time = 0.0
        self._lock = threading.Lock()

    def on_modified(self, event):
        """Triggered when a file in the watched directory is modified."""
        if event.is_directory:
            return

        if not event.src_path.endswith(self.registry_filename):
            return

        now = time.time()

        # Debounce: ignore rapid consecutive events
        if now - self._last_reload_time < self.debounce_seconds:
            return

        with self._lock:
            logger.info("Detected registry.json update — reloading latest model")

            try:
                # Give filesystem a moment to finish writing
                time.sleep(0.2)

                model_loader.load_latest_model()

                self._last_reload_time = time.time()
                logger.success("Latest model successfully reloaded")

            except Exception as exc:
                logger.error(f"Failed to reload model after registry update: {exc}")


def start_watcher():
    """Starts filesystem watcher for registry.json in a background thread."""

    registry_path = settings.model_registry_path

    if not os.path.exists(registry_path):
        logger.error(
            f"Model registry path does not exist: {registry_path}. "
            "Watcher not started."
        )
        return None

    event_handler = RegistryUpdateHandler()
    observer = Observer()

    observer.schedule(
        event_handler,
        registry_path,
        recursive=False,
    )

    observer.start()

    logger.info(f"Started registry watcher on directory: {registry_path}")

    return observer