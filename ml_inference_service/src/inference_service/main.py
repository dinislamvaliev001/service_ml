"""Inference service entrypoint."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from .routes import router as inference_router
from .watcher import start_watcher

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle events for the FastAPI application."""
    # Startup: Start the model watcher
    observer = start_watcher()
    yield
    # Shutdown: Stop the model watcher
    if observer:
        observer.stop()
        observer.join()

# Создаём FastAPI приложение
app = FastAPI(title="ML Inference Service", lifespan=lifespan)

# Подключаем роуты
app.include_router(inference_router)