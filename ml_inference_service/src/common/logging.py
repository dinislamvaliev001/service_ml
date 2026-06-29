"""Logging configuration."""

from loguru import logger
import sys


def setup_logger() -> None:
    """Configure application logger."""
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="{time} | {level} | {name}:{function}:{line} | {message}",
    )