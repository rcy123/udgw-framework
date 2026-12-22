"""Model registry and built-in architectures."""

from .registry import UnknownModelError, available_models, build_model, register
from . import unet  # noqa: F401  (registers "unet")

__all__ = ["UnknownModelError", "available_models", "build_model", "register"]
