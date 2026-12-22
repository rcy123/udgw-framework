"""Model registry: name -> factory(params) -> nn.Module."""

from __future__ import annotations

from typing import Callable

import torch.nn as nn


class UnknownModelError(KeyError):
    """Raised when a model name is not registered."""


_REGISTRY: dict[str, Callable[[dict], nn.Module]] = {}


def register(name: str):
    """Decorator registering a factory under ``name``."""

    def wrap(factory: Callable[[dict], nn.Module]):
        if name in _REGISTRY:
            raise RuntimeError(f"model {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return wrap


def available_models() -> list[str]:
    return sorted(_REGISTRY)


def build_model(name: str, params: dict | None = None) -> nn.Module:
    if name not in _REGISTRY:
        raise UnknownModelError(f"unknown model {name!r}; available: {available_models()}")
    return _REGISTRY[name](dict(params or {}))
