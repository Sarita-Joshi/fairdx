# fairdx/inference/registry.py

from typing import Dict, Type
from fairdx.inference.base import BaseLLM

REGISTRY: Dict[str, Type[BaseLLM]] = {}


def register_llm(name: str):
    """Decorator to register an LLM backend."""
    def wrapper(cls):
        REGISTRY[name.lower()] = cls
        return cls
    return wrapper


def get_llm(name: str, **kwargs) -> BaseLLM:
    key = name.lower()
    if key in REGISTRY:
        return REGISTRY[key](model_name=name, **kwargs)
    raise ValueError(f"Unknown model: {name}. Registered: {list(REGISTRY.keys())}")
