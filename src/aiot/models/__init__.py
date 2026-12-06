"""Model registry."""
from __future__ import annotations

from typing import Callable, Dict

from .base import BaseModel
from .dl import DLModel
from .ensemble import EnsembleModel
from .fda import FDAModel
from .ml import MLHGBModel
from .statistical import LinearARXModel, PersistenceModel


def model_factories() -> Dict[str, Callable[[], BaseModel]]:
    return {
        "persistence": PersistenceModel,
        "stats_arx": LinearARXModel,
        "fda": FDAModel,
        "ml_hgb": MLHGBModel,
        "dl_lstm": DLModel,
        "ensemble": lambda: EnsembleModel({
            "stats_arx": LinearARXModel,
            "fda": FDAModel,
            "ml_hgb": MLHGBModel,
        }),
    }


__all__ = [
    "BaseModel",
    "PersistenceModel",
    "LinearARXModel",
    "FDAModel",
    "MLHGBModel",
    "DLModel",
    "EnsembleModel",
    "model_factories",
]
