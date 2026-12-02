from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge


Task = Literal["classification", "regression"]

MODEL_LADDER = (
    "mean-majority",
    "ridge",
    "rf-morgan",
    "lightgbm-rdkit",
    "gbdt-maplight-gin",
    "chemprop-v2-random",
    "chemprop-v2-chemeleon",
)


@dataclass(frozen=True)
class LadderResult:
    endpoint: str
    model: str
    model_version: str
    seed: int
    metric: str
    value: float


@dataclass(frozen=True)
class PretrainedWeightRegistry:
    artifact_name: str
    artifact_hash: str
    source: str
    card_reference: str

    def __post_init__(self) -> None:
        if not self.artifact_name or not self.artifact_hash or not self.source:
            raise ValueError("weight provenance and hash are required")
        if not self.card_reference:
            raise ValueError("weight artifact must reference a model card")


class ModelLadder:
    """Auditable classical ladder runner; frontier runtimes remain explicit non-results."""

    def __init__(
        self,
        *,
        endpoint: str,
        task: Task,
        seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    ) -> None:
        self.endpoint = endpoint
        self.task = task
        self.seeds = seeds

    def train_one(self, model_name: str, X: np.ndarray, y: np.ndarray, seed: int) -> object:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X and y must be two-dimensional and aligned")
        if model_name == "ridge":
            if self.task != "regression":
                raise ValueError("ridge ladder row is a regression baseline")
            return Ridge().fit(X, y)
        if model_name == "rf-morgan":
            if self.task == "classification":
                return RandomForestClassifier(
                    n_estimators=300, random_state=seed, n_jobs=-1
                ).fit(X, y)
            return RandomForestRegressor(
                n_estimators=300, random_state=seed, n_jobs=-1
            ).fit(X, y)
        raise ValueError(
            f"model '{model_name}' is not implemented; no synthetic result will be emitted"
        )

    def fit_family(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> list[object]:
        return [self.train_one(model_name, X_train, y_train, seed) for seed in self.seeds]
