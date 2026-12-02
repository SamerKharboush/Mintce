"""API response shape from spec §9 (ADR-0005, AGENTS rule 4).

Invariant: ``uncertainty`` and ``abstention`` are REQUIRED constructor arguments with
no defaults, so omission is a ``TypeError`` at construction time. Validation after the
fact cannot accidentally make them optional. ``abstention.verdict`` is always present
and never encoded as an HTTP error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from trustbioeval.abstention.policy import VERDICTS, Verdict

DomainStatus = Literal["in", "moderate", "out"]


def _finite(value: object, name: str) -> float:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


@dataclass(frozen=True)
class Uncertainty:
    """Required uncertainty block. Invariant: interval is ordered, coverage in [0, 1]."""

    method: str
    interval: tuple[float, float]
    coverage: float

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("method must be a non-empty string")
        if len(self.interval) != 2:
            raise ValueError("interval must have two endpoints")
        low, high = (_finite(v, "interval endpoint") for v in self.interval)
        if low > high:
            raise ValueError("interval lower endpoint exceeds upper endpoint")
        coverage = _finite(self.coverage, "coverage")
        if not 0.0 <= coverage <= 1.0:
            raise ValueError("coverage must lie in [0, 1]")
        object.__setattr__(self, "interval", (low, high))
        object.__setattr__(self, "coverage", coverage)


@dataclass(frozen=True)
class Abstention:
    """Required abstention block. Invariant: verdict in spec's four-value enum."""

    verdict: Verdict
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        reasons = tuple(self.reasons)
        if any(not isinstance(reason, str) or not reason for reason in reasons):
            raise ValueError("reasons must be non-empty machine-readable strings")
        object.__setattr__(self, "reasons", reasons)


@dataclass(frozen=True)
class ApplicabilityDomain:
    """Required domain block. Invariant: status in {in, moderate, out}."""

    status: DomainStatus
    similarity: float

    def __post_init__(self) -> None:
        if self.status not in {"in", "moderate", "out"}:
            raise ValueError("status must be one of in, moderate, out")
        object.__setattr__(self, "similarity", _finite(self.similarity, "similarity"))


@dataclass(frozen=True)
class PredictionResponse:
    """spec §9 payload. All fields required; no field has a default.

    Invariant: every constructed instance carries uncertainty AND abstention; a caller
    cannot omit them, pass ``None`` silently, or receive a response with no verdict.
    """

    compound_id: str
    endpoint: str
    prediction: float
    uncertainty: Uncertainty
    abstention: Abstention
    applicability_domain: ApplicabilityDomain
    model_version: str
    dataset_version: str

    def __post_init__(self) -> None:
        for name in ("compound_id", "endpoint", "model_version", "dataset_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.uncertainty, Uncertainty):
            raise ValueError("uncertainty must be an Uncertainty")
        if not isinstance(self.abstention, Abstention):
            raise ValueError("abstention must be an Abstention")
        if not isinstance(self.applicability_domain, ApplicabilityDomain):
            raise ValueError("applicability_domain must be an ApplicabilityDomain")
        object.__setattr__(self, "prediction", _finite(self.prediction, "prediction"))

    def to_dict(self) -> dict[str, object]:
        """JSON-ready dict matching spec §9 keys exactly."""
        return {
            "compound_id": self.compound_id,
            "endpoint": self.endpoint,
            "prediction": self.prediction,
            "uncertainty": {
                "method": self.uncertainty.method,
                "interval": list(self.uncertainty.interval),
                "coverage": self.uncertainty.coverage,
            },
            "abstention": {
                "verdict": self.abstention.verdict,
                "reasons": list(self.abstention.reasons),
            },
            "applicability_domain": {
                "status": self.applicability_domain.status,
                "similarity": self.applicability_domain.similarity,
            },
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
        }
