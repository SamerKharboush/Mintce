"""Applicability domain: nearest-training-neighbour Tanimoto plus density check.

Invariant: ``status`` is one of ``in | moderate | out`` and the nearest-training
similarity is always recorded. All cutoffs come from calibration
(:class:`DomainThresholds`), never from a literal in this module. The second check is
the mean Tanimoto similarity to the whole training distribution — a compound can sit
near one training neighbour yet in a sparse corner, which the nearest-neighbour score
alone cannot detect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

DomainStatus = Literal["in", "moderate", "out"]


@dataclass(frozen=True)
class DomainThresholds:
    """Calibration-time cutoffs. Invariant: ``0 <= s_out <= s_in <= 1``.

    ``s_star`` (spec §4.4) is the ``in`` cutoff. ``s_out`` and ``s_distribution`` are
    also emitted by the calibration job, so no status boundary is invented here.
    """

    s_in: float
    s_out: float
    s_distribution: float

    def __post_init__(self) -> None:
        values = (self.s_in, self.s_out, self.s_distribution)
        if any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in values):
            raise ValueError("domain thresholds must lie in [0, 1]")
        if self.s_out > self.s_in:
            raise ValueError("s_out must be <= s_in")

    @property
    def s_star(self) -> float:
        """Spec notation for the ``in`` cutoff."""
        return self.s_in


@dataclass(frozen=True)
class DomainAssessment:
    """One compound's domain result. Invariant: status in {in, moderate, out}."""

    status: DomainStatus
    similarity: float
    mean_similarity: float


def _bits(fingerprints: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(fingerprints)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D fingerprint array")
    if not np.all(np.isin(x, [0, 1])):
        raise ValueError(f"{name} must be binary fingerprints")
    return x.astype(bool)


def tanimoto_similarity(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity; shape ``(len(query), len(reference))``.

    Invariant: values lie in [0, 1]; two all-zero fingerprints have similarity 0
    (undefined identity is treated as outside the domain, never as a perfect match).
    """
    q, r = _bits(query, "query"), _bits(reference, "reference")
    if q.shape[1] != r.shape[1]:
        raise ValueError("fingerprint widths differ")
    intersection = q.astype(np.int32) @ r.astype(np.int32).T
    # Union is per-pair: popcount(query_i) + popcount(reference_j) - intersection.
    # Summing the reference along axis 0 would sum per-column bit counts, not popcounts,
    # and only broadcasts when n_reference == n_query.
    union = q.sum(axis=1)[:, None] + r.sum(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


@dataclass(frozen=True)
class ApplicabilityDomain:
    """Domain check against a fixed training fingerprint set.

    Invariant: reference fingerprints and thresholds are frozen at construction; the
    same compound always receives the same assessment.
    """

    training_fingerprints: np.ndarray
    thresholds: DomainThresholds

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "training_fingerprints", _bits(self.training_fingerprints, "training_fingerprints")
        )

    def assess(self, fingerprints: np.ndarray) -> list[DomainAssessment]:
        """Assess one or more compounds. Invariant: similarity is always recorded."""
        q = _bits(fingerprints, "fingerprints")
        if q.shape[1] != self.training_fingerprints.shape[1]:
            raise ValueError("query fingerprint width differs from training")
        sims = tanimoto_similarity(q, self.training_fingerprints)
        nearest = sims.max(axis=1)
        density = sims.mean(axis=1)
        t = self.thresholds
        results: list[DomainAssessment] = []
        for s_max, s_mean in zip(nearest, density):
            if s_max < t.s_out or s_mean < t.s_distribution:
                status: DomainStatus = "out"
            elif s_max >= t.s_in:
                status = "in"
            else:
                status = "moderate"
            results.append(
                DomainAssessment(
                    status=status,
                    similarity=float(s_max),
                    mean_similarity=float(s_mean),
                )
            )
        return results
