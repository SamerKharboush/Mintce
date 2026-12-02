"""Abstention decision rule, implemented exactly as spec §4.4 (ADR-0005, AGENTS rule 4).

Invariant: a verdict is always returned, never raised and never hidden as an error.
Reasons are machine-readable strings so callers can audit *why* a compound was routed
away from a confident recommendation. ``caution`` is the moderate-applicability state;
``invalid`` is reserved for non-finite inputs or malformed domain status, which must
never masquerade as a prediction or an HTTP error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Verdict = Literal["predict", "caution", "abstain", "invalid"]
VERDICTS: tuple[Verdict, ...] = ("predict", "caution", "abstain", "invalid")

_DOMAIN_STATUSES = {"in", "moderate", "out"}


@dataclass(frozen=True)
class AbstentionDecision:
    """First-class verdict plus reasons. Invariant: verdict is in ``VERDICTS``."""

    verdict: Verdict
    reasons: tuple[str, ...]


def _finite(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _decide(
    *,
    out_reasons: list[str],
    moderate: bool,
    invalid_input: bool,
) -> AbstentionDecision:
    if invalid_input:
        return AbstentionDecision("invalid", ("invalid_input",))
    if out_reasons:
        return AbstentionDecision("abstain", tuple(out_reasons))
    if moderate:
        return AbstentionDecision("caution", ("applicability_domain_moderate",))
    return AbstentionDecision("predict", ())


def classification_decision(
    *,
    score: float,
    quantile: float,
    domain_status: str,
    disagreement: float,
    d_star: float,
) -> AbstentionDecision:
    """Classification gate: abstain iff ``s(c) > q_hat``, AD out, or ``disagreement > d*``.

    Invariant: implements spec §4.4 verbatim; no model score alone can produce a
    positive recommendation when any gate condition fires.
    """
    invalid = not all(_finite(v) for v in (score, quantile, disagreement, d_star))
    invalid = invalid or domain_status not in _DOMAIN_STATUSES
    if invalid:
        return _decide(out_reasons=[], moderate=False, invalid_input=True)
    reasons: list[str] = []
    if float(score) > float(quantile):
        reasons.append("nonconformity_above_quantile")
    if domain_status == "out":
        reasons.append("applicability_domain_out")
    if float(disagreement) > float(d_star):
        reasons.append("disagreement_above_d")
    return _decide(out_reasons=reasons, moderate=domain_status == "moderate", invalid_input=False)


def regression_decision(
    *,
    half_width: float,
    w_star: float,
    domain_status: str,
    disagreement: float,
    d_star: float,
) -> AbstentionDecision:
    """Regression gate: abstain iff ``(u-l)/2 > w*``, AD out, or ``disagreement > d*``."""
    invalid = not all(_finite(v) for v in (half_width, w_star, disagreement, d_star))
    invalid = invalid or domain_status not in _DOMAIN_STATUSES
    if invalid:
        return _decide(out_reasons=[], moderate=False, invalid_input=True)
    reasons: list[str] = []
    if float(half_width) > float(w_star):
        reasons.append("half_width_above_w")
    if domain_status == "out":
        reasons.append("applicability_domain_out")
    if float(disagreement) > float(d_star):
        reasons.append("disagreement_above_d")
    return _decide(out_reasons=reasons, moderate=domain_status == "moderate", invalid_input=False)
