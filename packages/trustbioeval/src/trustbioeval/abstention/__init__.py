"""First-class abstention verdicts (spec §4.4, §9, ADR-0005, AGENTS rule 4)."""

from trustbioeval.abstention.policy import (
    VERDICTS,
    AbstentionDecision,
    classification_decision,
    regression_decision,
)

__all__ = [
    "VERDICTS",
    "AbstentionDecision",
    "classification_decision",
    "regression_decision",
]
