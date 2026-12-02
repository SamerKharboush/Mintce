from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AxisVerdict = Literal["fail", "abstain", "caution", "pass"]
OverallVerdict = Literal["fail", "abstain", "review", "caution", "pass"]

_RANK = {"fail": 0, "abstain": 1, "caution": 2, "pass": 3}


def meet(admet: AxisVerdict, target: AxisVerdict, struct: AxisVerdict) -> OverallVerdict:
    """P1: meet in the safety lattice; P2: abstention never becomes a pass."""
    axes = (admet, target, struct)
    if "fail" in axes:
        return "fail"
    if "abstain" in axes:
        return "abstain"
    minimum = min((_RANK[a] for a in axes), default=3)
    if minimum == 2:
        return "caution"
    return "pass"


@dataclass(frozen=True)
class CompoundEvidence:
    compound_id: str
    target_variant: str | None
    assay_type: str | None
    admet: AxisVerdict
    target: AxisVerdict
    structure: AxisVerdict
    docking_score: float | None = None
    cofolding_score: float | None = None
    experimental_evidence: bool = False
    safe: bool = False
    promising: bool = False

    def __post_init__(self) -> None:
        if not self.compound_id:
            raise ValueError("compound_id is required")


def validate_label_key(compound: CompoundEvidence) -> bool:
    """P3: a prediction or leaderboard label must have a complete label key."""
    return bool(compound.target_variant and compound.assay_type)


def no_safety_claim(compound: CompoundEvidence) -> bool:
    """P5: safe/promising cannot become true from model scores alone."""
    if (compound.safe or compound.promising) and not compound.experimental_evidence:
        raise ValueError("safe/promising requires experimental_evidence=true")
    return True
