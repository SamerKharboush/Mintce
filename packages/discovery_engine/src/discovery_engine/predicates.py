from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

AxisVerdict = Literal["fail", "abstain", "caution", "pass"]
OverallVerdict = Literal["fail", "abstain", "review", "caution", "pass"]

_RANK = {"fail": 0, "abstain": 1, "caution": 2, "pass": 3}


def meet(admet: AxisVerdict, target: AxisVerdict, struct: AxisVerdict) -> OverallVerdict:
    """P1: meet in the safety lattice; P2: abstention never becomes a pass."""
    axes = (admet, target, struct)
    if any(axis not in _RANK for axis in axes):
        raise ValueError("axis verdicts must be fail, abstain, caution, or pass")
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
        if not self.compound_id.strip():
            raise ValueError("compound_id is required")
        if any(axis not in _RANK for axis in (self.admet, self.target, self.structure)):
            raise ValueError("axis verdicts must be fail, abstain, caution, or pass")
        for field_name in ("target_variant", "assay_type"):
            value = getattr(self, field_name)
            if value is not None and not value.strip():
                raise ValueError(f"{field_name} cannot be blank")
        for field_name in ("docking_score", "cofolding_score"):
            value = getattr(self, field_name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
        if (self.safe or self.promising) and not self.experimental_evidence:
            raise ValueError("safe/promising requires experimental_evidence=true")


def validate_label_key(compound: CompoundEvidence) -> bool:
    """P3: v1 decisions require the canonical EGFR variant/assay label key."""
    return compound.target_variant == "wild-type" and compound.assay_type == "biochemical_ic50"


def no_safety_claim(compound: CompoundEvidence) -> bool:
    """P5: safe/promising cannot become true from model scores alone."""
    if (compound.safe or compound.promising) and not compound.experimental_evidence:
        raise ValueError("safe/promising requires experimental_evidence=true")
    return True


def evaluate_compound_evidence(compound: CompoundEvidence) -> OverallVerdict:
    """Apply label-purity and lattice rules before producing an overall verdict."""
    if not validate_label_key(compound):
        raise ValueError("target_variant and assay_type are required for a decision")
    no_safety_claim(compound)
    return meet(compound.admet, compound.target, compound.structure)
