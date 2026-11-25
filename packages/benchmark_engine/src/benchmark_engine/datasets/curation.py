"""Censored measurements and the EGFR label rule (ticket 09, spec §3).

Invariants held:

* ``<`` / ``>`` modifiers are preserved as relations, never imputed as exact values.
  :meth:`Measurement.exact_value` raises for a censored measurement, so no caller can
  silently turn a bound into a point estimate.
* EGFR potency uses ``pIC50 = 9 - log10(IC50_nM)`` only when the supplied unit is nM;
  a different unit is rejected rather than converted with a guessed factor.
* Reversing a censored IC50 into pIC50 reverses the relation (log is decreasing):
  ``IC50 < v`` implies ``pIC50 > 9 - log10(v)``, and vice versa. The exact pIC50 stays
  ``None`` for censored rows; only the bound is recorded.
* Original submitted value and unit are retained alongside the derived label.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trustbioeval.cards import NEEDS_VERIFICATION

EGFR_LABEL_UNIT = "nM"
_MODIFIERS = frozenset({"=", "<", ">"})
_EGFR_REQUIRED_COLUMNS = (
    "activity_id",
    "smiles",
    "standard_relation",
    "standard_value",
    "standard_units",
)


class CensoredMeasurementError(ValueError):
    """Raised when a censored measurement is asked for an exact value."""


class UnitError(ValueError):
    """Raised when a label rule is applied to a unit it does not define."""


@dataclass(frozen=True)
class Measurement:
    """One measured value with its modifier and original unit.

    ``modifier`` is ``"="``, ``"<"`` or ``">"``. ``is_censored`` is True for the latter two.
    """

    modifier: str
    value: float
    unit: str

    def __post_init__(self) -> None:
        if self.modifier not in _MODIFIERS:
            raise ValueError(f"Unknown measurement modifier: {self.modifier!r}")
        if self.value <= 0 or self.value != self.value or self.value == float("inf"):
            raise ValueError(f"Measurement value must be finite and positive: {self.value!r}")

    @property
    def is_censored(self) -> bool:
        return self.modifier != "="

    def exact_value(self) -> float:
        """Return the point value, or refuse: a bound is never an exact value.

        Invariant: raises :class:`CensoredMeasurementError` for ``<`` / ``>`` rows. This is
        the refusal point that stops silent coercion at every call site.
        """
        if self.is_censored:
            raise CensoredMeasurementError(
                f"Cannot treat {self.modifier} {self.value} {self.unit} as an exact value"
            )
        return self.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "modifier": self.modifier,
            "value": self.value,
            "unit": self.unit,
            "is_censored": self.is_censored,
        }


def parse_measurement(
    value: float | str,
    *,
    modifier: str = "=",
    unit: str = NEEDS_VERIFICATION,
) -> Measurement:
    """Parse a value and its modifier into a :class:`Measurement`.

    Accepts a modifier embedded in the value (``"<5"``) or supplied separately; supplying
    it twice with conflicting values is an error. A censored value is always returned as a
    censored :class:`Measurement`, never as a point estimate.
    """
    text = str(value).strip()
    if text[:1] in ("<", ">"):
        if modifier not in ("", "="):
            raise ValueError("Measurement modifier supplied twice and conflicts")
        modifier = text[0]
        text = text[1:].strip()
    normalized = "=" if modifier in ("", "=") else modifier
    if normalized not in _MODIFIERS:
        raise ValueError(f"Unknown measurement modifier: {modifier!r}")
    if not text:
        raise ValueError("Measurement value is empty")
    return Measurement(modifier=normalized, value=float(text), unit=unit)


@dataclass(frozen=True)
class EgfrLabel:
    """Derived EGFR label plus the original measurement.

    Invariant: for censored rows ``pic50`` is ``None`` and ``pic50_bound`` carries the
    one-sided bound with its (reversed) relation. ``primary_eligible`` is False for censored
    rows and for records with an ambiguous target-variant / assay-type label key (spec §7 P3).
    """

    activity_id: str
    original_value: float
    original_unit: str
    original_modifier: str
    relation: str
    pic50: float | None
    pic50_bound: float | None
    rule: str
    primary_eligible: bool
    ineligible_reason: str
    sensitivity_eligible: bool
    target_variant: str
    assay_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_id": self.activity_id,
            "original_value": self.original_value,
            "original_unit": self.original_unit,
            "original_modifier": self.original_modifier,
            "relation": self.relation,
            "pic50": self.pic50,
            "pic50_bound": self.pic50_bound,
            "rule": self.rule,
            "primary_eligible": self.primary_eligible,
            "ineligible_reason": self.ineligible_reason,
            "sensitivity_eligible": self.sensitivity_eligible,
            "target_variant": self.target_variant,
            "assay_type": self.assay_type,
        }


def label_egfr(
    measurement: Measurement,
    *,
    activity_id: str,
    target_variant: str = NEEDS_VERIFICATION,
    assay_type: str = NEEDS_VERIFICATION,
) -> EgfrLabel:
    """Apply ``pIC50 = 9 - log10(IC50_nM)`` without losing censorship or units.

    Invariant: exact rows get a numeric ``pic50``; censored rows get ``pic50=None`` and a
    reversed relation on the bound. Unknown label-key components make the row ineligible
    for a leaderboard row rather than guessing a target variant or assay type.
    """
    if measurement.unit.strip().lower() != EGFR_LABEL_UNIT.lower():
        raise UnitError(
            f"EGFR label rule is defined for {EGFR_LABEL_UNIT}, got {measurement.unit!r}"
        )
    rule = "pIC50 = 9 - log10(IC50_nM)"
    bound = 9.0 - math.log10(measurement.value)
    if measurement.is_censored:
        # log10 is increasing, so 9 - log10 is decreasing: flip the relation.
        relation = ">" if measurement.modifier == "<" else "<"
        pic50: float | None = None
        pic50_bound: float | None = bound
        reason = "censored_measurement"
    else:
        relation = "="
        pic50 = bound
        pic50_bound = None
        reason = ""
    key_ambiguous = any(
        not v or v == NEEDS_VERIFICATION for v in (target_variant, assay_type)
    )
    if key_ambiguous and not reason:
        reason = "ambiguous_label_key"
    return EgfrLabel(
        activity_id=activity_id,
        original_value=measurement.value,
        original_unit=measurement.unit,
        original_modifier=measurement.modifier,
        relation=relation,
        pic50=pic50,
        pic50_bound=pic50_bound,
        rule=rule,
        primary_eligible=not reason,
        ineligible_reason=reason,
        sensitivity_eligible=True,
        target_variant=target_variant,
        assay_type=assay_type,
    )


def load_egfr_csv(path: str | Path, *, strict: bool = False) -> list[EgfrLabel]:
    """Load and label an EGFR activity CSV.

    Invariant: censored rows are never coerced to exact values. Default mode retains them
    with ``primary_eligible=False`` and a sensitivity flag; ``strict=True`` refuses the file
    outright via :class:`CensoredMeasurementError`. Required columns are checked, so a
    malformed file cannot silently drop the relation or units.
    """
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in _EGFR_REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"EGFR CSV missing required columns: {missing}")
        labels: list[EgfrLabel] = []
        for row in reader:
            measurement = parse_measurement(
                row["standard_value"],
                modifier=row.get("standard_relation", "=") or "=",
                unit=row["standard_units"],
            )
            if strict:
                measurement.exact_value()  # raises for any censored row
            labels.append(
                label_egfr(
                    measurement,
                    activity_id=row["activity_id"],
                    target_variant=row.get("target_variant") or NEEDS_VERIFICATION,
                    assay_type=row.get("assay_type") or NEEDS_VERIFICATION,
                )
            )
    return labels
