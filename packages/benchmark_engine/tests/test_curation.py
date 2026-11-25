"""Tests for censored measurements and the EGFR label rule (ticket 09, spec §3).

Every gate has a passing and a failing fixture: exact rows get a label, censored rows get
a bound and are excluded from primary, and strict loading refuses to coerce a bound.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from trustbioeval.cards import NEEDS_VERIFICATION

from benchmark_engine.datasets.curation import (
    CensoredMeasurementError,
    UnitError,
    label_egfr,
    load_egfr_csv,
    parse_measurement,
)

FIXTURE = Path(__file__).resolve().parents[3] / "datasets" / "fixtures" / "egfr_synthetic.csv"


class TestCensoredMeasurement:
    def test_exact_value_rule(self) -> None:
        m = parse_measurement("10", modifier="=", unit="nM")
        assert m.is_censored is False
        assert m.exact_value() == 10.0
        assert label_egfr(m, activity_id="x").pic50 == 8.0  # 9 - log10(10)

    def test_embedded_modifier_is_preserved(self) -> None:
        m = parse_measurement("<5", unit="nM")
        assert m.modifier == "<"
        assert m.is_censored is True
        with pytest.raises(CensoredMeasurementError, match="exact"):
            m.exact_value()

    @pytest.mark.parametrize(
        ("modifier", "raw", "expected_relation"),
        [("<", 5.0, ">"), (">", 500.0, "<")],
    )
    def test_censor_relation_flips_for_pic50(self, modifier: str, raw: float, expected_relation: str) -> None:
        m = parse_measurement(raw, modifier=modifier, unit="nM")
        label = label_egfr(m, activity_id="x")
        assert label.relation == expected_relation
        assert label.pic50 is None, "censored row must never get an exact pIC50"
        assert label.pic50_bound == pytest.approx(9.0 - math.log10(raw))
        assert label.primary_eligible is False
        assert label.sensitivity_eligible is True
        assert label.original_value == raw
        assert label.original_unit == "nM"

    def test_conflicting_modifier_rejected(self) -> None:
        with pytest.raises(ValueError, match="twice"):
            parse_measurement("<5", modifier=">", unit="nM")

    def test_unknown_modifier_rejected(self) -> None:
        with pytest.raises(ValueError, match="modifier"):
            parse_measurement(5, modifier="<=", unit="nM")


class TestEGFRRule:
    def test_unit_is_not_guessed(self) -> None:
        m = parse_measurement(10, unit="uM")
        with pytest.raises(UnitError, match="nM"):
            label_egfr(m, activity_id="x")

    def test_ambiguous_label_key_blocks_primary(self) -> None:
        m = parse_measurement(10, unit="nM")
        label = label_egfr(m, activity_id="x", target_variant=NEEDS_VERIFICATION, assay_type="B")
        assert label.primary_eligible is False
        assert label.ineligible_reason == "ambiguous_label_key"


class TestFixtureLoader:
    def test_loader_flags_censored_row(self) -> None:
        labels = load_egfr_csv(FIXTURE)
        assert len(labels) == 13
        censored = [label for label in labels if label.original_modifier != "="]
        assert len(censored) == 1
        assert censored[0].pic50 is None
        assert censored[0].primary_eligible is False
        assert censored[0].relation == ">"
        exact = [label for label in labels if label.primary_eligible]
        assert len(exact) == 12
        assert all(label.pic50 is not None for label in exact)
        assert exact[0].pic50 == pytest.approx(8.0)

    def test_strict_loader_refuses_censored_file(self) -> None:
        with pytest.raises(CensoredMeasurementError):
            load_egfr_csv(FIXTURE, strict=True)
