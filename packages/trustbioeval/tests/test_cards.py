"""Tests for dataset/model card validation (ticket 02).

A filled example card must round-trip through the validator. The [NEEDS VERIFICATION]
licence placeholder must be accepted.
"""

from pathlib import Path

from trustbioeval.cards import (
    NEEDS_VERIFICATION,
    load_and_validate_dataset_card,
    load_and_validate_model_card,
    validate_dataset_card,
    validate_model_card,
)

TEMPLATES = Path(__file__).resolve().parents[3] / "templates"


def test_dataset_example_round_trips():
    errors = load_and_validate_dataset_card(TEMPLATES / "dataset_card.example.yaml")
    assert errors == []


def test_model_example_round_trips():
    errors = load_and_validate_model_card(TEMPLATES / "model_card.example.yaml")
    assert errors == []


def test_needs_verification_licence_accepted():
    card = {
        "dataset_name": "x",
        "source": "x",
        "release": "x",
        "licence": NEEDS_VERIFICATION,
        "checksum": "x",
        "version": "1.0.0",
        "intended_use": "x",
    }
    assert validate_dataset_card(card) == []


def test_missing_required_field_fails():
    card = {"dataset_name": "x"}  # missing most required fields
    errors = validate_dataset_card(card)
    assert errors  # non-empty
    assert any("licence" in e for e in errors)


def test_model_missing_versions_fails():
    card = {
        "model_name": "x",
        "intended_use": "x",
        "endpoint": "x",
        "dataset_version": "x",
        "splits": ["random"],
        "calibration_report": "x",
        "applicability_domain_limitations": "x",
        "known_failure_modes": "x",
        # versions missing
    }
    errors = validate_model_card(card)
    assert any("versions" in e for e in errors)