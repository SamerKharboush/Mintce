"""Dataset and model card JSON schemas + validators (tickets 02, bp §6.4, §14).

A filled example card must round-trip through the validator (ticket 02). Where a licence is
unknown, the schema accepts the literal string ``[NEEDS VERIFICATION]`` as a valid
placeholder — unknown licence blocks redistribution, not internal evaluation, so the schema
must not force a wrong answer (spec §3, ticket 02).
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

#: Licence placeholder accepted anywhere a licence is recorded.
NEEDS_VERIFICATION = "[NEEDS VERIFICATION]"

_HERE = Path(__file__).parent

DATASET_CARD_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "DatasetCard",
    "type": "object",
    "required": [
        "dataset_name",
        "source",
        "release",
        "licence",
        "checksum",
        "version",
        "intended_use",
    ],
    "properties": {
        "dataset_name": {"type": "string", "minLength": 1},
        "source": {"type": "string", "minLength": 1},
        "release": {"type": "string", "minLength": 1},
        "licence": {
            "type": "string",
            "minLength": 1,
            # Any non-empty string is valid, including the [NEEDS VERIFICATION] placeholder.
        },
        "checksum": {"type": "string", "minLength": 1},
        "version": {"type": "string", "minLength": 1},
        "intended_use": {"type": "string", "minLength": 1},
        "curation_version": {"type": "string"},
        "standardisation_version": {"type": "string"},
        "download_timestamp": {"type": "string"},
        "notes": {"type": "string"},
    },
}

MODEL_CARD_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ModelCard",
    "type": "object",
    "required": [
        "model_name",
        "intended_use",
        "endpoint",
        "dataset_version",
        "splits",
        "calibration_report",
        "applicability_domain_limitations",
        "known_failure_modes",
        "versions",
    ],
    "properties": {
        "model_name": {"type": "string", "minLength": 1},
        "intended_use": {"type": "string", "minLength": 1},
        "endpoint": {"type": "string", "minLength": 1},
        "dataset_version": {"type": "string", "minLength": 1},
        "splits": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        },
        "calibration_report": {"type": "string", "minLength": 1},
        "applicability_domain_limitations": {"type": "string", "minLength": 1},
        "known_failure_modes": {"type": "string", "minLength": 1},
        "versions": {
            "type": "object",
            "required": ["model_version", "standardisation_version", "featurisation_version"],
            "properties": {
                "model_version": {"type": "string", "minLength": 1},
                "standardisation_version": {"type": "string", "minLength": 1},
                "featurisation_version": {"type": "string", "minLength": 1},
            },
        },
        "pretrained_weight_provenance": {"type": "string"},
        "licence": {"type": "string"},
    },
}


def _validate(instance: dict, schema: dict) -> list[str]:
    """Return a list of human-readable validation errors (empty list == valid)."""
    validator = Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.path)):
        loc = "/".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{loc}: {err.message}")
    return errors


def validate_dataset_card(card: dict) -> list[str]:
    """Validate a dataset card dict. Returns errors; empty list means valid."""
    return _validate(card, DATASET_CARD_SCHEMA)


def validate_model_card(card: dict) -> list[str]:
    """Validate a model card dict. Returns errors; empty list means valid."""
    return _validate(card, MODEL_CARD_SCHEMA)


def load_and_validate_dataset_card(path: str | Path) -> list[str]:
    """Load a YAML dataset card from disk and validate it."""
    with open(path, encoding="utf-8") as fh:
        card = yaml.safe_load(fh)
    return validate_dataset_card(card)


def load_and_validate_model_card(path: str | Path) -> list[str]:
    """Load a YAML model card from disk and validate it."""
    with open(path, encoding="utf-8") as fh:
        card = yaml.safe_load(fh)
    return validate_model_card(card)