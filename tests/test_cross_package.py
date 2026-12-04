"""Cross-package integration test: chemops output feeds a valid model card.

Proves the three packages install and work together (ticket 01: a new package can be
generated, installed and tested automatically).
"""

from chemops.standardize import standardise
from trustbioeval.cards import validate_model_card


def test_standardised_record_fits_model_card():
    rec = standardise("CC(=O)Oc1ccccc1C(=O)O")
    card = {
        "model_name": "aspirin-baseline",
        "intended_use": "integration test only",
        "endpoint": "solubility",
        "dataset_version": "aqsoldb-v1",
        "splits": ["random", "scaffold"],
        "calibration_report": "none",
        "applicability_domain_limitations": "n/a",
        "known_failure_modes": "n/a",
        "versions": {
            "model_version": "1.0.0",
            "standardisation_version": rec.policy_version,
            "featurisation_version": "1.0.0",
        },
    }
    assert validate_model_card(card) == []


def test_compound_id_is_stable_and_versioned():
    a = standardise("CCO")
    b = standardise("CCO")
    assert a.compound_id == b.compound_id
    assert a.compound_id.startswith("cmp_")


def test_preprocessing_helpers_are_public_and_backwards_compatible():
    from benchmark_engine.models import fit_preprocessing, select_columns
    from benchmark_engine.models.runner import _fit_preprocessing, _select_columns

    assert fit_preprocessing is _fit_preprocessing
    assert select_columns is _select_columns
