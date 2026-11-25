"""Tests for the trivial-lookup contamination probe (ticket 08, spec §5.2, brief §4).

Two fixtures prove both behaviours:
- a trivially-solvable fold (test compounds duplicated from train with the same labels)
  -> near-zero lookup error and the contamination flag RAISED;
- a genuinely hard fold (test compounds unlike anything in train, labels unrelated)
  -> large lookup error and the flag stays DOWN.

The TDC Lipophilicity reference figure (brief §4) is another group's result on a dataset
this run does not have. It is NOT hardcoded here and no fixture pretends to reproduce it;
``TDC_REFERENCE_STATUS`` records that the box is deferred.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmark_engine.contamination import (
    DEFAULT_LOOKUP_MATCH_TOLERANCE,
    TDC_REFERENCE_STATUS,
    LookupMatchRule,
    TrivialLookupProbe,
)
from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest
from chemops.fingerprints import morgan_fingerprint
from rdkit import Chem


def _manifest(strategy: str = "scaffold") -> object:
    return build_manifest(
        dataset_version="ds-v1", source_release="unknown",
        curation_version="unknown", standardisation_version="unknown",
        split_strategy=strategy, split_seed=42, algorithm="test", cutoff=None,
        train_ids=[], validation_ids=[], test_ids=[],
    )


def _fp(smiles: str) -> np.ndarray:
    return morgan_fingerprint(Chem.MolFromSmiles(smiles))


# ---------------------------------------------------------------------------
# Trivially-solvable fold: test duplicated from train -> flag raised
# ---------------------------------------------------------------------------

class TestTriviallySolvableFold:
    def test_lookup_matches_model_and_flag_raised(self) -> None:
        """Test compounds are exact copies of train compounds with the same labels.

        A nearest-neighbour lookup gets near-zero error; a model that also predicts the
        train label (the trivial strategy) matches it -> contamination flag raised.
        """
        # Distinct ids, but test structures duplicate train structures (same SMILES).
        train_ids = ["t1", "t2", "t3", "t4"]
        test_ids = ["v1", "v2"]
        smi = {"t1": "CCO", "t2": "CCN", "t3": "c1ccccc1", "t4": "Cc1ccccc1",
               "v1": "CCO", "v2": "CCN"}
        labels = {"t1": 1.0, "t2": 2.0, "t3": 3.0, "t4": 4.0, "v1": 1.0, "v2": 2.0}
        fp_map = {c: _fp(s) for c, s in smi.items()}
        result = SplitResult(
            train_ids=train_ids, validation_ids=[], test_ids=test_ids, manifest=_manifest()
        )
        # Model = the lookup (copies train label). This is the broken-benchmark case.
        model_pred = {"v1": 1.0, "v2": 2.0}
        probe = TrivialLookupProbe()  # default ratio rule, tol 0.05
        fold = probe.probe_fold(
            endpoint="solubility", result=result, labels=labels,
            model_predictions=model_pred, fp_map=fp_map,
        )
        assert fold.lookup_error < 1e-9, fold.lookup_error
        assert fold.model_error < 1e-9
        assert fold.contamination_flagged is True
        # Report carries the reference-check deferral, not a fabricated number.
        report = probe.run(
            endpoint="solubility", result=result, labels=labels,
            model_predictions=model_pred, fp_map=fp_map,
        )
        assert "deferred" in report["tdc_reference_check"].lower()

    def test_lookup_error_is_zero(self) -> None:
        """The lookup error on an exactly-duplicated fold is genuinely ~0."""
        train_ids = ["t1", "t2"]
        test_ids = ["v1"]
        smi = {"t1": "CCO", "t2": "CCN", "v1": "CCO"}
        labels = {"t1": 1.0, "t2": 2.0, "v1": 1.0}
        fp_map = {c: _fp(s) for c, s in smi.items()}
        result = SplitResult(train_ids=train_ids, validation_ids=[], test_ids=test_ids, manifest=_manifest())
        model_pred = {"v1": 1.0}
        fold = TrivialLookupProbe().probe_fold(
            endpoint="e", result=result, labels=labels,
            model_predictions=model_pred, fp_map=fp_map,
        )
        assert fold.lookup_error == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Genuinely hard fold: large lookup error, flag stays down
# ---------------------------------------------------------------------------

class TestGenuinelyHardFold:
    def test_lookup_error_large_and_flag_down(self) -> None:
        """Test compounds are unlike train; the lookup's transferred label is wrong.

        The lookup error is large and a model that does NOT match it (predicts the true
        labels) keeps the flag down.
        """
        train_ids = ["t1", "t2", "t3"]
        test_ids = ["v1", "v2"]
        smi = {"t1": "CCO", "t2": "CCN", "t3": "c1ccccc1",
               "v1": "CC(=O)Oc1ccccc1C(=O)O",
               "v2": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"}
        # Labels deliberately unrelated to the train labels the lookup would transfer.
        labels = {"t1": 0.0, "t2": 0.0, "t3": 0.0, "v1": 10.0, "v2": 10.0}
        fp_map = {c: _fp(s) for c, s in smi.items()}
        result = SplitResult(
            train_ids=train_ids, validation_ids=[], test_ids=test_ids, manifest=_manifest()
        )
        # Model predicts the true (high) labels; lookup transfers ~0 from train.
        model_pred = {"v1": 10.0, "v2": 10.0}
        fold = TrivialLookupProbe().probe_fold(
            endpoint="e", result=result, labels=labels,
            model_predictions=model_pred, fp_map=fp_map,
        )
        assert fold.lookup_error > 1.0, fold.lookup_error
        assert fold.model_error == pytest.approx(0.0, abs=1e-12)
        assert fold.contamination_flagged is False

    def test_classification_hard_fold(self) -> None:
        """Classification variant: lookup error rate high, flag down."""
        train_ids = ["t1", "t2"]
        test_ids = ["v1"]
        smi = {"t1": "CCO", "t2": "CCN", "v1": "CC(=O)Oc1ccccc1C(=O)O"}
        labels = {"t1": 0.0, "t2": 0.0, "v1": 1.0}
        fp_map = {c: _fp(s) for c, s in smi.items()}
        result = SplitResult(train_ids=train_ids, validation_ids=[], test_ids=test_ids, manifest=_manifest())
        model_pred = {"v1": 1.0}
        fold = TrivialLookupProbe().probe_fold(
            endpoint="herg", result=result, labels=labels,
            model_predictions=model_pred, fp_map=fp_map, classification=True,
        )
        assert fold.metric == "error_rate"
        assert fold.lookup_error == pytest.approx(1.0)  # lookup predicts 0, truth 1
        assert fold.contamination_flagged is False


# ---------------------------------------------------------------------------
# Match rule + tolerance are explicit and configurable
# ---------------------------------------------------------------------------

class TestMatchRule:
    def test_default_tolerance_value(self) -> None:
        assert DEFAULT_LOOKUP_MATCH_TOLERANCE == 0.05

    def test_ratio_rule_flags_when_model_no_better(self) -> None:
        # model == lookup -> flagged (model not better)
        assert TrivialLookupProbe().matches(1.0, 1.0, LookupMatchRule.RATIO, 0.05) is True
        # model slightly worse -> still flagged
        assert TrivialLookupProbe().matches(1.02, 1.0, LookupMatchRule.RATIO, 0.05) is True

    def test_ratio_rule_does_not_flag_when_model_much_better(self) -> None:
        # model 50% better -> not flagged
        assert TrivialLookupProbe().matches(0.5, 1.0, LookupMatchRule.RATIO, 0.05) is False

    def test_absolute_rule(self) -> None:
        # absolute: flag when model >= lookup - tol
        assert TrivialLookupProbe().matches(1.0, 1.0, LookupMatchRule.ABSOLUTE, 0.05) is True
        assert TrivialLookupProbe().matches(0.5, 1.0, LookupMatchRule.ABSOLUTE, 0.05) is False

    def test_tolerance_narrows_ratio(self) -> None:
        # A model 10% worse than lookup: flagged at tol 0.05 (1.10 >= 0.95), and at 0.2
        # (1.10 >= 0.8) -> flagged; a model 10% BETTER (0.90) not flagged at 0.05
        # (0.90 >= 0.95 is False) but flagged at 0.2 (0.90 >= 0.8 True).
        assert TrivialLookupProbe().matches(1.10, 1.0, LookupMatchRule.RATIO, 0.05) is True
        assert TrivialLookupProbe().matches(0.90, 1.0, LookupMatchRule.RATIO, 0.05) is False
        assert TrivialLookupProbe().matches(0.90, 1.0, LookupMatchRule.RATIO, 0.2) is True

    def test_tdc_reference_status_is_deferred(self) -> None:
        assert "deferred" in TDC_REFERENCE_STATUS.lower()
        assert "0.0069" not in TDC_REFERENCE_STATUS