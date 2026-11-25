"""Tests for the leakage audit (ticket 07, spec §5.2, bp §4.2 / §6.3 / §11.3).

Every check has BOTH a passing and a failing fixture. The headline test constructs a
deliberately leaky split and asserts the audit FAILS and names the offending ids -- an
audit that cannot fail is not an audit.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem

from benchmark_engine.leakage import (
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    REPORT_FIELDS,
    audit_split,
    find_near_duplicates,
)
from benchmark_engine.splits import random_split, scaffold_split
from chemops.fingerprints import morgan_fingerprint
from chemops.standardize import standardise

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",          # aspirin
    "CC(=O)Nc1ccc(O)cc1",             # paracetamol
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",   # caffeine
    "CCO",                             # ethanol
    "CCN",                             # ethylamine
    "c1ccccc1",                        # benzene
    "Cc1ccccc1",                       # toluene
    "Cc1ccc(cc1)C(=O)O",              # p-toluic acid
    "OC(=O)c1ccc(O)cc1",              # 4-hydroxybenzoic acid
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",    # ibuprofen
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",  # salbutamol
    "CN1CCC[C@H]1c1cccnc1",           # nicotine
]
IDS = [f"cmp_{i:04d}" for i in range(len(SMILES))]
MOL_MAP = {c: Chem.MolFromSmiles(s) for c, s in zip(IDS, SMILES)}
FP_MAP = {c: morgan_fingerprint(MOL_MAP[c]) for c in IDS}
PARENT_MAP = {c: standardise(s).canonical_smiles for c, s in zip(IDS, SMILES)}
YEAR_MAP = {c: 2000 + i for i, c in enumerate(IDS)}


def _clean_split():
    return random_split(IDS, PARENT_MAP, seed=42, dataset_version="ds-v1")


# ---------------------------------------------------------------------------
# The audit CAN fail: deliberately leaky split
# ---------------------------------------------------------------------------

class TestAuditCanFail:
    def test_leaky_split_fails_and_names_offending_ids(self) -> None:
        """A split with the same parent in train and test must FAIL and name the ids.

        Construct the leak deliberately: a shared-parent pair (aspirin / its sodium salt)
        placed in different partitions, exactly the leak the audit exists to catch.
        """
        from benchmark_engine.splits.base import SplitResult

        # Two ids sharing one standardised parent: the same structure submitted twice
        # (a duplicate measurement). Standardisation collapses the salt, so we use the
        # identical SMILES under two ids -- exactly the duplicate-parent leak.
        a, b = "dup_a", "dup_b"
        shared_parent = standardise("CC(=O)Oc1ccccc1C(=O)O").canonical_smiles
        parent_map = {a: shared_parent, b: shared_parent}
        mol_map = {a: Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"),
                   b: Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")}
        fp_map = {c: morgan_fingerprint(mol_map[c]) for c in (a, b)}

        base = scaffold_split([a, b], mol_map, seed=1)
        leaky = SplitResult(
            train_ids=[a], validation_ids=[], test_ids=[b], manifest=base.manifest
        )
        audit = audit_split(
            leaky, parent_map=parent_map, mol_map=mol_map, fp_map=fp_map,
            fitted_on_train=True,
        )
        assert audit.status == "fail"
        failed_names = {c.name for c in audit.failed_checks}
        assert "exact_parent_overlap" in failed_names
        parent_check = next(c for c in audit.checks if c.name == "exact_parent_overlap")
        assert parent_check.offending_ids, "audit failed but named no offending ids"
        assert parent_check.offending_ids == sorted({shared_parent}) or shared_parent in parent_check.details.values()
        assert audit.overlap_counts["parent_train_test"] > 0

    def test_clean_split_passes(self) -> None:
        """The same audit on a clean split passes."""
        audit = audit_split(
            _clean_split(),
            parent_map=PARENT_MAP,
            mol_map=MOL_MAP,
            fp_map=FP_MAP,
            year_map=YEAR_MAP,
            fitted_on_train=True,
        )
        assert audit.status == "pass"
        assert audit.overlap_counts["parent_train_test"] == 0


# ---------------------------------------------------------------------------
# Report is generated, not hardcoded
# ---------------------------------------------------------------------------

class TestReportIsMeasured:
    def test_report_reflects_measured_overlap(self) -> None:
        """The report's overlap count comes from the ids, not a literal.

        A leaky split must produce a non-zero parent overlap in the report; a clean split
        zero. If the report were hardcoded, both would read the same.
        """
        clean = audit_split(
            _clean_split(), parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP,
            year_map=YEAR_MAP,
        ).to_dict()
        assert clean["overlap_counts"]["parent_train_test"] == 0

        # Build a leaky split from a duplicated-parent pair (same structure, two ids).
        a, b = "dup_a", "dup_b"
        shared_parent = standardise("CC(=O)Oc1ccccc1C(=O)O").canonical_smiles
        pm = {a: shared_parent, b: shared_parent}
        mm = {a: Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"),
              b: Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")}
        fm = {c: morgan_fingerprint(mm[c]) for c in (a, b)}
        base = scaffold_split([a, b], mm, seed=1)
        from benchmark_engine.splits.base import SplitResult

        leaky = SplitResult(train_ids=[a], validation_ids=[], test_ids=[b], manifest=base.manifest)
        report = audit_split(
            leaky, parent_map=pm, mol_map=mm, fp_map=fm
        ).to_dict()
        assert report["overlap_counts"]["parent_train_test"] > 0
        assert report["audit_status"] == "fail"

    def test_report_has_required_fields(self) -> None:
        report = audit_split(
            _clean_split(), parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP
        ).to_dict()
        for f in REPORT_FIELDS:
            assert f in report, f"missing report field {f}"
        json.dumps(report)  # serialisable

    def test_status_is_derived_not_stored(self) -> None:
        """status is a property over checks; mutating a check flips it."""
        audit = audit_split(
            _clean_split(), parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP
        )
        assert audit.status == "pass"
        audit.checks[0].passed = False
        assert audit.status == "fail"


# ---------------------------------------------------------------------------
# Scaffold / cluster overlap: pass and fail
# ---------------------------------------------------------------------------

class TestScaffoldOverlap:
    def test_clean_scaffold_split_passes(self) -> None:
        result = scaffold_split(IDS, MOL_MAP, seed=42, dataset_version="ds-v1")
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP
        )
        check = next(c for c in audit.checks if c.name == "scaffold_overlap")
        assert check.passed
        assert check.details["n_shared_scaffolds"] == 0

    def test_leaky_scaffold_split_fails(self) -> None:
        """Two different compounds sharing a scaffold, split across partitions, fails."""
        # benzene and toluene share the benzene scaffold.
        ids = ["a", "b"]
        mols = {"a": Chem.MolFromSmiles("c1ccccc1"), "b": Chem.MolFromSmiles("Cc1ccccc1")}
        fps = {c: morgan_fingerprint(mols[c]) for c in ids}
        parents = {"a": "c1ccccc1", "b": "Cc1ccccc1"}
        # Hand-built leaky split: same scaffold in train and test.
        from benchmark_engine.splits.base import SplitResult

        result = SplitResult(
            train_ids=["a"], validation_ids=[], test_ids=["b"],
            manifest=scaffold_split(ids, mols, seed=1).manifest,
        )
        audit = audit_split(result, parent_map=parents, mol_map=mols, fp_map=fps)
        check = next(c for c in audit.checks if c.name == "scaffold_overlap")
        assert not check.passed
        assert check.details["n_shared_scaffolds"] >= 1
        assert audit.status == "fail"


class TestClusterOverlap:
    def test_clean_cluster_split_passes(self) -> None:
        from benchmark_engine.splits import cluster_split

        result = cluster_split(IDS, MOL_MAP, seed=42, dataset_version="ds-v1")
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP
        )
        check = next(c for c in audit.checks if c.name == "cluster_overlap")
        assert check.passed, check.details
        assert check.details["n_clusters_spanning_partitions"] == 0

    def test_leaky_cluster_split_fails(self) -> None:
        """Identical fingerprints in train and test form one cluster spanning partitions."""
        from benchmark_engine.splits.base import SplitResult

        ids = ["x", "y"]
        mols = {"x": Chem.MolFromSmiles("CCO"), "y": Chem.MolFromSmiles("CCO")}
        fps = {c: morgan_fingerprint(mols[c]) for c in ids}
        parents = {"x": "CCO", "y": "CCO"}
        # Force the manifest to look like a cluster split so the cluster check runs.
        from benchmark_engine.splits.manifest import build_manifest

        # Use a cutoff under which x and y cluster together (identical CCO, sim 1.0).
        manifest = build_manifest(
            dataset_version="ds-v1", source_release="unknown",
            curation_version="unknown", standardisation_version="unknown",
            split_strategy="cluster", split_seed=1, algorithm="butina_morgan",
            cutoff=0.6, train_ids=["x"], validation_ids=[], test_ids=["y"],
        )
        result = SplitResult(train_ids=["x"], validation_ids=[], test_ids=["y"], manifest=manifest)
        audit = audit_split(
            result, parent_map=parents, mol_map=mols, fp_map=fps, cluster_cutoff=0.6
        )
        check = next(c for c in audit.checks if c.name == "cluster_overlap")
        assert not check.passed
        assert audit.status == "fail"


# ---------------------------------------------------------------------------
# Temporal
# ---------------------------------------------------------------------------

class TestTemporal:
    def test_no_future_in_train_passes(self) -> None:
        from benchmark_engine.splits import temporal_split

        result = temporal_split(IDS, YEAR_MAP, seed=42, dataset_version="ds-v1")
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP, year_map=YEAR_MAP
        )
        check = next(c for c in audit.checks if c.name == "temporal_order")
        assert check.passed
        assert audit.temporal_validation["applicable"] is True

    def test_future_in_train_fails(self) -> None:
        from benchmark_engine.splits.base import SplitResult

        # Train holds a late compound, test an early one -> future in train.
        from benchmark_engine.splits.manifest import build_manifest
        from benchmark_engine.splits import temporal_split

        base = temporal_split(IDS, YEAR_MAP, seed=42)
        # Force a leaky temporal split: latest compound in train, earliest in test.
        manifest = build_manifest(
            dataset_version="ds-v1", source_release="unknown",
            curation_version="unknown", standardisation_version="unknown",
            split_strategy="temporal", split_seed=42,
            algorithm="publication_year_retrospective", cutoff=None,
            train_ids=["cmp_0011"], validation_ids=[], test_ids=["cmp_0000"],
        )
        result = SplitResult(
            train_ids=["cmp_0011"], validation_ids=[], test_ids=["cmp_0000"],
            manifest=manifest,
        )
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP, year_map=YEAR_MAP
        )
        check = next(c for c in audit.checks if c.name == "temporal_order")
        assert not check.passed
        assert check.details["max_train_year"] > check.details["min_test_year"]
        assert audit.status == "fail"

    def test_no_year_map_not_applicable(self) -> None:
        result = _clean_split()
        audit = audit_split(result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP)
        check = next(c for c in audit.checks if c.name == "temporal_order")
        assert check.passed
        assert check.details["applicable"] is False


# ---------------------------------------------------------------------------
# Selection/calibration + preprocessing
# ---------------------------------------------------------------------------

class TestSelectionAndPreprocessing:
    def test_test_labels_in_selection_fails(self) -> None:
        result = _clean_split()
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP,
            selection_ids=[result.test_ids[0]],
        )
        check = next(c for c in audit.checks if c.name == "no_test_labels_in_selection")
        assert not check.passed
        assert result.test_ids[0] in check.offending_ids

    def test_no_test_labels_in_selection_passes(self) -> None:
        result = _clean_split()
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP,
            selection_ids=result.validation_ids,
        )
        check = next(c for c in audit.checks if c.name == "no_test_labels_in_selection")
        assert check.passed

    def test_preprocessing_not_train_fitted_fails(self) -> None:
        result = _clean_split()
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP,
            fitted_on_train=False,
        )
        check = next(c for c in audit.checks if c.name == "preprocessing_train_fitted")
        assert not check.passed
        assert audit.status == "fail"

    def test_preprocessing_train_fitted_passes(self) -> None:
        result = _clean_split()
        audit = audit_split(
            result, parent_map=PARENT_MAP, mol_map=MOL_MAP, fp_map=FP_MAP,
            fitted_on_train=True,
        )
        check = next(c for c in audit.checks if c.name == "preprocessing_train_fitted")
        assert check.passed


# ---------------------------------------------------------------------------
# Near-duplicates: reported, not deleted, not blocking
# ---------------------------------------------------------------------------

class TestNearDuplicates:
    def test_identical_fingerprints_reported_with_both_ids(self) -> None:
        fp = morgan_fingerprint(Chem.MolFromSmiles("CCO"))
        warnings = find_near_duplicates({"a": fp, "b": fp.copy()}, ["a", "b"])
        assert len(warnings) == 1
        w = warnings[0]
        assert {w.id_a, w.id_b} == {"a", "b"}
        assert w.threshold == DEFAULT_NEAR_DUPLICATE_THRESHOLD
        assert w.similarity >= w.threshold

    def test_dissimilar_pair_not_reported(self) -> None:
        a = morgan_fingerprint(Chem.MolFromSmiles("CCO"))
        b = morgan_fingerprint(Chem.MolFromSmiles("c1ccccc1"))
        assert find_near_duplicates({"a": a, "b": b}, ["a", "b"]) == []

    def test_near_duplicate_does_not_fail_audit(self) -> None:
        """Reporting a near-duplicate is not failing the audit (kept separate)."""
        # Two identical structures -> near-duplicate warning, but a clean split still passes.
        ids = ["d1", "d2"]
        mols = {c: Chem.MolFromSmiles("CCO") for c in ids}
        fps = {c: morgan_fingerprint(mols[c]) for c in ids}
        parents = {c: "CCO" for c in ids}
        from benchmark_engine.splits.base import SplitResult

        base = scaffold_split(ids, mols, seed=1)
        # Same parent grouped -> both in one partition, no cross-partition overlap.
        result = SplitResult(
            train_ids=["d1", "d2"], validation_ids=[], test_ids=[], manifest=base.manifest
        )
        audit = audit_split(result, parent_map=parents, mol_map=mols, fp_map=fps)
        assert audit.status == "pass"
        assert len(audit.near_duplicate_warnings) == 1
        # And the near-duplicate set is not part of the blocking checks.
        assert all("near_duplicate" not in c.name for c in audit.checks)