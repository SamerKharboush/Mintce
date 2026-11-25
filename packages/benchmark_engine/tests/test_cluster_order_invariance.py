"""The cluster split must not depend on the caller's row order.

Regression test for a real bug found during review of run 3.

Butina is a leader algorithm and RDKit runs it with ``reordering=True``, which makes its
output depend on the order the points are presented in. The first implementation clustered
``compound_ids`` in whatever order the caller supplied, with two consequences:

1. **Reproducibility hazard.** The same dataset, read from a file sorted differently, would
   produce different clusters and therefore a different train/test split. That silently
   breaks the project's determinism thesis: a split manifest would not be reconstructible
   from the dataset alone.
2. **A false positive in a release-blocking audit.** The leakage audit recomputed clusters
   from ``train + validation + test`` -- a different order again -- so it derived a
   different clustering from the splitter's and reported a cluster "spanning partitions"
   on a split that was in fact clean. An audit whose verdict depends on partition layout
   rather than on chemistry is worse than no audit, because it blocks valid releases and
   its passing verdict means less than it appears to.

Both now cluster in canonical (lexicographic) id order, so the audit re-derives exactly the
clustering the splitter derived. These tests pin that: the first two assert the invariant,
and the third asserts the audit still catches a genuine leak, so the fix cannot be mistaken
for "make the audit stop complaining".
"""

from __future__ import annotations

import random

import pytest
from rdkit import Chem, RDLogger

from benchmark_engine.splits import cluster_split

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "CCCc1ccccc1",
    "c1ccncc1",
    "Cc1ccncc1",
    "CCc1ccncc1",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "OCC(O)CO",
    "OCC(O)C(O)CO",
    "Nc1ncnc2ccccc12",
    "Nc1ncnc2cc(Cl)ccc12",
    "C1CC2CCC3CCCCC3C2C1",
    "NS(=O)(=O)c1ccccc1",
]


@pytest.fixture(scope="module")
def data():
    ids = [f"cmp_{i:04d}" for i in range(len(SMILES))]
    mol_map = {i: Chem.MolFromSmiles(s) for i, s in zip(ids, SMILES)}
    assert all(m is not None for m in mol_map.values())
    return ids, mol_map


def _partition_signature(result) -> tuple[tuple[str, ...], ...]:
    """Partition membership as sorted id tuples, independent of within-partition order."""
    return (
        tuple(sorted(result.train_ids)),
        tuple(sorted(result.validation_ids)),
        tuple(sorted(result.test_ids)),
    )


def test_cluster_split_is_invariant_to_input_row_order(data):
    """Shuffling the input ids must not change which compounds land in which partition."""
    ids, mol_map = data
    reference = _partition_signature(cluster_split(ids, mol_map, seed=42))

    rng = random.Random(0)
    for trial in range(5):
        shuffled = ids[:]
        rng.shuffle(shuffled)
        got = _partition_signature(cluster_split(shuffled, mol_map, seed=42))
        assert got == reference, (
            f"cluster split changed when the input was shuffled (trial {trial}): "
            "the split depends on the caller's row order, so the same dataset read in a "
            "different order would produce a different benchmark"
        )


def test_cluster_split_is_invariant_to_reversed_input(data):
    """The adversarial ordering: exactly reversed input."""
    ids, mol_map = data
    forward = _partition_signature(cluster_split(ids, mol_map, seed=42))
    reverse = _partition_signature(cluster_split(list(reversed(ids)), mol_map, seed=42))
    assert forward == reverse


def test_audit_agrees_with_the_splitter_on_a_clean_split(data):
    """The audit must not report a leak on a split the splitter produced correctly."""
    from benchmark_engine.leakage import audit_split
    from chemops.fingerprints import morgan_fingerprint

    ids, mol_map = data
    result = cluster_split(ids, mol_map, seed=42, dataset_version="ds-v1")
    fp_map = {i: morgan_fingerprint(mol_map[i]) for i in ids}
    parent_map = {i: Chem.MolToSmiles(mol_map[i]) for i in ids}

    audit = audit_split(
        result, parent_map=parent_map, mol_map=mol_map, fp_map=fp_map
    )
    check = next(c for c in audit.checks if c.name == "cluster_overlap")
    assert check.passed, (
        f"audit reported a leak on a clean cluster split: {check.details}, "
        f"offenders={check.offending_ids}"
    )


def test_audit_still_catches_a_genuinely_leaky_cluster_split(data):
    """The fix must not have turned the check into a rubber stamp.

    Build a split that deliberately places two near-identical compounds (same Butina
    cluster at the default cutoff) on opposite sides of the train/test boundary.
    """
    from benchmark_engine.leakage import audit_split
    from benchmark_engine.splits.base import SplitResult
    from benchmark_engine.splits.manifest import build_manifest
    from chemops.fingerprints import morgan_fingerprint

    # Two essentially identical molecules: they must cluster together at cutoff 0.6.
    ids = ["a_dup_one", "b_dup_two", "c_remote"]
    mol_map = {
        "a_dup_one": Chem.MolFromSmiles("c1ccccc1"),
        "b_dup_two": Chem.MolFromSmiles("c1ccccc1"),
        "c_remote": Chem.MolFromSmiles("OCC(O)C(O)C(O)C(O)CO"),
    }
    fp_map = {i: morgan_fingerprint(m) for i, m in mol_map.items()}
    parent_map = {i: Chem.MolToSmiles(m) for i, m in mol_map.items()}

    manifest = build_manifest(
        dataset_version="ds-v1",
        source_release="unknown",
        curation_version="unknown",
        standardisation_version="unknown",
        split_strategy="cluster",
        split_seed=1,
        algorithm="butina_morgan",
        cutoff=0.6,
        train_ids=["a_dup_one", "c_remote"],
        validation_ids=[],
        test_ids=["b_dup_two"],
    )
    leaky = SplitResult(
        train_ids=["a_dup_one", "c_remote"],
        validation_ids=[],
        test_ids=["b_dup_two"],
        manifest=manifest,
    )
    audit = audit_split(
        leaky, parent_map=parent_map, mol_map=mol_map, fp_map=fp_map, cluster_cutoff=0.6
    )
    check = next(c for c in audit.checks if c.name == "cluster_overlap")
    assert not check.passed, "audit failed to catch a cluster split across partitions"
    assert set(check.offending_ids) >= {"a_dup_one", "b_dup_two"}, (
        f"audit caught the leak but did not name both offenders: {check.offending_ids}"
    )
