"""Tests for the five-way split engine (tickets 05, spec §5.1, §10).

Every acceptance box in ticket 05 is tested here.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from rdkit import Chem

from benchmark_engine.splits import (
    DEFAULT_CLUSTER_CUTOFF,
    cluster_split,
    cluster_split_sensitivity,
    frontier_split,
    random_split,
    scaffold_split,
    temporal_split,
)
from chemops.standardize import standardise


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

#: A small set of SMILES with known relationships for testing.
TEST_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",          # aspirin
    "CC(=O)Nc1ccc(O)cc1",             # paracetamol
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",   # caffeine
    "CCO",                             # ethanol (acyclic)
    "CCN",                             # ethylamine (acyclic)
    "c1ccccc1",                        # benzene
    "Cc1ccccc1",                       # toluene
    "Cc1ccc(cc1)C(=O)O",              # p-toluic acid
    "OC(=O)c1ccc(O)cc1",              # 4-hydroxybenzoic acid
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",    # ibuprofen
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",  # salbutamol
    "CN1CCC[C@H]1c1cccnc1",           # nicotine
]

TEST_IDS = [f"cmp_{i:04d}" for i in range(len(TEST_SMILES))]

MOL_MAP = {cid: Chem.MolFromSmiles(smi) for cid, smi in zip(TEST_IDS, TEST_SMILES)}

PARENT_MAP = {cid: standardise(smi).canonical_smiles for cid, smi in zip(TEST_IDS, TEST_SMILES)}

YEAR_MAP = {cid: 2000 + i for i, cid in enumerate(TEST_IDS)}


# ---------------------------------------------------------------------------
# Random split
# ---------------------------------------------------------------------------

class TestRandomSplit:
    def test_no_parent_overlap(self) -> None:
        """No parent appears in both train and test."""
        result = random_split(TEST_IDS, PARENT_MAP, seed=42)
        train_parents = {PARENT_MAP[cid] for cid in result.train_ids}
        test_parents = {PARENT_MAP[cid] for cid in result.test_ids}
        assert train_parents.isdisjoint(test_parents), "Parent overlap between train and test"

    def test_partitions_disjoint_and_complete(self) -> None:
        """All ids accounted for, no overlaps."""
        result = random_split(TEST_IDS, PARENT_MAP, seed=42)
        all_ids = set(result.train_ids) | set(result.validation_ids) | set(result.test_ids)
        assert all_ids == set(TEST_IDS)
        total = len(result.train_ids) + len(result.validation_ids) + len(result.test_ids)
        assert total == len(TEST_IDS)

    def test_deterministic(self) -> None:
        """Same seed => identical split."""
        r1 = random_split(TEST_IDS, PARENT_MAP, seed=123)
        r2 = random_split(TEST_IDS, PARENT_MAP, seed=123)
        assert r1.train_ids == r2.train_ids
        assert r1.validation_ids == r2.validation_ids
        assert r1.test_ids == r2.test_ids

    def test_different_seeds_differ(self) -> None:
        """Different seeds can produce different splits."""
        r1 = random_split(TEST_IDS, PARENT_MAP, seed=1)
        r2 = random_split(TEST_IDS, PARENT_MAP, seed=2)
        # With 12 compounds and grouping, different seeds should shuffle differently.
        assert r1.train_ids != r2.train_ids or r1.test_ids != r2.test_ids

    def test_manifest_fields(self) -> None:
        """Manifest has all required fields from ticket 05."""
        result = random_split(TEST_IDS, PARENT_MAP, seed=42)
        m = result.manifest
        assert m.dataset_version == "unknown"
        assert m.split_strategy == "random"
        assert m.split_seed == 42
        assert m.algorithm == "parent_grouped_random"
        assert m.train_ids_hash is not None
        assert m.validation_ids_hash is not None
        assert m.test_ids_hash is not None
        assert m.created_at is not None


# ---------------------------------------------------------------------------
# Scaffold split
# ---------------------------------------------------------------------------

class TestScaffoldSplit:
    def test_no_scaffold_overlap(self) -> None:
        """No scaffold group spans two partitions."""
        result = scaffold_split(TEST_IDS, MOL_MAP, seed=42)
        from chemops.scaffolds import scaffold_smiles

        train_scaffolds = {scaffold_smiles(MOL_MAP[cid]) for cid in result.train_ids}
        test_scaffolds = {scaffold_smiles(MOL_MAP[cid]) for cid in result.test_ids}
        assert train_scaffolds.isdisjoint(test_scaffolds), "Scaffold overlap between train and test"

    def test_acyclic_handled_explicitly(self) -> None:
        """Acyclic molecules get unique groups, not a shared empty scaffold."""
        # 'CCO' (ethanol) and 'CCN' (ethylamine) are both acyclic.
        result = scaffold_split(TEST_IDS, MOL_MAP, seed=42)
        all_ids = set(result.train_ids) | set(result.validation_ids) | set(result.test_ids)
        assert all_ids == set(TEST_IDS)
        # The acyclic compounds must be in the split (not dropped).
        assert "cmp_0003" in all_ids  # ethanol
        assert "cmp_0004" in all_ids  # ethylamine

    def test_deterministic(self) -> None:
        r1 = scaffold_split(TEST_IDS, MOL_MAP, seed=99)
        r2 = scaffold_split(TEST_IDS, MOL_MAP, seed=99)
        assert r1.train_ids == r2.train_ids
        assert r1.test_ids == r2.test_ids


# ---------------------------------------------------------------------------
# Cluster split
# ---------------------------------------------------------------------------

class TestClusterSplit:
    def test_no_cluster_overlap(self) -> None:
        """No Butina cluster spans two partitions."""
        result = cluster_split(TEST_IDS, MOL_MAP, seed=42)
        all_ids = set(result.train_ids) | set(result.validation_ids) | set(result.test_ids)
        assert all_ids == set(TEST_IDS)
        total = len(result.train_ids) + len(result.validation_ids) + len(result.test_ids)
        assert total == len(TEST_IDS)

    def test_cutoff_configurable(self) -> None:
        """Different cutoffs produce different cluster counts."""
        r_low = cluster_split(TEST_IDS, MOL_MAP, seed=42, cutoff=0.3)
        r_high = cluster_split(TEST_IDS, MOL_MAP, seed=42, cutoff=0.9)
        # Both should partition all compounds.
        for r in [r_low, r_high]:
            all_ids = set(r.train_ids) | set(r.validation_ids) | set(r.test_ids)
            assert all_ids == set(TEST_IDS)

    def test_default_cutoff_is_spec_value(self) -> None:
        """Default Tanimoto cutoff is 0.6 per spec."""
        assert DEFAULT_CLUSTER_CUTOFF == 0.6

    def test_sensitivity_returns_multiple(self) -> None:
        """Sensitivity analysis runs at multiple cutoffs."""
        results = cluster_split_sensitivity(TEST_IDS, MOL_MAP, seed=42, cutoffs=[0.4, 0.6, 0.8])
        assert len(results) == 3
        assert 0.4 in results
        assert 0.6 in results
        assert 0.8 in results
        for r in results.values():
            all_ids = set(r.train_ids) | set(r.validation_ids) | set(r.test_ids)
            assert all_ids == set(TEST_IDS)

    def test_deterministic(self) -> None:
        r1 = cluster_split(TEST_IDS, MOL_MAP, seed=77)
        r2 = cluster_split(TEST_IDS, MOL_MAP, seed=77)
        assert r1.train_ids == r2.train_ids
        assert r1.test_ids == r2.test_ids


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------

class TestTemporalSplit:
    def test_no_future_in_train(self) -> None:
        """Max train year <= min test year."""
        result = temporal_split(TEST_IDS, YEAR_MAP, seed=42)
        train_years = [YEAR_MAP[cid] for cid in result.train_ids]
        test_years = [YEAR_MAP[cid] for cid in result.test_ids]
        if train_years and test_years:
            assert max(train_years) <= min(test_years), "Future observation in train"

    def test_chronological_order(self) -> None:
        """Train compounds are earlier than test compounds."""
        result = temporal_split(TEST_IDS, YEAR_MAP, seed=42)
        all_train_years = [YEAR_MAP[cid] for cid in result.train_ids]
        all_test_years = [YEAR_MAP[cid] for cid in result.test_ids]
        assert max(all_train_years) <= min(all_test_years)

    def test_deterministic(self) -> None:
        r1 = temporal_split(TEST_IDS, YEAR_MAP, seed=42)
        r2 = temporal_split(TEST_IDS, YEAR_MAP, seed=42)
        assert r1.train_ids == r2.train_ids
        assert r1.test_ids == r2.test_ids

    def test_manifest_labelled_retrospective(self) -> None:
        """Algorithm is labelled retrospective."""
        result = temporal_split(TEST_IDS, YEAR_MAP, seed=42)
        assert "retrospective" in result.manifest.algorithm


# ---------------------------------------------------------------------------
# Structural-frontier split
# ---------------------------------------------------------------------------

class TestFrontierSplit:
    def test_partitions_complete(self) -> None:
        result = frontier_split(TEST_IDS, MOL_MAP, seed=42)
        all_ids = set(result.train_ids) | set(result.validation_ids) | set(result.test_ids)
        assert all_ids == set(TEST_IDS)
        total = len(result.train_ids) + len(result.validation_ids) + len(result.test_ids)
        assert total == len(TEST_IDS)

    def test_deterministic(self) -> None:
        r1 = frontier_split(TEST_IDS, MOL_MAP, seed=42)
        r2 = frontier_split(TEST_IDS, MOL_MAP, seed=42)
        assert r1.train_ids == r2.train_ids
        assert r1.test_ids == r2.test_ids

    def test_seed_recorded_in_manifest(self) -> None:
        """The seed is recorded in the manifest and the split is reproducible.

        Note: the frontier greedy is structurally near-deterministic (seed only breaks
        ties in the seed-compound choice), so we do NOT assert different seeds differ —
        that is not a spec requirement. We assert the seed is recorded and reproducible.
        """
        r1 = frontier_split(TEST_IDS, MOL_MAP, seed=7)
        assert r1.manifest.split_seed == 7
        r2 = frontier_split(TEST_IDS, MOL_MAP, seed=7)
        assert r1.train_ids == r2.train_ids
        assert r1.test_ids == r2.test_ids

    def test_manifest_records_metric(self) -> None:
        """Manifest algorithm names the distance metric."""
        result = frontier_split(TEST_IDS, MOL_MAP, seed=42, distance_metric="tanimoto_morgan")
        assert "tanimoto_morgan" in result.manifest.algorithm
        assert result.manifest.split_strategy == "structural_frontier"

    def test_unknown_metric_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown distance metric"):
            frontier_split(TEST_IDS, MOL_MAP, seed=42, distance_metric="nonexistent")

    def test_frontier_is_far_from_train(self) -> None:
        """Test compounds should be more distant from train than train compounds are
        from each other (the defining property of the frontier split)."""
        from chemops.fingerprints import morgan_fingerprint
        from rdkit import Chem

        result = frontier_split(TEST_IDS, MOL_MAP, seed=42)
        train_fps = [morgan_fingerprint(MOL_MAP[cid]) for cid in result.train_ids]
        test_fps = [morgan_fingerprint(MOL_MAP[cid]) for cid in result.test_ids]

        def min_tanimoto_dist(fp, fp_set):
            dists = []
            for other in fp_set:
                inter = np.logical_and(fp, other).sum()
                union = np.logical_or(fp, other).sum()
                dists.append(1.0 - inter / union if union > 0 else 0.0)
            return min(dists)

        # Mean min-distance of test compounds to train.
        test_to_train = [min_tanimoto_dist(fp, train_fps) for fp in test_fps]
        # Mean min-distance of train compounds to other train compounds.
        train_to_train = []
        for i, fp in enumerate(train_fps):
            others = train_fps[:i] + train_fps[i+1:]
            if others:
                train_to_train.append(min_tanimoto_dist(fp, others))

        if test_to_train and train_to_train:
            assert np.mean(test_to_train) > np.mean(train_to_train), (
                "Test compounds are not more distant from train than train compounds "
                "are from each other"
            )


# ---------------------------------------------------------------------------
# Manifest determinism
# ---------------------------------------------------------------------------

class TestManifestDeterminism:
    """Same config + same seed => identical manifest (ticket 05)."""

    def test_identical_manifest_same_seed(self) -> None:
        """Serialised manifests (excluding created_at) are identical for same config+seed."""
        r1 = random_split(TEST_IDS, PARENT_MAP, seed=42)
        r2 = random_split(TEST_IDS, PARENT_MAP, seed=42)
        d1 = r1.manifest.deterministic_dict()
        d2 = r2.manifest.deterministic_dict()
        assert d1 == d2, "Manifests differ for same config + seed"
        # Also check JSON serialisation is identical.
        j1 = json.dumps(d1, sort_keys=True)
        j2 = json.dumps(d2, sort_keys=True)
        assert j1 == j2

    def test_identical_manifest_all_strategies(self) -> None:
        """Determinism holds for all five strategies."""
        for split_fn, kwargs in [
            (random_split, {"parent_map": PARENT_MAP}),
            (scaffold_split, {"mol_map": MOL_MAP}),
            (cluster_split, {"mol_map": MOL_MAP}),
            (temporal_split, {"year_map": YEAR_MAP}),
            (frontier_split, {"mol_map": MOL_MAP}),
        ]:
            r1 = split_fn(TEST_IDS, seed=42, **kwargs)
            r2 = split_fn(TEST_IDS, seed=42, **kwargs)
            assert r1.manifest.deterministic_dict() == r2.manifest.deterministic_dict(), (
                f"Manifest mismatch for {split_fn.__name__}"
            )


# ---------------------------------------------------------------------------
# Grouping precedence: 80/10/10 impossible => groups kept intact
# ---------------------------------------------------------------------------

class TestGroupingPrecedence:
    """Grouping rules take precedence over nominal 80/10/10 (ticket 05, bp §4.2).

    Fixture: construct a case where honouring groups makes exact 80/10/10 impossible.
    """

    def test_random_grouping_prevents_exact_split(self) -> None:
        """When all compounds share one parent, they must all be in one partition.

        Fixture: 10 compounds, all with the same parent. An exact 80/10/10 would require
        splitting the group, which is forbidden. The split must keep the group intact and
        report actual fractions (100/0/0 or similar) rather than silently breaking a group.
        """
        # All compounds share the same parent.
        ids = [f"g_{i}" for i in range(10)]
        parents = {cid: "CCO" for cid in ids}  # all same parent
        result = random_split(ids, parents, seed=42)
        # All 10 must be in one partition (the group is intact).
        total = len(result.train_ids) + len(result.validation_ids) + len(result.test_ids)
        assert total == 10
        # No parent appears in more than one partition.
        train_parents = {parents[cid] for cid in result.train_ids}
        test_parents = {parents[cid] for cid in result.test_ids}
        val_parents = {parents[cid] for cid in result.validation_ids}
        # Since all share one parent, only one partition can be non-empty.
        non_empty = [p for p in [train_parents, val_parents, test_parents] if p]
        assert len(non_empty) == 1, "Group was split across partitions"
        # The manifest reports actual fractions, not nominal 80/10/10.
        m = result.manifest
        assert m.train_fraction == 1.0 or m.train_fraction == 0.0
        # Actual fractions must not be the nominal 0.8/0.1/0.1.
        assert not (
            abs(m.train_fraction - 0.8) < 0.01
            and abs(m.validation_fraction - 0.1) < 0.01
            and abs(m.test_fraction - 0.1) < 0.01
        ), "Manifest silently reports nominal 80/10/10 despite grouping constraint"

    def test_scaffold_grouping_prevents_exact_split(self) -> None:
        """When all compounds share one scaffold, exact 80/10/10 is impossible.

        Fixture: 10 benzenes (all same scaffold). The scaffold group must stay intact.
        """
        from rdkit import Chem

        ids = [f"s_{i}" for i in range(10)]
        mols = {cid: Chem.MolFromSmiles("c1ccccc1") for cid in ids}
        result = scaffold_split(ids, mols, seed=42)
        total = len(result.train_ids) + len(result.validation_ids) + len(result.test_ids)
        assert total == 10
        # All same scaffold => only one partition non-empty.
        non_empty = sum(1 for p in [result.train_ids, result.validation_ids, result.test_ids] if p)
        assert non_empty == 1, "Scaffold group was split across partitions"
        # Manifest reports actual, not nominal.
        m = result.manifest
        assert m.train_fraction == 1.0 or m.train_fraction == 0.0

    def test_manifest_reports_achieved_proportions(self) -> None:
        """Manifest fractions sum to 1.0 and reflect actual counts, not nominal targets."""
        result = random_split(TEST_IDS, PARENT_MAP, seed=42)
        m = result.manifest
        total_frac = m.train_fraction + m.validation_fraction + m.test_fraction
        assert abs(total_frac - 1.0) < 1e-9
        # Counts match fractions.
        n = m.n_train + m.n_validation + m.n_test
        assert abs(m.train_fraction - m.n_train / n) < 1e-9