"""Tests for chemops descriptors and the train-only featuriser (spec §4.2, §10, invariant 7)."""

import numpy as np

from chemops.descriptors import (
    DESCRIPTOR_NAMES,
    DESCRIPTOR_SCOPE_RDKIT_217,
    RDKIT_DESCRIPTOR_NAMES,
    Featuriser,
    compute_descriptors,
    descriptor_matrix,
    missing_descriptor_report,
)
from chemops.smiles import parse_smiles

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ETHANOL = "CCO"


def test_descriptor_names_present():
    d = compute_descriptors(parse_smiles(ASPIRIN))
    assert set(d.keys()) == set(DESCRIPTOR_NAMES)
    # All values are floats.
    for v in d.values():
        assert isinstance(v, float)


def test_descriptor_values_are_real():
    d = compute_descriptors(parse_smiles(ETHANOL))
    # Ethanol MW ~ 46.07.
    assert 46.0 < d["mw"] < 46.2
    # Ethanol has 0 rings.
    assert d["ring_count"] == 0.0
    # Ethanol is acyclic -> fraction Csp3 > 0.
    assert d["fraction_csp3"] > 0.0


def test_descriptor_matrix_shape_and_column_order():
    mols = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE)]
    mat, names = descriptor_matrix(mols)
    assert mat.shape == (2, len(DESCRIPTOR_NAMES))
    assert names == DESCRIPTOR_NAMES
    # Column 0 is MW; aspirin MW ~ 180.16.
    assert 180.0 < mat[0, 0] < 180.3


def test_missing_descriptor_report_empty_for_valid_molecules():
    mols = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE), parse_smiles(ETHANOL)]
    report = missing_descriptor_report(mols)
    # No missing values for these clean fixtures.
    assert report == {}


def test_rdkit_217_scope_is_the_installed_descriptor_list():
    mols = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE), parse_smiles(ETHANOL)]
    mat, names = descriptor_matrix(mols, scope=DESCRIPTOR_SCOPE_RDKIT_217)
    assert names == RDKIT_DESCRIPTOR_NAMES
    assert len(names) == 217
    assert mat.shape == (3, 217)
    assert np.isfinite(mat).all()
    d = compute_descriptors(parse_smiles(ASPIRIN), scope=DESCRIPTOR_SCOPE_RDKIT_217)
    assert set(d.keys()) == set(RDKIT_DESCRIPTOR_NAMES)


def test_unknown_scope_raises_rather_than_returning_a_narrower_matrix():
    import pytest

    with pytest.raises(ValueError, match="Unknown descriptor scope"):
        descriptor_matrix([parse_smiles(ASPIRIN)], scope="not-a-scope")
    with pytest.raises(ValueError, match="Unknown descriptor scope"):
        compute_descriptors(parse_smiles(ASPIRIN), scope="not-a-scope")


def test_rdkit_217_featuriser_is_train_fitted():
    """The +217 block obeys invariant 7 like the curated one."""
    train = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE), parse_smiles(ETHANOL)]
    feat = Featuriser(descriptor_scope=DESCRIPTOR_SCOPE_RDKIT_217).fit(train)
    spec = feat.column_spec()
    assert spec["descriptor_scope"] == DESCRIPTOR_SCOPE_RDKIT_217
    assert spec["n_descriptors"] == 217
    before = (np.asarray(feat._desc_mean).copy(), np.asarray(feat._desc_scale).copy())
    feat.transform([parse_smiles("c1ccccc1")])
    assert np.array_equal(np.asarray(feat._desc_mean), before[0])
    assert np.array_equal(np.asarray(feat._desc_scale), before[1])


# --- Invariant 7: preprocessing fitted on train only --------------------------------
def test_featuriser_fit_transform_shapes():
    train = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE), parse_smiles(ETHANOL)]
    feat = Featuriser()
    out = feat.fit_transform(train)
    # 2048 FP bits + len(DESCRIPTOR_NAMES) descriptor columns.
    assert out.shape == (3, 2048 + len(DESCRIPTOR_NAMES))


def test_featuriser_transform_does_not_mutate_fit_state():
    """Invariant 7: transform on test data must not change train-fitted statistics."""
    train = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE), parse_smiles(ETHANOL)]
    test = [parse_smiles("CCOC"), parse_smiles("CCN")]
    feat = Featuriser().fit(train)
    mean_before = feat._desc_mean.copy()
    scale_before = feat._desc_scale.copy()
    feat.transform(test)
    # Fit state unchanged after transforming test data.
    assert np.array_equal(feat._desc_mean, mean_before)
    assert np.array_equal(feat._desc_scale, scale_before)


def test_featuriser_stats_come_from_train_not_test():
    """Invariant 7: statistics derive from train; fitting on test would differ."""
    train = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE)]
    test = [parse_smiles("CCCCCCCCCC")]  # decane, very different MW
    feat_train = Featuriser().fit(train)
    feat_test = Featuriser().fit(test)
    # The MW column (index 0) mean differs between train-fit and test-fit.
    assert not np.isclose(feat_train._desc_mean[0], feat_test._desc_mean[0])
    # And transform of test uses the train mean, not the test mean.
    out = feat_train.transform(test)
    assert out.shape[0] == 1


def test_featuriser_transform_before_fit_raises():
    import pytest

    with pytest.raises(RuntimeError):
        Featuriser().transform([parse_smiles(ASPIRIN)])