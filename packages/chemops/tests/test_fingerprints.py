"""Tests for chemops fingerprints — determinism and dimensions (spec §4.2, §10)."""

import numpy as np

from chemops.fingerprints import (
    MORGAN_BITS,
    MORGAN_RADIUS,
    count_fingerprint,
    fingerprint_matrix,
    morgan_fingerprint,
)
from chemops.smiles import parse_smiles

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def test_morgan_dimensions():
    fp = morgan_fingerprint(parse_smiles(ASPIRIN))
    assert fp.shape == (MORGAN_BITS,)
    assert MORGAN_RADIUS == 2
    assert MORGAN_BITS == 2048


def test_morgan_deterministic():
    a = morgan_fingerprint(parse_smiles(ASPIRIN))
    b = morgan_fingerprint(parse_smiles(ASPIRIN))
    assert np.array_equal(a, b)


def test_morgan_differs_for_different_molecules():
    a = morgan_fingerprint(parse_smiles(ASPIRIN))
    c = morgan_fingerprint(parse_smiles(CAFFEINE))
    assert not np.array_equal(a, c)


def test_count_fingerprint_shape_and_deterministic():
    a = count_fingerprint(parse_smiles(ASPIRIN))
    b = count_fingerprint(parse_smiles(ASPIRIN))
    assert a.shape == (MORGAN_BITS,)
    assert np.array_equal(a, b)


def test_fingerprint_matrix_shape_and_order():
    mols = [parse_smiles(ASPIRIN), parse_smiles(CAFFEINE)]
    mat = fingerprint_matrix(mols, kind="bit")
    assert mat.shape == (2, MORGAN_BITS)
    # Row order follows input order.
    assert np.array_equal(mat[0], morgan_fingerprint(mols[0]))
    assert np.array_equal(mat[1], morgan_fingerprint(mols[1]))


def test_empty_matrix():
    mat = fingerprint_matrix([], kind="bit")
    assert mat.shape == (0, MORGAN_BITS)