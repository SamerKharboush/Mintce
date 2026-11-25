"""Tests for chemops SMILES parsing (spec §10 chemistry acceptance)."""

import pytest

from chemops.smiles import is_valid_smiles, parse_smiles


def test_valid_smiles_parses():
    mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    assert mol is not None
    assert mol.GetNumAtoms() > 0


def test_invalid_smiles_raises():
    with pytest.raises(ValueError):
        parse_smiles("not_a_smiles(((")


def test_is_valid_smiles_true_and_false():
    assert is_valid_smiles("CCO") is True
    assert is_valid_smiles("C(((") is False