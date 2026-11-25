"""Tests for chemops Bemis-Murcko scaffolds (spec §5.1, §10)."""

from chemops.scaffolds import bemis_murcko_scaffold, is_acyclic, scaffold_smiles
from chemops.smiles import parse_smiles

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ACYCLIC = "CCCCCCCCCC"  # decane


def test_scaffold_reproducible():
    a = scaffold_smiles(parse_smiles(ASPIRIN))
    b = scaffold_smiles(parse_smiles(ASPIRIN))
    assert a == b
    # Aspirin's scaffold is a benzene ring.
    assert "c1ccccc1" in a


def test_scaffold_differs_for_different_molecules():
    a = scaffold_smiles(parse_smiles(ASPIRIN))
    c = scaffold_smiles(parse_smiles(CAFFEINE))
    assert a != c


def test_acyclic_handled_explicitly():
    mol = parse_smiles(ACYCLIC)
    assert is_acyclic(mol) is True
    # Empty string is the documented acyclic sentinel, not a shared fake scaffold.
    assert scaffold_smiles(mol) == ""


def test_scaffold_mol_for_acyclic_is_empty():
    mol = parse_smiles(ACYCLIC)
    scaf = bemis_murcko_scaffold(mol)
    assert scaf.GetNumAtoms() == 0


def test_is_acyclic_false_for_ringed():
    assert is_acyclic(parse_smiles(ASPIRIN)) is False