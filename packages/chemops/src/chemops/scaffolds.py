"""Bemis-Murcko scaffold extraction (spec §5.1, bp §4.2).

Invariant held: scaffold extraction is valid and reproducible (spec §10). Acyclic molecules
are handled explicitly — they return an empty scaffold and ``is_acyclic`` is True — never
silently grouped under a shared empty scaffold without a flag.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def is_acyclic(mol: Chem.Mol) -> bool:
    """True iff the molecule has no rings.

    Invariant: acyclic molecules are flagged explicitly so a split can treat them apart from
    a shared empty scaffold (bp §4.2).
    """
    return mol.GetRingInfo().NumRings() == 0


def bemis_murcko_scaffold(mol: Chem.Mol) -> Chem.Mol:
    """Return the Bemis-Murcko scaffold as a ``Mol``.

    Invariant: deterministic and reproducible. For an acyclic molecule the scaffold is an
    empty molecule (no atoms); callers should check ``is_acyclic`` first.
    """
    return MurckoScaffold.GetScaffoldForMol(mol)


def scaffold_smiles(mol: Chem.Mol) -> str:
    """Canonical SMILES of the Bemis-Murcko scaffold.

    Invariant: acyclic input returns ``""`` (empty string), an explicit sentinel — never a
    shared fake scaffold. The empty string is the documented acyclic marker.
    """
    if is_acyclic(mol):
        return ""
    return Chem.MolToSmiles(bemis_murcko_scaffold(mol))