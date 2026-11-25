"""SMILES parsing and validation.

Invariant held: a valid SMILES parses to a sanitised RDKit Mol; an invalid SMILES raises
``ValueError`` rather than returning a half-built object (spec §10 chemistry acceptance).
"""

from __future__ import annotations

from rdkit import Chem


def parse_smiles(smiles: str) -> Chem.Mol:
    """Parse and sanitise a SMILES string.

    Invariant: valid input returns a sanitised ``Mol``; invalid input raises ``ValueError``.
    The original string is never mutated.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return mol


def is_valid_smiles(smiles: str) -> bool:
    """Return True iff ``smiles`` parses and sanitises.

    Invariant: never raises; a parse failure is reported as ``False``.
    """
    try:
        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False