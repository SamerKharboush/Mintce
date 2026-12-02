"""Deterministic molecular fingerprints (spec §4.2, bp §5.2).

Invariant held: fingerprint dimensions and output are deterministic (spec §10). Uses
``MorganGenerator`` (RDKit 2026.9.2) rather than the deprecated
``GetMorganFingerprintAsBitVect``.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

#: Spec §4.2: Morgan radius 2, 2,048 bits. Named constants, not magic literals.
MORGAN_RADIUS: int = 2
MORGAN_BITS: int = 2048

#: Count FP is an ablation arm (spec §4.2); behind a flag, not the default.
_COUNT_FP_ENABLED: bool = False

#: Module-level generator. RDKit generators are stateless w.r.t. inputs, so reuse is safe and
#: keeps output identical across calls.
_MORGAN_BIT_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
)
_MORGAN_COUNT_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_BITS, countSimulation=False
)


def morgan_fingerprint(mol: Chem.Mol, n_bits: int = MORGAN_BITS, radius: int = MORGAN_RADIUS) -> np.ndarray:
    """Return the Morgan bit vector as a ``uint8`` array of length ``n_bits``.

    Invariant: deterministic. Same molecule + same (radius, n_bits) => identical array,
    independent of call order or process.
    """
    if n_bits == MORGAN_BITS and radius == MORGAN_RADIUS:
        fp = _MORGAN_BIT_GEN.GetFingerprint(mol)
    else:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = gen.GetFingerprint(mol)
    return np.frombuffer(fp.ToBitString().encode("utf-8"), dtype=np.uint8) - ord("0")


def count_fingerprint(mol: Chem.Mol, n_bits: int = MORGAN_BITS, radius: int = MORGAN_RADIUS) -> np.ndarray:
    """Return the Morgan count vector as ``uint32`` (ablation arm, spec §4.2).

    Invariant: deterministic. Same molecule + same params => identical counts.
    """
    if n_bits == MORGAN_BITS and radius == MORGAN_RADIUS:
        fp = _MORGAN_COUNT_GEN.GetCountFingerprint(mol)
    else:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = gen.GetCountFingerprint(mol)
    # UIntSparseIntVect -> dense uint32 array of length n_bits.
    arr = np.zeros(n_bits, dtype=np.uint32)
    for idx, val in fp.GetNonzeroElements().items():
        arr[idx] = val
    return arr


def fingerprint_matrix(
    mols: list[Chem.Mol], kind: str = "bit", *, scope: str = "morgan"
) -> np.ndarray:
    """Stack fingerprints for a list of molecules into a 2-D array.

    ``scope`` names the fingerprint set deterministically and version-pinned
    (spec §3.7 invariant 6): ``"morgan"`` returns the Morgan bit block alone;
    ``"full"`` appends nothing today but is the anchor a new block must extend. An unknown
    scope raises rather than silently returning a narrower matrix.

    Invariant: deterministic row order follows input order; dimensions are
    ``(len(mols), MORGAN_BITS)``.
    """
    if scope not in ("morgan", "full"):
        raise ValueError(f"Unknown fingerprint scope: {scope!r}")
    if kind == "bit":
        rows = [morgan_fingerprint(m) for m in mols]
    elif kind == "count":
        rows = [count_fingerprint(m) for m in mols]
    else:
        raise ValueError(f"Unknown fingerprint kind: {kind!r}")
    if not rows:
        return np.empty((0, MORGAN_BITS), dtype=np.uint8)
    return np.vstack(rows)