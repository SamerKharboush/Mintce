"""Physicochemical descriptors and the train-only featuriser (spec §4.2, bp §5.2).

Descriptor set (spec §4.2): MW, LogP, TPSA, HBD, HBA, rotatable bonds, ring count,
fraction Csp3, formal charge, aromaticity features.

Invariants held:
- No undocumented missing descriptor values: ``missing_descriptor_report`` enumerates any
  NaN/None per column so nothing is silently dropped (spec §10).
- Preprocessing is fitted on train only (invariant 7): ``Featuriser.fit`` records statistics
  from the training molecules; ``transform`` is inference-only and never mutates fit state.

Scopes: the curated spec §4.2 set (``curated``) and the installed RDKit descriptor functions
(``rdkit_217``, spec §4.1 row A). Both are measured here, and the measured count travels with
the names instead of being asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from chemops.fingerprints import MORGAN_BITS

#: Ordered descriptor names. Order is the column order of ``descriptor_matrix`` and is part of
#: the featurisation policy; do not reorder without bumping the featurisation version.
DESCRIPTOR_NAMES: list[str] = [
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "fraction_csp3",
    "formal_charge",
    "aromatic_rings",
    "aromatic_atoms",
]

#: Named descriptor scopes. A scope is a versioned, deterministic feature set (spec §3.7
#: invariant 6); an unknown one raises rather than silently returning a narrower matrix.
DESCRIPTOR_SCOPE_CURATED = "curated"
DESCRIPTOR_SCOPE_RDKIT_217 = "rdkit_217"

#: The installed RDKit descriptor functions (``rdkit.Chem.Descriptors._descList``), the
#: feature set of the spec §4.1 row-A "+217 RDKit descriptors" arm. The count is measured
#: from the installed release and carried with the names; it is never asserted to be 217.
RDKIT_DESCRIPTOR_NAMES: list[str] = [name for name, _ in Descriptors._descList]

#: Names per scope: the column order of the matrix produced for that scope.
SCOPE_DESCRIPTOR_NAMES: dict[str, list[str]] = {
    DESCRIPTOR_SCOPE_CURATED: list(DESCRIPTOR_NAMES),
    DESCRIPTOR_SCOPE_RDKIT_217: list(RDKIT_DESCRIPTOR_NAMES),
}


def _fraction_csp3(mol: Chem.Mol) -> float:
    """Fraction of heavy atoms that are sp3 carbon. 0.0 if no heavy atoms."""
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not heavy:
        return 0.0
    sp3_c = sum(1 for a in heavy if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3)
    return sp3_c / len(heavy)


def _aromatic_ring_count(mol: Chem.Mol) -> int:
    return sum(1 for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r))


def _aromatic_atom_count(mol: Chem.Mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())


def compute_descriptors(
    mol: Chem.Mol, *, scope: str = DESCRIPTOR_SCOPE_CURATED
) -> dict[str, float]:
    """Compute one scope's descriptor set for one molecule.

    Invariant: every name of the scope is present as a key; values are floats.
    A descriptor that RDKit cannot compute yields ``float('nan')`` and is reported by
    ``missing_descriptor_report`` — never silently absent.
    """
    if scope == DESCRIPTOR_SCOPE_CURATED:
        return {
            "mw": float(Descriptors.MolWt(mol)),
            "logp": float(Descriptors.MolLogP(mol)),
            "tpsa": float(Descriptors.TPSA(mol)),
            "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
            "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
            "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "ring_count": float(rdMolDescriptors.CalcNumRings(mol)),
            "fraction_csp3": float(_fraction_csp3(mol)),
            "formal_charge": float(Chem.GetFormalCharge(mol)),
            "aromatic_rings": float(_aromatic_ring_count(mol)),
            "aromatic_atoms": float(_aromatic_atom_count(mol)),
        }
    if scope == DESCRIPTOR_SCOPE_RDKIT_217:
        return {
            name: _rdkit_descriptor(mol, name) for name in RDKIT_DESCRIPTOR_NAMES
        }
    raise ValueError(
        f"Unknown descriptor scope: {scope!r}; expected one of "
        f"{sorted(SCOPE_DESCRIPTOR_NAMES)}"
    )


def _rdkit_descriptor(mol: Chem.Mol, name: str) -> float:
    """One installed RDKit descriptor by name; failures surface with the descriptor name."""
    try:
        return float(getattr(Descriptors, name)(mol))
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"RDKit descriptor {name!r} failed: {exc}") from exc


def descriptor_matrix(
    mols: list[Chem.Mol], *, scope: str = DESCRIPTOR_SCOPE_CURATED
) -> tuple[np.ndarray, list[str]]:
    """Stack descriptors into ``(n_mols, n_descriptors)`` float array.

    ``scope`` is the versioned, deterministic descriptor set (spec §3.7 invariant 6):
    ``"curated"`` is the spec §4.2 named set carried in ``DESCRIPTOR_NAMES`` — 11 columns as
    shipped — and ``"rdkit_217"`` is every descriptor function the installed RDKit release
    exposes (`RDKIT_DESCRIPTOR_NAMES`, the spec §4.1 row-A arm). Any caller that needs a count
    reads it from the returned ``names`` rather than assuming a number (the spec's "+217" is
    never asserted here). An unknown scope raises rather than silently returning a narrower
    matrix.

    Invariant: column order matches the returned names exactly; deterministic.
    """
    if scope not in SCOPE_DESCRIPTOR_NAMES:
        raise ValueError(
            f"Unknown descriptor scope: {scope!r}; expected one of "
            f"{sorted(SCOPE_DESCRIPTOR_NAMES)}"
        )
    names: list[str] = list(SCOPE_DESCRIPTOR_NAMES[scope])
    if not mols:
        return np.empty((0, len(names)), dtype=float), names
    descriptors = [compute_descriptors(m, scope=scope) for m in mols]
    rows = [[values[name] for name in names] for values in descriptors]
    return np.asarray(rows, dtype=float), names


def missing_descriptor_report(mols: list[Chem.Mol]) -> dict[str, list[int]]:
    """Report which descriptor columns have NaN/None, with the row indices affected.

    Invariant: no undocumented missing values (spec §10). Every missing cell is listed here;
    nothing is silently dropped or imputed without a record.
    """
    mat, names = descriptor_matrix(mols)
    report: dict[str, list[int]] = {}
    for col, name in enumerate(names):
        bad = [int(r) for r in np.where(~np.isfinite(mat[:, col]))[0]]
        if bad:
            report[name] = bad
    return report


@dataclass
class Featuriser:
    """Train-only featuriser: Morgan bits + scaled descriptors (invariant 7).

    ``fit`` records the imputer and scaler statistics from the training molecules only.
    ``transform`` is inference-only: it applies the recorded statistics and never mutates
    fit state, so a later test-set transform cannot leak test statistics into training.

    The featurisation version is recorded so output identity is versioned alongside the
    standardisation policy.

    ``fp_scope`` / ``descriptor_scope`` are named, versioned feature-set scopes
    (spec §3.7 invariant 6): they are recorded in ``column_spec`` and an unknown one raises,
    so a narrower matrix can never be produced silently.
    """

    featurisation_version: str = "1.0.0"
    with_descriptors: bool = True
    imputer_fill: float = 0.0
    fp_scope: str = "morgan"
    descriptor_scope: str = "curated"
    _fitted: bool = field(default=False, init=False)
    _desc_mean: np.ndarray | None = field(default=None, init=False)
    _desc_scale: np.ndarray | None = field(default=None, init=False)
    _descriptor_names: list[str] = field(default_factory=list, init=False)

    def column_spec(self) -> dict[str, object]:
        """Recorded identity of the produced feature matrix.

        Invariant: every column count is measured from what was actually produced, so a
        caller can report the descriptor width instead of assuming it.
        """
        return {
            "featurisation_version": self.featurisation_version,
            "with_descriptors": self.with_descriptors,
            "imputer_fill": self.imputer_fill,
            "fp_scope": self.fp_scope,
            "fp_bits": MORGAN_BITS,
            "descriptor_scope": self.descriptor_scope,
            "descriptor_names": list(self._descriptor_names),
            "n_descriptors": len(self._descriptor_names),
        }

    def _descriptor_block(self, mols: list[Chem.Mol]) -> np.ndarray:
        mat, names = descriptor_matrix(mols, scope=self.descriptor_scope)
        self._descriptor_names = list(names)
        # Impute missing with a fixed, recorded fill value (no data-derived imputation).
        return np.where(np.isfinite(mat), mat, self.imputer_fill)

    def fit(self, mols: list[Chem.Mol]) -> "Featuriser":
        """Fit imputer/scaler statistics on TRAIN molecules only.

        Invariant: statistics derive exclusively from the molecules passed here. A later
        ``transform`` on test data cannot change them.
        """
        block = self._descriptor_block(mols)
        if block.shape[0] == 0:
            raise ValueError("Featuriser.fit requires at least one molecule")
        self._desc_mean = block.mean(axis=0)
        scale = block.std(axis=0)
        scale[scale == 0] = 1.0
        self._desc_scale = scale
        self._fitted = True
        return self

    def transform(self, mols: list[Chem.Mol]) -> np.ndarray:
        """Return the feature matrix. Inference-only; never mutates fit state.

        Invariant: calling ``transform`` does not change ``_desc_mean`` / ``_desc_scale``.
        """
        if not self._fitted:
            raise RuntimeError("Featuriser.transform called before fit")
        from chemops.fingerprints import fingerprint_matrix

        fp = fingerprint_matrix(mols, kind="bit", scope=self.fp_scope).astype(float)
        if not self.with_descriptors:
            self._descriptor_names = []
            return fp
        block = self._descriptor_block(mols)
        scaled = (block - self._desc_mean) / self._desc_scale
        return np.hstack([fp, scaled])

    def fit_transform(self, mols: list[Chem.Mol]) -> np.ndarray:
        """Convenience: fit on ``mols`` then transform the same ``mols``."""
        return self.fit(mols).transform(mols)