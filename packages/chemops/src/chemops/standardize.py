"""Deterministic, version-pinned standardisation pipeline (spec §3.7, bp §4.1).

Pipeline stages, in order: parse/validate -> sanitise -> salt/fragment policy ->
parent identification -> tautomer/charge policy -> stereochemistry preservation ->
canonical isomeric SMILES -> stable compound id.

Design decisions the spec leaves open (recorded here, not scattered):
- Salt/fragment policy: retain the largest organic fragment (organic = contains >=1 carbon)
  by heavy-atom count; ties broken by canonical SMILES ascending. Fully deterministic and
  independent of any RDKit salt-list contents, so it cannot drift across RDKit versions.
- Tautomer/charge policy: ``preserve`` — no tautomer canonicalisation, formal charge kept
  as submitted. Tautomer enumeration is version-sensitive and would change structure identity;
  it is opt-in via a future policy version, never the default.
- Compound id: ``cmp_`` + first 12 hex of SHA-256 over ``f"{policy_version}|{canonical_smiles}"``.
  Derived from versioned structure identity, never a row number (invariant 5).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from rdkit import Chem

from chemops.smiles import parse_smiles

#: Single source of truth for the standardisation policy version. The compound id and every
#: serialised output depend on this string. Never hardcode it elsewhere.
STANDARDISATION_VERSION: str = "1.0.0"

#: Tautomer/charge policy identifiers. ``preserve`` is the only v1 policy.
TAUTOMER_POLICY_PRESERVE = "preserve"
CHARGE_POLICY_PRESERVE = "preserve"

#: Salt/fragment policy identifier.
FRAGMENT_POLICY_LARGEST_ORGANIC = "largest_organic_fragment_by_heavy_atom_count"


@dataclass(frozen=True)
class StandardisationPolicy:
    """Versioned standardisation policy.

    Invariant: the policy version string is the single key that determines output identity
    (invariants 4, 5, 6). Two runs with the same policy version and same input MUST produce
    byte-identical output.
    """

    version: str = STANDARDISATION_VERSION
    tautomer_policy: str = TAUTOMER_POLICY_PRESERVE
    charge_policy: str = CHARGE_POLICY_PRESERVE
    fragment_policy: str = FRAGMENT_POLICY_LARGEST_ORGANIC

    def policy_string(self) -> str:
        """Canonical, ordered description of the policy. The id hashes this plus the structure."""
        return (
            f"v={self.version};taut={self.tautomer_policy};"
            f"chg={self.charge_policy};frag={self.fragment_policy}"
        )


@dataclass
class StandardisedRecord:
    """Result of standardising one input structure.

    Invariants held:
    - ``original_smiles`` is the untouched submission (invariant 1).
    - ``parent_smiles`` is the standardised parent, stored separately (invariant 1).
    - ``retained_fragment`` / ``fragment_reason`` record which fragment was kept AND why
      (invariant 3) — the reason is a field, not a log line.
    - ``stereo_preserved`` is True iff a defined stereocentre in the input survives (invariant 2).
    - ``compound_id`` derives from versioned structure identity (invariant 5).
    """

    original_smiles: str
    parent_smiles: str
    canonical_smiles: str
    compound_id: str
    retained_fragment: str
    fragment_reason: str
    stereo_preserved: bool
    policy_version: str
    policy_string: str
    n_input_fragments: int = 0
    n_output_fragments: int = 1
    notes: list[str] = field(default_factory=list)


def _largest_organic_fragment(mol: Chem.Mol) -> tuple[Chem.Mol, str, str]:
    """Return (fragment, retained_smiles, reason) per the largest-organic-fragment policy.

    Invariant: deterministic. Ties broken by canonical SMILES ascending so the result never
    depends on RDKit's internal fragment ordering.
    """
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(fragments) <= 1:
        return mol, Chem.MolToSmiles(mol), "single_fragment_no_split"

    organic: list[tuple[int, str, Chem.Mol]] = []
    for frag in fragments:
        has_carbon = any(a.GetAtomicNum() == 6 for a in frag.GetAtoms())
        if not has_carbon:
            continue
        heavy = sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() > 1)
        can = Chem.MolToSmiles(frag)
        organic.append((heavy, can, frag))

    if not organic:
        # Every fragment is inorganic (e.g. a bare salt). Keep the whole input, say so.
        return mol, Chem.MolToSmiles(mol), "no_organic_fragment_retained"

    # Max heavy atoms; tie-break by canonical SMILES ascending (lexicographically smallest).
    organic.sort(key=lambda t: (-t[0], t[1]))
    best = organic[0][2]
    return best, Chem.MolToSmiles(best), FRAGMENT_POLICY_LARGEST_ORGANIC


def _has_defined_stereo(mol: Chem.Mol) -> bool:
    """True iff the molecule carries at least one defined stereocentre or bond stereo."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for atom in mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            return True
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            return True
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() != Chem.BondStereo.STEREONONE:
            return True
    return False


def _stereo_survives(parent: Chem.Mol) -> bool:
    """True iff the parent still carries defined stereo after standardisation."""
    return _has_defined_stereo(parent)


def compound_id(policy: StandardisationPolicy, canonical_smiles: str) -> str:
    """Stable id from versioned structure identity (invariant 5).

    Invariant: same policy version + same canonical structure => same id, regardless of row
    position. A changed policy version => changed id.
    """
    digest = hashlib.sha256(f"{policy.policy_string()}|{canonical_smiles}".encode("utf-8")).hexdigest()
    return f"cmp_{digest[:12]}"


def standardise(smiles: str, policy: StandardisationPolicy | None = None) -> StandardisedRecord:
    """Run the full standardisation pipeline on one SMILES string.

    Invariants held (spec §3.7):
    1. Original preserved alongside standardised parent.
    2. Stereochemistry never silently removed (recorded in ``stereo_preserved``).
    3. Salt/fragment retained with reason recorded as a field.
    4. Tautomer/charge policy explicit and versioned (in ``policy_string``).
    5. Stable compound id from versioned structure identity.
    6. Same input + same policy version => byte-identical serialised output.
    """
    if policy is None:
        policy = StandardisationPolicy()

    mol = parse_smiles(smiles)
    input_stereo = _has_defined_stereo(mol)
    n_in = len(Chem.GetMolFrags(mol))

    parent, retained_smiles, reason = _largest_organic_fragment(mol)

    # Tautomer/charge policy: preserve means we do NOT enumerate tautomers and do NOT alter
    # formal charge. The canonical SMILES is computed on the parent as-is.
    Chem.AssignStereochemistry(parent, cleanIt=True, force=True)
    canonical = Chem.MolToSmiles(parent, isomericSmiles=True)

    stereo_kept = _stereo_survives(parent)
    notes: list[str] = []
    if input_stereo and not stereo_kept:
        # This must never happen silently; surface it. The pipeline does not strip stereo.
        notes.append("input_had_stereo_but_parent_lost_it")

    cid = compound_id(policy, canonical)

    return StandardisedRecord(
        original_smiles=smiles,
        parent_smiles=Chem.MolToSmiles(parent),
        canonical_smiles=canonical,
        compound_id=cid,
        retained_fragment=retained_smiles,
        fragment_reason=reason,
        stereo_preserved=stereo_kept,
        policy_version=policy.version,
        policy_string=policy.policy_string(),
        n_input_fragments=n_in,
        n_output_fragments=len(Chem.GetMolFrags(parent)),
        notes=notes,
    )