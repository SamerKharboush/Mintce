"""Tests for chemops standardisation — the spec §3.7 invariants.

Each test maps to a numbered invariant. These are real assertions on computed values.
"""

import json
import subprocess
import sys

from chemops.standardize import (
    STANDARDISATION_VERSION,
    StandardisationPolicy,
    standardise,
)

# Fixtures: aspirin, caffeine, a salt form, a stereocentre, a charged species, an acyclic
# molecule, an invalid string.
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
SALT_FORM = "CC(=O)Oc1ccccc1C(=O)O.[Na+]"
STEREO = "C[C@H](O)C(=O)O"  # (R)-lactic acid, defined stereocentre
CHARGED = "CC(=O)[O-].[Na+]"  # sodium acetate
ACYCLIC = "CCCCCCCCCC"  # decane, no rings
INVALID = "not_a_smiles((("


# --- Invariant 1: original preserved alongside standardised parent -------------------
def test_original_preserved_and_parent_distinct():
    rec = standardise(SALT_FORM)
    # Original is the untouched submission.
    assert rec.original_smiles == SALT_FORM
    # Parent is stored separately and differs from the salt form.
    assert rec.parent_smiles != SALT_FORM
    # Parent has no sodium.
    assert "Na" not in rec.parent_smiles


# --- Invariant 2: stereochemistry never silently removed ----------------------------
def test_stereo_survives_standardisation():
    rec = standardise(STEREO)
    assert rec.stereo_preserved is True
    # The canonical isomeric SMILES must still carry a stereo descriptor.
    assert "@" in rec.canonical_smiles


def test_stereo_not_silently_added_when_absent():
    rec = standardise(ASPIRIN)
    # Aspirin has no stereocentre; none should appear.
    assert "@" not in rec.canonical_smiles


# --- Invariant 3: salt/fragment retained with reason recorded -----------------------
def test_fragment_reason_recorded():
    rec = standardise(SALT_FORM)
    assert rec.fragment_reason  # non-empty reason field
    assert rec.n_input_fragments == 2
    assert rec.n_output_fragments == 1
    # The retained fragment is recorded and is organic (contains carbon).
    assert "C" in rec.retained_fragment


def test_single_fragment_reason():
    rec = standardise(ASPIRIN)
    assert rec.fragment_reason == "single_fragment_no_split"


# --- Invariant 4: tautomer/charge policy explicit and versioned ---------------------
def test_policy_versioned_and_explicit():
    rec = standardise(ASPIRIN)
    assert rec.policy_version == STANDARDISATION_VERSION
    # Policy string names tautomer and charge policy explicitly.
    assert "taut=" in rec.policy_string
    assert "chg=" in rec.policy_string
    assert "frag=" in rec.policy_string


# --- Invariant 5: stable compound id from versioned structure identity --------------
def test_compound_id_stable_across_row_position():
    # Same molecule, different row position -> same id.
    a = standardise(ASPIRIN)
    b = standardise(ASPIRIN)
    assert a.compound_id == b.compound_id
    assert a.compound_id.startswith("cmp_")


def test_changed_policy_version_changes_id():
    rec_v1 = standardise(ASPIRIN, StandardisationPolicy(version=STANDARDISATION_VERSION))
    rec_v2 = standardise(ASPIRIN, StandardisationPolicy(version="2.0.0"))
    assert rec_v1.compound_id != rec_v2.compound_id


def test_different_molecules_get_different_ids():
    a = standardise(ASPIRIN)
    c = standardise(CAFFEINE)
    assert a.compound_id != c.compound_id


# --- Invariant 6: determinism (byte-identical across processes) ---------------------
def test_determinism_byte_identical_across_processes():
    """Invariant 6: same input + same policy version => byte-identical output.

    Proof: standardise a fixture set in two *separate* Python processes and compare the
    serialised JSON byte for byte. Byte comparison, not object equality.
    """
    fixtures = [ASPIRIN, CAFFEINE, SALT_FORM, STEREO, CHARGED, ACYCLIC]
    script = (
        "import json, sys;"
        "from chemops.standardize import standardise;"
        f"fx = {fixtures!r};"
        "out = [standardise(s).__dict__ for s in fx];"
        "sys.stdout.write(json.dumps(out, sort_keys=True))"
    )
    runs = [
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            check=True,
        ).stdout
        for _ in range(2)
    ]
    # Byte-for-byte identical.
    assert runs[0] == runs[1]
    # And it is valid JSON with the expected record count.
    parsed = json.loads(runs[0])
    assert len(parsed) == len(fixtures)


# --- Invalid input -------------------------------------------------------------------
def test_invalid_smiles_raises_in_standardise():
    import pytest

    with pytest.raises(ValueError):
        standardise(INVALID)