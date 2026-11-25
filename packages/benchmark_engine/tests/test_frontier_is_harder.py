"""The structural-frontier split must be measurably harder than the scaffold split.

Ticket 05 and spec 5.1 require a fifth split that tests unfamiliarity *beyond scaffold
identity*. That requirement is only met if the split actually produces a test set further
from train than a scaffold split does -- so this file measures it rather than trusting the
algorithm's description.

Hardness is measured as **test-to-train nearest-neighbour Tanimoto similarity**: for each
test compound, the highest similarity to any training compound. Lower means the model has
less to lean on, so lower is harder.

Why this is a property test and not a reproduction of a published number: the +87.0% median
error inflation in research-brief.md section 4 is the preprint authors' result on their six
tasks, measured as model error. It is not an oracle for our split and is deliberately not
asserted here. What we assert is the ordering the split exists to create, which is our own
claim and therefore ours to verify.

The scaffold-split assertion is the interesting one. On this fixture a scaffold split leaves
at least one test compound highly similar to a training compound -- different Bemis-Murcko
scaffold, nearly the same molecule. That is precisely the hidden-failure mode the frontier
split is specified to expose.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from benchmark_engine.splits import frontier_split, random_split, scaffold_split
from chemops.fingerprints import MORGAN_BITS, MORGAN_RADIUS

RDLogger.DisableLog("rdApp.*")

# A deliberately structured fixture: several tight congeneric series (quinazolines,
# indoles, benzenes, pyridines) plus structurally remote families (alkanes, polyols,
# fused saturated rings, macrocycles). A split that only looks at scaffold identity
# cannot tell a decorated quinazoline from its near neighbour.
FIXTURE_SMILES = [
    # quinazolin-4-amines (EGFR-like congeneric series)
    "Nc1ncnc2ccccc12",
    "Nc1ncnc2cc(Cl)ccc12",
    "Nc1ncnc2cc(OC)c(OC)cc12",
    "CNc1ncnc2ccccc12",
    "Nc1ncnc2cc(Br)ccc12",
    "Nc1ncnc2ccc(F)cc12",
    "CCNc1ncnc2ccccc12",
    "Nc1ncnc2cc(C)ccc12",
    # indoles
    "c1ccc2[nH]ccc2c1",
    "Cc1c[nH]c2ccccc12",
    "CCc1c[nH]c2ccccc12",
    "c1ccc2[nH]c(C)cc2c1",
    "OCc1c[nH]c2ccccc12",
    "Clc1ccc2[nH]ccc2c1",
    "c1ccc2[nH]c(CC)cc2c1",
    # monosubstituted benzenes
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "Clc1ccccc1",
    "COc1ccccc1",
    "O=C(O)c1ccccc1",
    "CC(=O)c1ccccc1",
    # pyridines
    "c1ccncc1",
    "Cc1ccncc1",
    "Oc1ccncc1",
    "Nc1ccncc1",
    "Clc1ccncc1",
    "COc1ccncc1",
    # structurally remote: alkanes and alcohols
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCCCCCC",
    "CCCCCCCC",
    "CCO",
    "CCCO",
    "CCCCO",
    # polyols
    "OCC(O)C(O)C(O)C(O)CO",
    "OCC(O)CO",
    "OCC(O)C(O)CO",
    # fused saturated rings
    "C1CC2CCC3CCCCC3C2C1",
    "C1CC2CCC3CCC(=O)CC3C2C1",
    # nitro / sulfonamide
    "O=[N+]([O-])c1ccccc1",
    "NS(=O)(=O)c1ccccc1",
    "O=S(=O)(N)c1ccc(C)cc1",
    # macrocycle-ish
    "C1CCCCCCCCC1",
    "O=C1CCCCCCCCC1",
]


@pytest.fixture(scope="module")
def fixture_data():
    mols = [Chem.MolFromSmiles(s) for s in FIXTURE_SMILES]
    assert all(m is not None for m in mols), "fixture contains an unparseable SMILES"
    ids = [f"c{i:03d}" for i in range(len(mols))]
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
    )
    fps = {i: np.array(gen.GetFingerprint(m), dtype=bool) for i, m in zip(ids, mols)}
    return ids, dict(zip(ids, mols)), dict(zip(ids, FIXTURE_SMILES)), fps


def _tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def _nn_similarities(result, fps) -> list[float]:
    """For each test compound, its highest Tanimoto similarity to any train compound."""
    return [
        max(_tanimoto(fps[t], fps[r]) for r in result.train_ids)
        for t in result.test_ids
    ]


def test_frontier_test_set_is_further_from_train_than_scaffold(fixture_data):
    ids, mol_map, parent_map, fps = fixture_data
    frontier_mean = float(np.mean(_nn_similarities(frontier_split(ids, mol_map), fps)))
    scaffold_mean = float(np.mean(_nn_similarities(scaffold_split(ids, mol_map), fps)))
    assert frontier_mean < scaffold_mean, (
        f"frontier split is not harder than scaffold: {frontier_mean:.4f} vs "
        f"{scaffold_mean:.4f} mean test-to-train NN similarity"
    )


def test_split_hardness_is_ordered_random_scaffold_frontier(fixture_data):
    """The three splits must form a hardness ladder, which is the whole point of having them."""
    ids, mol_map, parent_map, fps = fixture_data
    random_mean = float(np.mean(_nn_similarities(random_split(ids, parent_map), fps)))
    scaffold_mean = float(np.mean(_nn_similarities(scaffold_split(ids, mol_map), fps)))
    frontier_mean = float(np.mean(_nn_similarities(frontier_split(ids, mol_map), fps)))
    assert frontier_mean < scaffold_mean < random_mean, (
        "expected random easiest, frontier hardest; got "
        f"random={random_mean:.4f} scaffold={scaffold_mean:.4f} frontier={frontier_mean:.4f}"
    )


def test_scaffold_split_leaves_a_near_neighbour_in_test(fixture_data):
    """Documents the weakness the frontier split exists to fix.

    A scaffold split can place a compound in test that is nearly identical to one in
    train, because their Bemis-Murcko scaffolds differ while the molecules do not. If this
    test ever fails, the fixture has lost its congeneric series and the comparison above
    is no longer meaningful.
    """
    ids, mol_map, _, fps = fixture_data
    worst = max(_nn_similarities(scaffold_split(ids, mol_map), fps))
    assert worst > 0.5, (
        f"scaffold split's closest test-to-train pair is only {worst:.4f} similar; "
        "the fixture no longer demonstrates the hidden-failure mode"
    )


def test_frontier_split_keeps_every_test_compound_distant(fixture_data):
    """No test compound should have a close training neighbour under the frontier split."""
    ids, mol_map, _, fps = fixture_data
    worst = max(_nn_similarities(frontier_split(ids, mol_map), fps))
    assert worst < 0.5, (
        f"frontier split left a test compound {worst:.4f} similar to train, which "
        "defeats the purpose of a frontier split"
    )


def test_frontier_partitions_are_disjoint_and_complete(fixture_data):
    ids, mol_map, _, _ = fixture_data
    result = frontier_split(ids, mol_map)
    parts = [set(result.train_ids), set(result.validation_ids), set(result.test_ids)]
    for i, a in enumerate(parts):
        for b in parts[i + 1 :]:
            assert not (a & b), "split partitions overlap"
    assert set().union(*parts) == set(ids), "split does not cover every compound"


def test_frontier_split_is_deterministic(fixture_data):
    ids, mol_map, _, _ = fixture_data
    a = frontier_split(ids, mol_map)
    b = frontier_split(ids, mol_map)
    assert (a.train_ids, a.validation_ids, a.test_ids) == (
        b.train_ids,
        b.validation_ids,
        b.test_ids,
    )
