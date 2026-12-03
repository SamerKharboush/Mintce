"""Bemis-Murcko scaffold split (spec §5.1, bp §4.2).

Invariant: whole scaffold groups per partition; no scaffold appears in both train and test.
Acyclic molecules are handled explicitly — each acyclic molecule is its own group (keyed by
compound id), never silently grouped under a shared empty scaffold.
"""

from __future__ import annotations

import random
from collections import defaultdict

from chemops.scaffolds import is_acyclic, scaffold_smiles
from rdkit import Chem

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest


def scaffold_split(
    compound_ids: list[str],
    mol_map: dict[str, Chem.Mol],
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    dataset_version: str = "unknown",
    source_release: str = "unknown",
    curation_version: str = "unknown",
    standardisation_version: str = "unknown",
) -> SplitResult:
    """Scaffold split using Bemis-Murcko scaffold groups.

    Acyclic molecules are each assigned their own group (keyed ``acyclic:{compound_id}``)
    so they are never silently merged under an empty scaffold.

    Invariant: no scaffold group spans two partitions.
    """
    # Group by scaffold. Acyclic -> unique group per compound.
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in compound_ids:
        mol = mol_map[cid]
        if is_acyclic(mol):
            groups[f"acyclic:{cid}"] = [cid]
        else:
            groups[scaffold_smiles(mol)].append(cid)

    group_keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    n_train = max(1, int(n_groups * train_frac))
    n_val = max(1, int(n_groups * val_frac)) if n_groups > 2 else 0

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for idx, key in enumerate(group_keys):
        if idx < n_train:
            train.extend(groups[key])
        elif idx < n_train + n_val:
            val.extend(groups[key])
        else:
            test.extend(groups[key])

    manifest = build_manifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy="scaffold",
        split_seed=seed,
        algorithm="bemis_murcko",
        cutoff=None,
        train_ids=train,
        validation_ids=val,
        test_ids=test,
    )
    return SplitResult(train_ids=train, validation_ids=val, test_ids=test, manifest=manifest)