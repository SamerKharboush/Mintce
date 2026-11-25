"""Random split with parent grouping (spec §5.1, bp §4.2).

Invariant: identical standardised parents are grouped — no parent appears in both train
and test. The split is deterministic given the seed.
"""

from __future__ import annotations

import random
from collections import defaultdict

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest


def random_split(
    compound_ids: list[str],
    parent_map: dict[str, str],
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    dataset_version: str = "unknown",
    source_release: str = "unknown",
    curation_version: str = "unknown",
    standardisation_version: str = "unknown",
) -> SplitResult:
    """Random split that groups identical standardised parents.

    Parameters
    ----------
    compound_ids : list of compound ids.
    parent_map : maps compound_id -> parent_smiles. Compounds with the same parent_smiles
        are grouped and never split across partitions.
    seed : random seed for reproducibility.
    train_frac, val_frac : nominal fractions; grouping may shift actual fractions.

    Invariant: no parent appears in more than one partition.
    """
    # Group compound ids by parent.
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in compound_ids:
        parent = parent_map.get(cid, cid)
        groups[parent].append(cid)

    # Shuffle groups deterministically.
    group_keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    # Allocate whole groups.
    n_groups = len(group_keys)
    n_train_groups = max(1, int(n_groups * train_frac))
    n_val_groups = max(1, int(n_groups * val_frac)) if n_groups > 2 else 0

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for idx, key in enumerate(group_keys):
        if idx < n_train_groups:
            train.extend(groups[key])
        elif idx < n_train_groups + n_val_groups:
            val.extend(groups[key])
        else:
            test.extend(groups[key])

    manifest = build_manifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy="random",
        split_seed=seed,
        algorithm="parent_grouped_random",
        cutoff=None,
        train_ids=train,
        validation_ids=val,
        test_ids=test,
    )
    return SplitResult(train_ids=train, validation_ids=val, test_ids=test, manifest=manifest)