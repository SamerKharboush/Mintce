"""Butina cluster split on Morgan fingerprints (spec §5.1, bp §4.2).

Invariant: whole Butina clusters per partition; no cluster spans two partitions. The
Tanimoto cutoff is configurable (start 0.6 per spec). A sensitivity option allows running
at multiple cutoffs.

Uses RDKit's Butina.ClusterData directly — no reimplementation.
"""

from __future__ import annotations

import random

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest
from chemops.fingerprints import MORGAN_BITS, MORGAN_RADIUS

#: Default Tanimoto cutoff from spec §5.1 / bp §4.2.
DEFAULT_CLUSTER_CUTOFF: float = 0.6

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
)


def _butina_clusters(
    mols: list[Chem.Mol], cutoff: float = DEFAULT_CLUSTER_CUTOFF
) -> list[list[int]]:
    """Cluster molecules using Butina at the given Tanimoto distance cutoff.

    Returns list of clusters, each a list of molecule indices.
    Uses RDKit's Butina.ClusterData — the reference implementation (bp §4.2).
    """
    n = len(mols)
    if n == 0:
        return []
    fps = [_MORGAN_GEN.GetFingerprint(m) for m in mols]
    # Butina expects a distance matrix (1 - Tanimoto).
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(1.0 - Chem.DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    clusters = Butina.ClusterData(
        dists, nPts=n, distThresh=cutoff, isDistData=True, reordering=True
    )
    return [list(c) for c in clusters]


def cluster_split(
    compound_ids: list[str],
    mol_map: dict[str, Chem.Mol],
    *,
    seed: int = 42,
    cutoff: float = DEFAULT_CLUSTER_CUTOFF,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    dataset_version: str = "unknown",
    source_release: str = "unknown",
    curation_version: str = "unknown",
    standardisation_version: str = "unknown",
) -> SplitResult:
    """Butina cluster split on Morgan FP.

    Parameters
    ----------
    cutoff : Tanimoto distance cutoff for Butina (default 0.6 per spec).
        Lower = more clusters (finer); higher = fewer clusters (coarser).
    seed : random seed for cluster-to-partition assignment.

    Invariants
    ----------
    * No Butina cluster spans two partitions.
    * **Order invariance.** Clustering is performed on a canonical ordering of the
      compound ids (lexicographic), never on the caller's row order. Butina is a
      leader algorithm and ``reordering=True`` makes its output order-dependent, so
      clustering the caller's order would make the split depend on how the input file
      happened to be sorted -- the same dataset shuffled would yield a different split.
      The leakage audit recomputes clusters in this same canonical order, so the audit
      and the splitter agree by construction rather than by luck.
    """
    # Canonical order: the split must not depend on the caller's row order.
    canonical_ids = sorted(compound_ids)
    mols = [mol_map[cid] for cid in canonical_ids]
    clusters = _butina_clusters(mols, cutoff=cutoff)

    # Shuffle cluster order deterministically.
    rng = random.Random(seed)
    rng.shuffle(clusters)

    n_clusters = len(clusters)
    n_train = max(1, int(n_clusters * train_frac))
    n_val = max(1, int(n_clusters * val_frac)) if n_clusters > 2 else 0

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for idx, cluster in enumerate(clusters):
        ids = [canonical_ids[i] for i in cluster]
        if idx < n_train:
            train.extend(ids)
        elif idx < n_train + n_val:
            val.extend(ids)
        else:
            test.extend(ids)

    manifest = build_manifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy="cluster",
        split_seed=seed,
        algorithm="butina_morgan",
        cutoff=cutoff,
        train_ids=train,
        validation_ids=val,
        test_ids=test,
    )
    return SplitResult(train_ids=train, validation_ids=val, test_ids=test, manifest=manifest)


def cluster_split_sensitivity(
    compound_ids: list[str],
    mol_map: dict[str, Chem.Mol],
    *,
    cutoffs: list[float] | None = None,
    seed: int = 42,
    **kwargs: object,
) -> dict[float, SplitResult]:
    """Run cluster split at multiple cutoffs for sensitivity analysis (bp §4.2).

    Returns dict mapping cutoff -> SplitResult.
    """
    if cutoffs is None:
        cutoffs = [0.4, 0.5, 0.6, 0.7, 0.8]
    results: dict[float, SplitResult] = {}
    for c in cutoffs:
        results[c] = cluster_split(compound_ids, mol_map, seed=seed, cutoff=c, **kwargs)  # type: ignore[arg-type]
    return results