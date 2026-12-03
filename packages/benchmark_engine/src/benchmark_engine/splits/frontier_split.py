"""Structural-frontier split (spec §5.1, brief §4, arXiv:2604.26498).

**This is our interpretation of a published definition, not a port of the authors' code.**
No reference implementation is cited in the preprint. The +87.0% median error inflation
figure reported in the brief is the authors' result on six tasks — it is not a target we
assert or reproduce, and it is not hardcoded anywhere in this codebase.

Definition (from brief §4): a Bemis-Murcko scaffold identifier is only one notion of
chemical unfamiliarity. The structural-frontier split partitions on a **stronger notion of
structural distance from the training set** than scaffold identity.

Our implementation
------------------
1. Compute Morgan fingerprints (radius 2, 2048 bits) for all compounds.
2. **Greedy frontier-growing train set**: start from a deterministic seed compound (the one
   closest to the fingerprint centroid). At each step, add the remaining compound with the
   **highest maximum Tanimoto similarity** to the current train set — i.e. the compound most
   "covered" by (most similar to something already in) train. This absorbs the dense interior
   of chemical space into train first.
3. Continue until train reaches ~80% of compounds.
4. The remaining ~20% are the **frontier** — by construction the compounds least similar to
   (most distant from) the train set.
5. Sort the frontier by minimum Tanimoto distance to train (descending = most distant first).
   The most distant 10% -> test, next 10% -> validation.

**How this differs from scaffold split**: scaffold identity is a binary same/different
partition. The frontier split uses a continuous distance (Tanimoto on Morgan FP) and
explicitly selects the compounds *furthest* from the training distribution. Two compounds
can share a scaffold but be structurally distant (different substituents, different
scaffold decoration); the frontier split captures this, scaffold split does not.

**Configurable distance metric**: the ``distance_metric`` parameter names the notion of
structural distance. Default is ``"tanimoto_morgan"`` (Tanimoto on Morgan FP). This is an
explicit, named, configurable strategy — not a buried heuristic.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
from chemops.fingerprints import MORGAN_BITS, MORGAN_RADIUS
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_BITS
)

#: Named distance strategies. Each maps two fingerprints to a distance in [0, 1].
DISTANCE_STRATEGIES: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {}


def _tanimoto_distance(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """1 - Tanimoto similarity for two bit vectors."""
    intersection = np.logical_and(fp1, fp2).sum()
    union = np.logical_or(fp1, fp2).sum()
    if union == 0:
        return 0.0
    return 1.0 - float(intersection) / float(union)


DISTANCE_STRATEGIES["tanimoto_morgan"] = _tanimoto_distance


def _fingerprints(mols: list[Chem.Mol]) -> list[np.ndarray]:
    return [_MORGAN_GEN.GetFingerprint(m) for m in mols]  # type: ignore[return-value]


def frontier_split(
    compound_ids: list[str],
    mol_map: dict[str, Chem.Mol],
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    distance_metric: str = "tanimoto_morgan",
    dataset_version: str = "unknown",
    source_release: str = "unknown",
    curation_version: str = "unknown",
    standardisation_version: str = "unknown",
) -> SplitResult:
    """Structural-frontier split.

    Grows a train set that maximally covers chemical space, then assigns the most
    structurally distant compounds to test.

    Parameters
    ----------
    distance_metric : named strategy from ``DISTANCE_STRATEGIES``.
        Default ``"tanimoto_morgan"`` (Tanimoto on Morgan FP radius 2, 2048 bits).
    seed : random seed for the initial train compound and tie-breaking.

    Invariant: test compounds are, by construction, the most distant from train under
    the chosen distance metric. The manifest records the metric name and seed.
    """
    if distance_metric not in DISTANCE_STRATEGIES:
        raise ValueError(
            f"Unknown distance metric {distance_metric!r}. "
            f"Available: {list(DISTANCE_STRATEGIES)}"
        )
    dist_fn = DISTANCE_STRATEGIES[distance_metric]

    mols = [mol_map[cid] for cid in compound_ids]
    fps = _fingerprints(mols)
    n = len(compound_ids)
    if n == 0:
        raise ValueError("Cannot split empty compound list")

    # Precompute pairwise distance matrix.
    dist_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_fn(fps[i], fps[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    # Greedy frontier-growing: start with the compound closest to the centroid.
    centroid = np.mean(np.stack(fps), axis=0)
    seed_dists = [dist_fn(fps[i], centroid) for i in range(n)]
    min_seed_dist = min(seed_dists)
    seed_candidates = [i for i in range(n) if seed_dists[i] == min_seed_dist]
    rng = random.Random(seed)
    seed_idx = rng.choice(seed_candidates)

    n_train_target = max(1, int(n * train_frac))
    train_indices = [seed_idx]
    in_train = {seed_idx}

    while len(train_indices) < n_train_target:
        # For each remaining compound, find its minimum distance to the train set.
        remaining = [i for i in range(n) if i not in in_train]
        if not remaining:
            break
        # The compound with the LOWEST minimum distance to train is the most "covered"
        # (most similar to something already in train). Absorb it into train first, so the
        # dense interior of chemical space fills train and the distant frontier is left over.
        min_dists = dist_matrix[remaining][:, list(in_train)].min(axis=1)
        best_idx = remaining[int(np.argmin(min_dists))]
        train_indices.append(best_idx)
        in_train.add(best_idx)

    # Remaining compounds are the frontier.
    frontier = [i for i in range(n) if i not in in_train]
    # Sort by minimum distance to train, DESCENDING = most distant first.
    frontier_min_dists = dist_matrix[frontier][:, list(in_train)].min(axis=1)
    frontier_sorted = [frontier[i] for i in np.argsort(-frontier_min_dists)]

    n_val = max(1, int(len(frontier_sorted) * val_frac / (1.0 - train_frac))) if frontier_sorted else 0
    test_indices = frontier_sorted[: len(frontier_sorted) - n_val] if n_val > 0 else frontier_sorted
    val_indices = frontier_sorted[len(frontier_sorted) - n_val :] if n_val > 0 else []

    train_ids = [compound_ids[i] for i in train_indices]
    val_ids = [compound_ids[i] for i in val_indices]
    test_ids = [compound_ids[i] for i in test_indices]

    manifest = build_manifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy="structural_frontier",
        split_seed=seed,
        algorithm=f"greedy_frontier_{distance_metric}",
        cutoff=None,
        train_ids=train_ids,
        validation_ids=val_ids,
        test_ids=test_ids,
    )
    return SplitResult(train_ids=train_ids, validation_ids=val_ids, test_ids=test_ids, manifest=manifest)