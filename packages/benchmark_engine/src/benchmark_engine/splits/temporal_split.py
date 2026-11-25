"""Temporal / publication-year split (spec §5.1, bp §4.2).

Invariant: no future observation in train. When only publication year is available, the
result is labelled a retrospective publication-time split — never a prospective experiment.

The caller supplies a ``year_map`` (compound_id -> year). Compounds are sorted by year,
then allocated to train/val/test by fraction.
"""

from __future__ import annotations

from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import build_manifest


def temporal_split(
    compound_ids: list[str],
    year_map: dict[str, int],
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    dataset_version: str = "unknown",
    source_release: str = "unknown",
    curation_version: str = "unknown",
    standardisation_version: str = "unknown",
) -> SplitResult:
    """Temporal split by publication year (retrospective).

    Compounds are sorted by year ascending. Earliest 80% -> train, next 10% -> val,
    latest 10% -> test. Ties within the same year are broken by compound id (ascending)
    for determinism.

    Invariant: max(train years) <= min(test years). No future observation in train.
    """
    # Sort by (year, compound_id) for deterministic tie-breaking.
    sorted_ids = sorted(compound_ids, key=lambda cid: (year_map[cid], cid))

    n = len(sorted_ids)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac)) if n > 2 else 0

    train = sorted_ids[:n_train]
    val = sorted_ids[n_train : n_train + n_val]
    test = sorted_ids[n_train + n_val :]

    manifest = build_manifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy="temporal",
        split_seed=seed,
        algorithm="publication_year_retrospective",
        cutoff=None,
        train_ids=train,
        validation_ids=val,
        test_ids=test,
    )
    return SplitResult(train_ids=train, validation_ids=val, test_ids=test, manifest=manifest)