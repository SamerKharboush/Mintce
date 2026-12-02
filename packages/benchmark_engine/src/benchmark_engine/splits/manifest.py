"""Split manifest — reproducible record of every split (spec §5.1, bp §4.3).

Invariant: same config + same seed => byte-identical serialised manifest. The manifest is
the reproducibility contract; if two runs produce different manifests, the split is broken.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _hash_ids(ids: list[str]) -> str:
    """SHA-256 of newline-joined sorted ids. Order-independent, deterministic."""
    joined = "\n".join(sorted(ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass
class SplitManifest:
    """Immutable record of one split run.

    Fields match bp §4.3 and ticket 05 exactly. ``created_at`` is the only non-deterministic
    field; the determinism test excludes it.
    """

    dataset_version: str
    source_release: str
    curation_version: str
    standardisation_version: str
    split_strategy: str
    split_seed: int
    algorithm: str
    cutoff: float | None
    train_ids_hash: str
    validation_ids_hash: str
    test_ids_hash: str
    n_train: int
    n_validation: int
    n_test: int
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "source_release": self.source_release,
            "curation_version": self.curation_version,
            "standardisation_version": self.standardisation_version,
            "split_strategy": self.split_strategy,
            "split_seed": self.split_seed,
            "algorithm": self.algorithm,
            "cutoff": self.cutoff,
            "train_ids_hash": self.train_ids_hash,
            "validation_ids_hash": self.validation_ids_hash,
            "test_ids_hash": self.test_ids_hash,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
            "test_fraction": self.test_fraction,
            "created_at": self.created_at,
        }

    def to_json(self) -> str:
        """Serialise to JSON. Two manifests with same config+seed produce identical output
        (except ``created_at``). Strict JSON: no ``NaN`` token can be emitted."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    def deterministic_dict(self) -> dict[str, Any]:
        """Dict excluding ``created_at`` — for the determinism test."""
        d = self.to_dict()
        del d["created_at"]
        return d

    def canonical_json(self) -> str:
        """Canonical serialisation of the compared payload (ticket 11).

        Invariant: includes every config field, id hash and achieved fraction; excludes
        ``created_at``, the wall-clock timestamp. ``created_at`` stays in ``to_json()``
        as provenance, outside the compared payload. Same config + same ids => identical
        bytes here, which is what the reproducibility gate compares.
        """
        return json.dumps(self.deterministic_dict(), indent=2, sort_keys=True, allow_nan=False)

    def manifest_hash(self) -> str:
        """SHA-256 over :meth:`canonical_json` (ticket 11).

        Invariant: stable across rebuilds, changes when any compared field changes, and
        never changes because of ``created_at``. This is the value referenced by every
        leaderboard row's ``split_manifest_hash``.
        """
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def build_manifest(
    *,
    dataset_version: str,
    source_release: str,
    curation_version: str,
    standardisation_version: str,
    split_strategy: str,
    split_seed: int,
    algorithm: str,
    cutoff: float | None,
    train_ids: list[str],
    validation_ids: list[str],
    test_ids: list[str],
) -> SplitManifest:
    """Construct a manifest from split output. Computes id hashes and fractions."""
    n = len(train_ids) + len(validation_ids) + len(test_ids)
    return SplitManifest(
        dataset_version=dataset_version,
        source_release=source_release,
        curation_version=curation_version,
        standardisation_version=standardisation_version,
        split_strategy=split_strategy,
        split_seed=split_seed,
        algorithm=algorithm,
        cutoff=cutoff,
        train_ids_hash=_hash_ids(train_ids),
        validation_ids_hash=_hash_ids(validation_ids),
        test_ids_hash=_hash_ids(test_ids),
        n_train=len(train_ids),
        n_validation=len(validation_ids),
        n_test=len(test_ids),
        train_fraction=len(train_ids) / n if n else 0.0,
        validation_fraction=len(validation_ids) / n if n else 0.0,
        test_fraction=len(test_ids) / n if n else 0.0,
    )