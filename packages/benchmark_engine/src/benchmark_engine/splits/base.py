"""Base types and utilities for the five-way split engine (spec §5.1, bp §4.2).

Invariant: every split returns a ``SplitResult`` with train/val/test id lists and a
``SplitManifest``. Grouping rules take precedence over nominal 80/10/10 — the actual
fractions are reported in the manifest, never silently forced.
"""

from __future__ import annotations

from dataclasses import dataclass

from benchmark_engine.splits.manifest import SplitManifest, build_manifest


@dataclass
class SplitResult:
    """Output of any split strategy.

    Invariants:
    - ``train_ids``, ``validation_ids``, ``test_ids`` are disjoint and cover all input ids.
    - ``manifest`` records the actual achieved fractions (not nominal targets).
    - No id appears in more than one partition.
    """

    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]
    manifest: SplitManifest

    def __post_init__(self) -> None:
        all_ids = set(self.train_ids) | set(self.validation_ids) | set(self.test_ids)
        total = len(self.train_ids) + len(self.validation_ids) + len(self.test_ids)
        if len(all_ids) != total:
            raise ValueError("Split partitions overlap — an id appears in more than one partition")


def _allocate_by_fraction(
    items: list[tuple[str, float]],  # (id, sort_key)
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> tuple[list[str], list[str], list[str]]:
    """Split sorted items into train/val/test by fraction.

    Grouping rules (caller's responsibility) may make exact fractions impossible; this
    function allocates as close as possible and the manifest reports actual fractions.
    """
    n = len(items)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac)) if n > 2 else 0
    train = [i for i, _ in items[:n_train]]
    val = [i for i, _ in items[n_train : n_train + n_val]]
    test = [i for i, _ in items[n_train + n_val :]]
    return train, val, test