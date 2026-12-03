from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ParetoRanker:
    maximize: tuple[str, ...] = ()
    minimize: tuple[str, ...] = ()

    def rank(self, rows: Iterable[Mapping[str, float]]) -> list[dict[str, float]]:
        """Return only non-dominated rows, with no weighted sum or scientific cutoff."""
        candidates = [dict(row) for row in rows]
        if not candidates:
            return []
        front: list[dict[str, float]] = []
        for candidate in candidates:
            dominated = False
            for other in candidates:
                if other is candidate:
                    continue
                no_worse = all(
                    float(other.get(axis, 0.0)) >= float(candidate.get(axis, 0.0))
                    for axis in self.maximize
                )
                no_worse = no_worse and all(
                    float(other.get(axis, 0.0)) <= float(candidate.get(axis, 0.0))
                    for axis in self.minimize
                )
                strictly_better = any(
                    float(other.get(axis, 0.0)) > float(candidate.get(axis, 0.0))
                    for axis in self.maximize
                )
                strictly_better = strictly_better or any(
                    float(other.get(axis, 0.0)) < float(candidate.get(axis, 0.0))
                    for axis in self.minimize
                )
                if no_worse and strictly_better:
                    dominated = True
                    break
            if not dominated:
                front.append(candidate)
        return front
