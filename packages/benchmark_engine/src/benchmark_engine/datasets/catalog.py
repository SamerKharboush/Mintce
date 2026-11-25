"""Dataset catalog schema, loader, freeze and redistribution gate (ticket 09, spec §3).

Invariant: every field ticket 09 lists is present and validated, and an unknown value is
the literal ``[NEEDS VERIFICATION]`` — a valid, first-class state, never an empty string.
Validation reuses :func:`trustbioeval.cards.validate_dataset_card`; there is no second
card validator. Freezing measures the checksum and row count from the file itself; no
checksum, URL, row count or licence is invented here.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from trustbioeval.cards import NEEDS_VERIFICATION, validate_dataset_card

#: Literal placeholder used for every value the spec does not state.
UNKNOWN = NEEDS_VERIFICATION

CATALOG_PATH = Path(__file__).resolve().parents[5] / "configs" / "datasets" / "catalog.yaml"

_REQUIRED_NONEMPTY = (
    "key",
    "dataset_name",
    "source",
    "source_url",
    "release",
    "licence",
    "download_timestamp",
    "checksum",
    "data_version",
    "preprocessing_version",
    "intended_use",
    "curation_version",
    "standardisation_version",
    "provenance",
    "schema",
    "censored_handling",
    "role",
)


@dataclass(frozen=True)
class DatasetEntry:
    """One catalog entry. All fields required by ticket 09 and spec §3.

    ``frozen`` is False until :func:`freeze_entry` has measured a real file. A frozen entry
    carries a measured checksum, row count and download timestamp; an unfrozen entry carries
    the placeholder for those values.
    """

    key: str
    dataset_name: str
    source: str
    source_url: str
    release: str
    licence: str
    download_timestamp: str
    checksum: str
    data_version: str
    preprocessing_version: str
    intended_use: str
    curation_version: str
    standardisation_version: str
    provenance: str
    schema: str
    censored_handling: str
    role: str
    documented_observations: str = UNKNOWN
    notes: str = ""
    frozen: bool = False
    row_count: int | None = None
    frozen_at: str = ""

    def to_card(self) -> dict[str, Any]:
        """Dataset-card view, validated by the existing card validator."""
        card = asdict(self)
        card["version"] = self.data_version
        return card

    def validate(self) -> list[str]:
        """Validate via the existing card validator plus catalog completeness rules."""
        card = self.to_card()
        errors = validate_dataset_card(card)
        for name in _REQUIRED_NONEMPTY:
            if not isinstance(card.get(name), str) or not card[name].strip():
                errors.append(f"{name}: must be a non-empty string or {UNKNOWN}")
        if self.frozen and (not self.checksum or self.checksum == UNKNOWN or self.row_count is None):
            errors.append("frozen entry requires a measured checksum and row_count")
        return errors


def load_catalog(path: str | Path | None = None) -> list[DatasetEntry]:
    """Load and validate the catalog. Raises on any invalid entry.

    Invariant: a placeholder is accepted; an empty string in a required field is not.
    """
    catalog_path = Path(path) if path is not None else CATALOG_PATH
    with open(catalog_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, list):
        raise ValueError(f"Catalog must be a list of entries: {catalog_path}")
    known = {f.name for f in fields(DatasetEntry)}
    entries: list[DatasetEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"Catalog entry is not a mapping: {item!r}")
        unexpected = set(item) - known
        if unexpected:
            raise ValueError(f"Unknown catalog fields {sorted(unexpected)} in {item.get('key')!r}")
        entry = DatasetEntry(**item)
        errors = entry.validate()
        if errors:
            raise ValueError(f"Invalid catalog entry {entry.key}: {errors}")
        entries.append(entry)
    keys = [e.key for e in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("Catalog contains duplicate dataset keys")
    return entries


def save_catalog(entries: list[DatasetEntry], path: str | Path | None = None) -> Path:
    """Write the catalog. Used after a freeze; not called by the reproducibility gate."""
    out = Path(path) if path is not None else CATALOG_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump([asdict(e) for e in entries], sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    return out


def may_redistribute(entry: DatasetEntry) -> bool:
    """May this dataset be redistributed? Unknown licence says no (spec §3).

    Invariant: returns False for ``[NEEDS VERIFICATION]`` and for an empty licence. A known
    licence still carries its own attribution/share-alike obligations; this gate answers
    only the redistribution question, not "no obligations".
    """
    licence = entry.licence.strip()
    return bool(licence) and licence != UNKNOWN


def may_use_internally(entry: DatasetEntry) -> bool:
    """Unknown licence blocks redistribution, never internal evaluation (spec §3).

    Invariant: always True. Separate from :func:`may_redistribute` so the two decisions
    cannot be conflated at a call site.
    """
    return True


def _measure_raw_file(path: str | Path) -> tuple[str, int]:
    """Measure sha256 and CSV data-row count from the file. No values are assumed."""
    raw = Path(path)
    if not raw.is_file():
        raise FileNotFoundError(raw)
    digest = hashlib.sha256()
    with open(raw, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    with open(raw, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            next(reader)  # header
        except StopIteration as exc:
            raise ValueError(f"Raw CSV has no header: {raw}") from exc
        row_count = sum(1 for _ in reader)
    return digest.hexdigest(), row_count


def freeze_entry(
    entry: DatasetEntry,
    raw_path: str | Path,
    *,
    data_version: str,
    source_url: str | None = None,
    source_release: str | None = None,
    licence: str | None = None,
    download_timestamp: str | None = None,
    now: datetime | None = None,
) -> DatasetEntry:
    """Freeze one entry against a real raw CSV file.

    Invariant: checksum and row count are measured from ``raw_path``; no checksum or row
    count is supplied by the caller. The caller must supply the data version. A known
    licence is never overwritten by a placeholder; a previously unknown licence may be
    resolved by the caller. An unresolved source URL stays a placeholder unless resolved.
    """
    checksum, row_count = _measure_raw_file(raw_path)
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    resolved_url = entry.source_url
    if source_url and source_url.strip() and source_url != UNKNOWN:
        resolved_url = source_url
    resolved_release = entry.release
    if source_release and source_release.strip() and source_release != UNKNOWN:
        resolved_release = source_release
    resolved_licence = entry.licence
    if licence and licence.strip() and licence != UNKNOWN:
        resolved_licence = licence
    return replace(
        entry,
        frozen=True,
        checksum=checksum,
        row_count=row_count,
        data_version=data_version,
        source_url=resolved_url,
        release=resolved_release,
        licence=resolved_licence,
        download_timestamp=download_timestamp or stamp,
        frozen_at=stamp,
    )
