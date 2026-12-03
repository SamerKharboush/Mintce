"""Benchmark-run artifact set (ticket 10, bp §6.4).

The artifact set is a fixed list of file names plus a writer that produces them:

    dataset_card, model_cards, protocol.yaml, split_manifest, metrics.json,
    predictions.parquet, confidence_intervals.json, calibration_report,
    risk_coverage.csv, leakage_audit.json, environment.lock, report.md

``environment.lock`` captures *real* installed versions via :mod:`importlib.metadata`
(the ``pip freeze`` equivalent), not a placeholder. It is a determinism input (spec §3.7
invariant 6), so an empty or stubbed lock would be a silent reproducibility hole.

The writer is deliberately dumb: it serialises dicts/lists the caller supplies. It does not
invent metrics or fabricate a calibration report. Missing inputs are written as an explicit
``null``/``"unavailable"`` marker, never as a plausible-looking number.
"""

from __future__ import annotations

import importlib.metadata as md
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

#: The artifact file names, in ticket 10 order.
ARTIFACT_FILENAMES: tuple[str, ...] = (
    "dataset_card",
    "model_cards",
    "protocol.yaml",
    "split_manifest",
    "metrics.json",
    "predictions.parquet",
    "confidence_intervals.json",
    "calibration_report",
    "risk_coverage.csv",
    "leakage_audit.json",
    "environment.lock",
    "report.md",
)

#: Marker for an input the caller did not supply. Never a fabricated value.
UNAVAILABLE = "unavailable"


def environment_lock() -> dict[str, str]:
    """Real installed versions of every distribution in this environment.

    Invariant: values come from ``importlib.metadata.version`` -- the same source ``pip
    freeze`` uses. A distribution that cannot be read is recorded as ``UNAVAILABLE`` rather
    than omitted, so the lock is complete and honest.
    """
    lock: dict[str, str] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        try:
            lock[name] = dist.version
        except md.PackageNotFoundError:
            lock[name] = UNAVAILABLE
    return dict(sorted(lock.items()))


@dataclass
class ArtifactInputs:
    """Everything the writer needs. Any field may be ``None`` -> written as unavailable."""

    dataset_card: dict[str, Any] | None
    model_cards: list[dict[str, Any]] | None
    protocol: dict[str, Any] | None
    split_manifest: dict[str, Any] | None
    metrics: dict[str, Any] | None
    predictions: Any | None  # list of dicts (rows) or a path
    confidence_intervals: dict[str, Any] | None
    calibration_report: dict[str, Any] | None
    risk_coverage: Any | None  # list of dicts (rows)
    leakage_audit: dict[str, Any] | None
    report_md: str | None


def _write_json(path: Path, obj: Any) -> None:
    # Strict JSON: no NaN/Infinity tokens in any artifact.
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )


def _dataframe(rows: Any | None) -> pd.DataFrame:
    if rows is None:
        return pd.DataFrame([{"status": UNAVAILABLE}])
    if isinstance(rows, (str, Path)):
        source = Path(rows)
        if source.suffix.lower() == ".csv":
            return pd.read_csv(source)
        if source.suffix.lower() == ".parquet":
            return pd.read_parquet(source)
    if isinstance(rows, pd.DataFrame):
        return rows.copy()
    if isinstance(rows, list):
        return pd.DataFrame(rows)
    raise TypeError("tabular artifact input must be a DataFrame, row list, path, or None")


def build_artifact_set(out_dir: str | Path, inputs: ArtifactInputs) -> list[str]:
    """Write every artifact file into ``out_dir`` and return the names written.

    Invariant: all twelve names in ``ARTIFACT_FILENAMES`` are produced. An input that is
    ``None`` becomes an explicit unavailable marker, never a fabricated value.
    ``environment.lock`` always contains real installed versions.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_json(out / "dataset_card.json", inputs.dataset_card or {"status": UNAVAILABLE})
    _write_json(out / "model_cards.json", inputs.model_cards or [{"status": UNAVAILABLE}])
    (out / "protocol.yaml").write_text(
        json.dumps(inputs.protocol or {"status": UNAVAILABLE}, indent=2, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )
    _write_json(out / "split_manifest.json", inputs.split_manifest or {"status": UNAVAILABLE})
    _write_json(out / "metrics.json", inputs.metrics or {"status": UNAVAILABLE})
    _dataframe(inputs.predictions).to_parquet(
        out / "predictions.parquet",
        index=False,
        engine="pyarrow",
    )
    _write_json(
        out / "confidence_intervals.json",
        inputs.confidence_intervals or {"status": UNAVAILABLE},
    )
    _write_json(
        out / "calibration_report.json", inputs.calibration_report or {"status": UNAVAILABLE}
    )
    _dataframe(inputs.risk_coverage).to_csv(
        out / "risk_coverage.csv",
        index=False,
    )
    _write_json(out / "leakage_audit.json", inputs.leakage_audit or {"status": UNAVAILABLE})
    _write_json(out / "environment.lock", environment_lock())
    (out / "report.md").write_text(
        inputs.report_md
        if inputs.report_md is not None
        else f"# Benchmark report\n\n{REPORT_PLACEHOLDER}\n",
        encoding="utf-8",
        newline="\n",
    )
    return list(ARTIFACT_FILENAMES)


def _rows_or_unavailable(value: Any) -> Any:
    return value if value is not None else [{"status": UNAVAILABLE}]


REPORT_PLACEHOLDER = (
    "No narrative report was supplied. This placeholder is deliberate: the writer does not "
    "fabricate findings. Populate report_md from the real run."
)


def write_artifact_set(out_dir: str | Path, **kwargs: Any) -> list[str]:
    """Convenience wrapper: build :class:`ArtifactInputs` from keyword arguments."""
    return build_artifact_set(out_dir, ArtifactInputs(**kwargs))
