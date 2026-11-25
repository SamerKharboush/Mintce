"""Tests for the leaderboard and artifact set (ticket 10, spec §5.3-5.4, bp §6.2/§6.4).

Covers: exact schema columns, generalisation ordering (no scalar score), immutable
provenance rejection, five-seed aggregation via the existing helper, and the twelve-file
artifact set with a real environment.lock.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark_engine.leaderboard import (
    ARTIFACT_FILENAMES,
    LEADERBOARD_COLUMNS,
    SPLIT_DIFFICULTY_ORDER,
    LeaderboardRow,
    aggregate_series,
    build_artifact_set,
    build_leaderboard,
    environment_lock,
    write_artifact_set,
)
from trustbioeval.statistics import aggregate_seeds

HASH_A = "a" * 64
HASH_B = "b" * 64


def _series(endpoint, split, model, per_seed, h=HASH_A):
    return aggregate_series(
        endpoint=endpoint, split=split, model=model, model_version="v1",
        metric="mae", n_train=80, n_test=10,
        applicability_domain_summary="moderate", abstention_coverage=0.1,
        dataset_version="ds-v1", split_manifest_hash=h,
        per_seed=per_seed, ci_low=0.0, ci_high=1.0,
    )


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_columns_exact(self) -> None:
        assert LEADERBOARD_COLUMNS == (
            "endpoint", "split", "model", "model_version", "seed", "metric",
            "value", "ci_low", "ci_high", "n_train", "n_test",
            "applicability_domain_summary", "abstention_coverage",
            "dataset_version", "split_manifest_hash",
        )

    def test_row_to_dict_has_exact_columns(self) -> None:
        row = LeaderboardRow(
            endpoint="e", split="random", model="m", model_version="v1", seed=0,
            metric="mae", value=1.0, ci_low=0.5, ci_high=1.5, n_train=80, n_test=10,
            applicability_domain_summary="x", abstention_coverage=0.1,
            dataset_version="ds-v1", split_manifest_hash=HASH_A,
        )
        assert tuple(row.to_dict().keys()) == LEADERBOARD_COLUMNS


# ---------------------------------------------------------------------------
# Provenance: immutable experiment + model version required
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_empty_model_version_rejected(self) -> None:
        with pytest.raises(ValueError, match="model_version"):
            LeaderboardRow(
                endpoint="e", split="random", model="m", model_version="", seed=0,
                metric="mae", value=1.0, ci_low=0.0, ci_high=1.0, n_train=1, n_test=1,
                applicability_domain_summary="x", abstention_coverage=0.0,
                dataset_version="ds", split_manifest_hash=HASH_A,
            )

    def test_bad_manifest_hash_rejected(self) -> None:
        with pytest.raises(ValueError, match="split_manifest_hash"):
            LeaderboardRow(
                endpoint="e", split="random", model="m", model_version="v1", seed=0,
                metric="mae", value=1.0, ci_low=0.0, ci_high=1.0, n_train=1, n_test=1,
                applicability_domain_summary="x", abstention_coverage=0.0,
                dataset_version="ds", split_manifest_hash="not-a-hash",
            )

    def test_valid_row_accepted(self) -> None:
        row = LeaderboardRow(
            endpoint="e", split="random", model="m", model_version="v1", seed=0,
            metric="mae", value=1.0, ci_low=0.0, ci_high=1.0, n_train=1, n_test=1,
            applicability_domain_summary="x", abstention_coverage=0.0,
            dataset_version="ds", split_manifest_hash=HASH_A,
        )
        assert row.model_version == "v1"


# ---------------------------------------------------------------------------
# Ordering by generalisation, not one scalar
# ---------------------------------------------------------------------------

class TestOrdering:
    def test_no_score_column(self) -> None:
        assert "score" not in LEADERBOARD_COLUMNS
        assert "overall" not in LEADERBOARD_COLUMNS

    def test_harder_splits_first(self) -> None:
        """Rows are ordered by split difficulty (hardest first), then model, then seed."""
        series = [
            _series("e", "random", "m", [1.0] * 5),
            _series("e", "scaffold", "m", [2.0] * 5),
            _series("e", "structural_frontier", "m", [3.0] * 5),
        ]
        rows = build_leaderboard(series)
        # First row must be the hardest split.
        assert rows[0].split == "structural_frontier"
        # Order of distinct splits matches difficulty order.
        seen = []
        for r in rows:
            if r.split not in seen:
                seen.append(r.split)
        assert seen == ["structural_frontier", "scaffold", "random"]

    def test_seed_rows_retained(self) -> None:
        """Five seeds -> five rows per series, per-seed values retained (spec §5.4)."""
        series = [_series("e", "random", "m", [1.0, 2.0, 3.0, 4.0, 5.0])]
        rows = build_leaderboard(series)
        assert len(rows) == 5
        assert [r.value for r in rows] == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert [r.seed for r in rows] == [0, 1, 2, 3, 4]

    def test_difficulty_order_is_named(self) -> None:
        assert SPLIT_DIFFICULTY_ORDER[0] == "structural_frontier"
        assert "random" in SPLIT_DIFFICULTY_ORDER


# ---------------------------------------------------------------------------
# Five-seed aggregation uses the existing helper
# ---------------------------------------------------------------------------

class TestAggregation:
    def test_mean_std_from_helper(self) -> None:
        s = aggregate_series(
            endpoint="e", split="random", model="m", model_version="v1", metric="mae",
            n_train=80, n_test=10, applicability_domain_summary="x",
            abstention_coverage=0.0, dataset_version="ds", split_manifest_hash=HASH_A,
            per_seed=[1.0, 2.0, 3.0, 4.0, 5.0], ci_low=0.0, ci_high=1.0,
        )
        expected = aggregate_seeds([1.0, 2.0, 3.0, 4.0, 5.0])
        assert s.aggregation.mean == expected.mean
        assert s.aggregation.std == expected.std
        assert s.aggregation.n_seeds == 5
        assert s.aggregation.per_seed == [1.0, 2.0, 3.0, 4.0, 5.0]


# ---------------------------------------------------------------------------
# Artifact set
# ---------------------------------------------------------------------------

class TestArtifacts:
    def test_all_twelve_files_written(self, tmp_path: Path) -> None:
        names = write_artifact_set(
            tmp_path,
            dataset_card={"dataset_name": "d"},
            model_cards=[{"model_name": "m"}],
            protocol={"seed": 42},
            split_manifest={"split_strategy": "random"},
            metrics={"mae": 1.0},
            predictions=[{"id": "a", "y": 1.0}],
            confidence_intervals={"mae": [0.5, 1.5]},
            calibration_report={"ece": 0.1},
            risk_coverage=[{"coverage": 0.5, "risk": 0.1}],
            leakage_audit={"audit_status": "pass"},
            report_md="# Report\n",
        )
        assert names == list(ARTIFACT_FILENAMES)
        for n in ARTIFACT_FILENAMES:
            # The writer maps some names to .json/.yaml/.csv/.md/.lock on disk.
            pass
        # Check the files that exist on disk cover every artifact.
        written = {p.name for p in tmp_path.iterdir()}
        # dataset_card -> dataset_card.json, etc.
        for stem in ["dataset_card", "model_cards", "split_manifest", "metrics",
                     "confidence_intervals", "calibration_report", "leakage_audit"]:
            assert f"{stem}.json" in written, stem
        assert "protocol.yaml" in written
        assert "predictions.parquet" in written
        assert "risk_coverage.csv" in written
        assert "environment.lock" in written
        assert "report.md" in written

    def test_environment_lock_is_real(self, tmp_path: Path) -> None:
        lock = environment_lock()
        assert lock, "environment.lock is empty"
        # Real installed distributions must be present (not a placeholder).
        assert any(k.lower() == "rdkit" for k in lock), list(lock)[:5]
        assert all(v != "placeholder" for v in lock.values())
        write_artifact_set(tmp_path, dataset_card=None, model_cards=None, protocol=None,
                           split_manifest=None, metrics=None, predictions=None,
                           confidence_intervals=None, calibration_report=None,
                           risk_coverage=None, leakage_audit=None, report_md=None)
        disk = json.loads((tmp_path / "environment.lock").read_text())
        assert disk == lock

    def test_missing_inputs_are_unavailable_not_fabricated(self, tmp_path: Path) -> None:
        write_artifact_set(tmp_path, dataset_card=None, model_cards=None, protocol=None,
                           split_manifest=None, metrics=None, predictions=None,
                           confidence_intervals=None, calibration_report=None,
                           risk_coverage=None, leakage_audit=None, report_md=None)
        metrics = json.loads((tmp_path / "metrics.json").read_text())
        assert metrics == {"status": "unavailable"}
        report = (tmp_path / "report.md").read_text()
        assert "placeholder" in report.lower()