"""Tests for the Phase 1 reproducibility gate (ticket 11).

A passing fixture rebuilds from frozen config and matches the committed baseline. Failing
fixtures perturb the config (seed, environment pin) and assert the gate FAILS — a gate
that cannot fail is not a gate.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmark_engine.reproduce.gate import (
    SPLITS,
    load_params,
    run_all_stages,
    verify_gate,
)
from benchmark_engine.splits import build_manifest

REPO = Path(__file__).resolve().parents[3]
COMMITTED = REPO / "artifacts" / "repro" / "committed"


def _prepare_root(tmp_path: Path, overrides: dict[str, Any] | None = None) -> Path:
    """Copy frozen config, fixture and committed baseline into a scratch root."""
    params = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))
    if overrides:
        params.update(overrides)
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    fixture = tmp_path / "datasets" / "fixtures"
    fixture.mkdir(parents=True)
    shutil.copy2(REPO / "datasets" / "fixtures" / "egfr_synthetic.csv", fixture)
    shutil.copytree(COMMITTED, tmp_path / "artifacts" / "repro" / "committed")
    return tmp_path


def _run(tmp_path: Path) -> tuple[dict[str, Any], Path, Any]:
    params = load_params(tmp_path)
    out = tmp_path / "artifacts" / "repro" / "run"
    stages = run_all_stages(tmp_path, params, out)
    return params, out, (stages, verify_gate(tmp_path, params, out, tmp_path / "artifacts" / "repro" / "committed"))


class TestManifestCanonicalisation:
    def test_canonical_payload_excludes_created_at(self) -> None:
        manifest = build_manifest(
            dataset_version="ds",
            source_release="r",
            curation_version="1",
            standardisation_version="1",
            split_strategy="random",
            split_seed=42,
            algorithm="parent_grouped_random",
            cutoff=None,
            train_ids=["a", "b"],
            validation_ids=["c"],
            test_ids=["d"],
        )
        canonical = manifest.canonical_json()
        assert "created_at" not in canonical
        assert manifest.manifest_hash() == replace(manifest, created_at="another-time").manifest_hash()
        changed = replace(manifest, split_seed=43)
        assert changed.manifest_hash() != manifest.manifest_hash()

    def test_full_manifest_keeps_timestamp_outside_comparison(self) -> None:
        manifest = build_manifest(
            dataset_version="ds",
            source_release="r",
            curation_version="1",
            standardisation_version="1",
            split_strategy="random",
            split_seed=42,
            algorithm="parent_grouped_random",
            cutoff=None,
            train_ids=["a"],
            validation_ids=["b"],
            test_ids=["c"],
        )
        assert "created_at" in json.loads(manifest.to_json())
        assert "created_at" not in json.loads(manifest.canonical_json())


class TestGateCanPass:
    def test_frozen_config_rebuild_matches_baseline(self, tmp_path: Path) -> None:
        root = _prepare_root(tmp_path)
        params, out, (stages, result) = _run(root)
        assert stages == ["curation", "splits", "audit", "probe", "leaderboard", "artifacts"]
        assert result.failures == []
        assert result.passed is True
        hashes = json.loads((out / "manifest_hashes.json").read_text(encoding="utf-8"))
        baseline = json.loads((COMMITTED / "manifest_hashes.json").read_text(encoding="utf-8"))
        assert hashes == baseline
        assert set(hashes) == set(SPLITS)

    def test_two_rebuilds_have_identical_canonical_bytes_and_hashes(self, tmp_path: Path) -> None:
        root = _prepare_root(tmp_path)
        params = load_params(root)
        out = root / "artifacts" / "repro" / "run"
        run_all_stages(root, params, out)
        first = {s: (out / "canonical" / f"{s}.json").read_bytes() for s in SPLITS}
        first_hashes = json.loads((out / "manifest_hashes.json").read_text(encoding="utf-8"))
        run_all_stages(root, params, out)
        second = {s: (out / "canonical" / f"{s}.json").read_bytes() for s in SPLITS}
        second_hashes = json.loads((out / "manifest_hashes.json").read_text(encoding="utf-8"))
        assert first == second
        assert first_hashes == second_hashes
        assert verify_gate(root, params, out, root / "artifacts" / "repro" / "committed").passed

    def test_end_to_end_fixture_writes_every_artifact(self, tmp_path: Path) -> None:
        root = _prepare_root(tmp_path)
        _, out, (stages, result) = _run(root)
        assert len(stages) == 6
        assert result.passed is True
        actual = json.loads((out / "artifact_files.json").read_text(encoding="utf-8"))["actual"]
        assert len(actual) == 12
        assert "environment.lock" in actual
        assert (root / "environment.lock").is_file()
        rows = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
        assert len(rows) == 25  # five splits x five seeds, one measured row per seed
        audits = json.loads((out / "leakage_audit.json").read_text(encoding="utf-8"))["splits"]
        assert all(a["audit_status"] == "pass" for a in audits.values())
        assert all(all(v == 0 for v in a["overlap_counts"].values()) for a in audits.values())
        probes = json.loads((out / "probe.json").read_text(encoding="utf-8"))
        assert all(math.isfinite(v["fold"]["lookup_error"]) for v in probes.values())


class TestGateCanFail:
    def test_perturbed_config_changes_manifest_hash_and_fails(self, tmp_path: Path) -> None:
        """A changed split seed MUST change the manifest hash and fail the gate."""
        root = _prepare_root(tmp_path, overrides={"split_seed": 43})
        _, out, (_, result) = _run(root)
        rebuilt = json.loads((out / "manifest_hashes.json").read_text(encoding="utf-8"))
        baseline = json.loads((COMMITTED / "manifest_hashes.json").read_text(encoding="utf-8"))
        assert rebuilt["random"] != baseline["random"]
        assert result.passed is False
        assert "manifest_hashes_match" in result.failures
        assert "canonical_manifest_bytes_match" in result.failures

    def test_wrong_environment_pin_fails(self, tmp_path: Path) -> None:
        """The pinned RDKit version is a determinism input, not decoration."""
        root = _prepare_root(tmp_path)
        params, out, (_, baseline_result) = _run(root)
        assert baseline_result.passed is True
        bad_params = dict(params, rdkit_version="0.0.0")
        bad = verify_gate(root, bad_params, out, root / "artifacts" / "repro" / "committed")
        assert bad.passed is False
        assert "config_rdkit_matches_environment" in bad.failures

    def test_tampered_baseline_fails(self, tmp_path: Path) -> None:
        root = _prepare_root(tmp_path)
        params, out, (_, baseline_result) = _run(root)
        assert baseline_result.passed is True
        target = root / "artifacts" / "repro" / "committed" / "canonical" / "random.json"
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        bad = verify_gate(root, params, out, root / "artifacts" / "repro" / "committed")
        assert bad.passed is False
        assert "canonical_manifest_bytes_match" in bad.failures
