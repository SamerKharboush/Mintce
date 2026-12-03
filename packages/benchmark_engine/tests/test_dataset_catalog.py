"""Tests for the dataset catalog, licence gate and freeze mechanism (ticket 09).

The real datasets are absent and cannot be downloaded in this run, so freeze is proven on
a fixture. Every unknown value stays the literal ``[NEEDS VERIFICATION]``.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from benchmark_engine.datasets.catalog import (
    CATALOG_PATH,
    DatasetEntry,
    freeze_entry,
    load_catalog,
    may_redistribute,
    may_use_internally,
    save_catalog,
)
from trustbioeval.cards import NEEDS_VERIFICATION, validate_dataset_card

FIXTURE = Path(__file__).resolve().parents[3] / "datasets" / "fixtures" / "egfr_synthetic.csv"


def _catalog() -> list[DatasetEntry]:
    return load_catalog(CATALOG_PATH)


class TestCatalogSchema:
    def test_all_six_sources_present(self) -> None:
        entries = _catalog()
        assert [e.key for e in entries] == [
            "egfr_ic50",
            "solubility",
            "herg",
            "clearance",
            "expansionrx",
            "polaris",
        ]

    def test_every_entry_validates_with_existing_card_validator(self) -> None:
        for entry in _catalog():
            assert validate_dataset_card(entry.to_card()) == [], entry.key
            assert entry.validate() == [], entry.key

    def test_ticket09_fields_nonempty_or_placeholder(self) -> None:
        required = (
            "source_url",
            "release",
            "licence",
            "download_timestamp",
            "checksum",
            "data_version",
            "preprocessing_version",
            "intended_use",
        )
        for entry in _catalog():
            for field in required:
                value = getattr(entry, field)
                assert isinstance(value, str) and value.strip(), (entry.key, field)
                assert value != "", (entry.key, field)

    def test_known_values_from_spec_are_recorded(self) -> None:
        by_key = {e.key: e for e in _catalog()}
        assert by_key["egfr_ic50"].release == "37"
        assert by_key["egfr_ic50"].licence == "CC BY-SA 3.0"
        assert "CHEMBL203" in by_key["egfr_ic50"].provenance
        assert "CHEMBL5736995" in by_key["egfr_ic50"].provenance
        assert by_key["solubility"].licence == "CC0"
        assert by_key["expansionrx"].licence == "CC BY 4.0"
        for key in ("herg", "clearance", "polaris"):
            assert by_key[key].licence == NEEDS_VERIFICATION
        for entry in _catalog():
            assert entry.source_url == NEEDS_VERIFICATION, entry.key
            assert entry.checksum == NEEDS_VERIFICATION, entry.key
            assert entry.download_timestamp == NEEDS_VERIFICATION, entry.key
            assert entry.data_version == NEEDS_VERIFICATION, entry.key

    def test_empty_licence_rejected(self, tmp_path: Path) -> None:
        raw = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
        raw[0]["licence"] = ""
        bad = tmp_path / "catalog.yaml"
        bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(ValueError, match="licence"):
            load_catalog(bad)


class TestRedistributionGate:
    def test_unknown_licence_blocks_redistribution(self) -> None:
        by_key = {e.key: e for e in _catalog()}
        for key in ("herg", "clearance", "polaris"):
            assert may_redistribute(by_key[key]) is False, key
        for key in ("egfr_ic50", "solubility", "expansionrx"):
            assert may_redistribute(by_key[key]) is True, key

    def test_unknown_licence_does_not_block_internal_evaluation(self) -> None:
        for entry in _catalog():
            assert may_use_internally(entry) is True
        unresolved = next(e for e in _catalog() if e.licence == NEEDS_VERIFICATION)
        assert may_redistribute(unresolved) is False
        assert may_use_internally(unresolved) is True


class TestFreeze:
    def test_freeze_measures_checksum_and_row_count(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw.csv"
        raw.write_bytes(FIXTURE.read_bytes())
        entry = next(e for e in _catalog() if e.key == "egfr_ic50")
        frozen = freeze_entry(
            entry,
            raw,
            data_version="fixture-v1",
            download_timestamp="2026-11-25T00:00:00Z",
        )
        expected = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        assert frozen.checksum == expected
        assert frozen.row_count == 13
        assert frozen.frozen is True
        assert frozen.data_version == "fixture-v1"
        assert frozen.download_timestamp == "2026-11-25T00:00:00Z"
        # Known licence and unresolved URL are never overwritten by a placeholder.
        assert frozen.licence == "CC BY-SA 3.0"
        assert frozen.source_url == NEEDS_VERIFICATION
        assert frozen.validate() == []

    def test_frozen_entry_round_trips_through_catalog(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw.csv"
        raw.write_bytes(FIXTURE.read_bytes())
        entries = _catalog()
        frozen = freeze_entry(entries[0], raw, data_version="fixture-v1")
        entries[0] = frozen
        path = save_catalog(entries, tmp_path / "catalog.yaml")
        reloaded = load_catalog(path)
        assert reloaded[0] == frozen
        assert reloaded[0].frozen is True

    def test_unfrozen_entry_cannot_claim_frozen_without_measurements(self) -> None:
        entry = next(e for e in _catalog() if e.key == "egfr_ic50")
        bad = replace(entry, frozen=True)
        assert any("measured checksum" in e for e in bad.validate())
