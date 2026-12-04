"""Opt-in 10,000-compound screening load test.

Deliberately deselected by default: it is a process-level performance and integrity check,
not a scientific result. Every input is a deterministically generated synthetic carbon
chain — explicitly labelled as a synthetic load-test input, not a compound library — so the
run measures the pipeline, never a discovery claim.

Run it with:

    .venv\\Scripts\\python.exe -m pytest tests/test_screening_load.py -q
"""

from __future__ import annotations

import time

import pytest

from apps.api.pipeline import run_screening
from apps.api.storage import InMemoryRepository

pytestmark = pytest.mark.load

COMPOUND_COUNT = 10_000


def _synthetic_smiles(count: int) -> list[str]:
    """Deterministic synthetic load-test inputs: para-disubstituted benzene, all distinct."""
    return [
        "C" * (1 + index % 100) + "c1ccc(C" + "C" * (1 + index // 100) + "Cl)cc1"
        for index in range(count)
    ]


def test_ten_thousand_compound_screening_is_lost_nothing_and_always_abstains():
    smiles = _synthetic_smiles(COMPOUND_COUNT)
    store = InMemoryRepository()
    library = store.create_library(
        "synthetic-load-test-10000",
        len(smiles),
        smiles,
        origin=(
            "synthetic load-test input (deterministic carbon chains, not a compound "
            "library and not a discovery claim)"
        ),
    )
    screening_id = "sc_load"
    store.save_screening(
        {
            "screening_id": screening_id,
            "job_id": "job_load",
            "library_id": library["id"],
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "request_fingerprint": "fp_load",
        }
    )
    store.save_job(
        {
            "job_id": "job_load",
            "screening_id": screening_id,
            "state": "QUEUED",
            "checkpoint": {"stages": {}},
            "warnings": [],
            "created_at": "0",
            "updated_at": "0",
            "started_at": None,
            "finished_at": None,
        }
    )

    started = time.perf_counter()
    job = run_screening(screening_id, store, fixture_path="")
    elapsed = time.perf_counter() - started

    # The job is never lost: it reaches a terminal state and reports its own timestamps.
    assert job["state"] in {"COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"}
    assert job["state"] != "FAILED", job["warnings"]
    assert job["finished_at"] is not None
    assert job["started_at"] is not None

    compounds = store.compounds_for_screening(screening_id)
    predictions = store.predictions_for_screening(screening_id)
    dossiers = store.dossiers_for_screening(screening_id)
    assert len(compounds) == COMPOUND_COUNT
    assert len(predictions) == COMPOUND_COUNT
    assert len(dossiers) == COMPOUND_COUNT
    assert store.counts()["jobs"] == 1

    # Every output is traceable, and no output claims more than the run measured.
    for dossier in dossiers.values() if isinstance(dossiers, dict) else dossiers:
        traceability = dossier["traceability"]
        assert len(traceability["model_hash"]) == 64
        assert traceability["timestamp"].endswith(("+00:00", "Z"))
        assert "synthetic fixture" in dossier["training_provenance"]
        assert dossier["experimental_evidence"] is False
        assert dossier["safe"] is False
        assert dossier["promising"] is False
        assert dossier["docking_score"] is None
        assert "uncertainty" in dossier
        assert "abstention" in dossier
        # No ADMET data and no structure evidence exists, so no compound can pass.
        assert dossier["overall_verdict"] != "pass"
        assert dossier["abstention"]["verdict"] in {"predict", "caution", "abstain"}

    # Abstention is first class: every record carries one, including all predictions.
    assert all(record["abstention"]["verdict"] for record in predictions)
    assert len(store.review_queue_for_screening(screening_id)) == COMPOUND_COUNT

    print(f"\n10,000-compound screening wall clock: {elapsed:.1f}s")
    print(f"terminal state: {job['state']}; warnings: {len(job['warnings'])}")