"""API persistence and pipeline behaviour (spec §8-§10).

The checks are deliberately small and runnable: they exercise the storage interface, the
idempotent screening submission, a full pipeline run and the honest absences it records.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.pipeline import PRIMARY_RUNG, run_screening
from apps.api.storage import InMemoryRepository, SqlAlchemyRepository, build_repository

SMILES = [
    "CCO",
    "c1ccccc1",
    "not-a-smiles",
    "CC(=O)Oc1ccccc1C(=O)O",
    "clcccc",
    "C[C@H](N)C(=O)O",
    "OCC(O)C(O)C(O)C(O)CO",
]


def _fixture_store() -> InMemoryRepository:
    return InMemoryRepository()


def _submit(store: InMemoryRepository, name: str, smiles: list[str]) -> dict:
    library = store.create_library(name, len(smiles), smiles, "test")
    screening_id = f"sc_{name}"
    store.save_screening(
        {
            "screening_id": screening_id,
            "job_id": f"job_{name}",
            "library_id": library["id"],
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "request_fingerprint": f"fp_{name}",
        }
    )
    store.save_job(
        {
            "job_id": f"job_{name}",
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
    return {"screening_id": screening_id, "library_id": library["id"]}


def test_in_memory_repository_roundtrips_every_entity():
    store = _fixture_store()
    ids = _submit(store, "a", SMILES)
    run_screening(ids["screening_id"], store)
    assert store.get_screening(ids["screening_id"])["library_id"] == ids["library_id"]
    assert store.get_compound("cmp_" + "0" * 0 + "missing") is None
    assert len(store.compounds_for_screening(ids["screening_id"])) >= 1
    assert store.predictions_for_screening(ids["screening_id"])
    assert store.dossiers_for_screening(ids["screening_id"])
    assert store.review_queue_for_screening(ids["screening_id"])
    assert store.get_job("job_a")["state"] in {
        "COMPLETED",
        "COMPLETED_WITH_WARNINGS",
    }
    assert store.counts()["screenings"] == 1


def test_pipeline_reaches_terminal_state_and_keeps_abstention_first_class():
    store = _fixture_store()
    ids = _submit(store, "b", SMILES)
    job = run_screening(ids["screening_id"], store)
    assert job["state"] == "COMPLETED_WITH_WARNINGS"
    stages = job["checkpoint"]["stages"]
    # Docking and pose validation are absent, never simulated.
    assert stages["DOCKING"]["tiers"][0]["status"] == "unavailable"
    assert stages["POSE_VALIDATION"]["redocking_rmsd"] is None
    dossiers = store.dossiers_for_screening(ids["screening_id"])
    assert dossiers
    for dossier in dossiers:
        # Rule 2: no safety or promise claim without experimental evidence.
        assert dossier["safe"] is False
        assert dossier["promising"] is False
        assert dossier["experimental_evidence"] is False
        # Rule 3: docking and co-folding scores are never a binding affinity.
        assert dossier["docking_score"] is None
        assert dossier["cofolding_score"] is None
        # Rule 4: an uncertain prediction abstains, never recommends.
        assert dossier["abstention"]["verdict"] in {"predict", "caution", "abstain"}
        assert "uncertainty" in dossier and "abstention" in dossier
        if dossier["uncertainty"]["coverage"] < 1.0:
            assert dossier["overall_verdict"] != "pass"
        traceability = dossier["traceability"]
        assert len(traceability["model_hash"]) == 64
        assert isinstance(traceability["timestamp"], str)
        assert traceability["timestamp"].endswith(("+00:00", "Z"))
        assert "synthetic fixture" in dossier["training_provenance"]


def test_failed_prediction_abstains_and_never_raises():
    store = _fixture_store()
    ids = _submit(store, "c", ["not-a-smiles"])
    run_screening(ids["screening_id"], store)
    predictions = store.predictions_for_screening(ids["screening_id"])
    assert predictions
    assert predictions[0]["abstention"]["verdict"] == "invalid"
    assert predictions[0]["prediction"] is None


def test_the_primary_rung_realistically_trains_on_the_fixture():
    store = _fixture_store()
    ids = _submit(store, "d", ["CC(=O)Oc1ccccc1C(=O)O"])
    run_screening(ids["screening_id"], store)
    record = store.predictions_for_screening(ids["screening_id"])[0]
    assert record["model"] == PRIMARY_RUNG
    assert PRIMARY_RUNG in record["rung_values"]
    assert isinstance(record["prediction"], float)


def test_sqlalchemy_repository_survives_a_reopen(tmp_path):
    database = tmp_path / "reopen.sqlite3"
    url = f"sqlite:///{database.as_posix()}"
    store = SqlAlchemyRepository(url)
    library = store.create_library("e", len(SMILES), SMILES, "test")
    store.save_screening(
        {
            "screening_id": "sc_e",
            "job_id": "job_e",
            "library_id": library["id"],
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "request_fingerprint": "fp_e",
        }
    )
    store.save_job(
        {
            "job_id": "job_e",
            "screening_id": "sc_e",
            "state": "QUEUED",
            "checkpoint": {"stages": {}},
            "warnings": [],
            "created_at": "0",
            "updated_at": "0",
            "started_at": None,
            "finished_at": None,
        }
    )
    reopened = SqlAlchemyRepository(url)
    assert reopened.get_screening("sc_e")["library_id"] == library["id"]
    run_screening("sc_e", reopened)
    assert reopened.get_job("job_e")["state"] == "COMPLETED_WITH_WARNINGS"
    assert reopened.dossiers_for_screening("sc_e")


def test_idempotent_submission_returns_the_same_screening(tmp_path, monkeypatch):
    import apps.api.main as api

    database = tmp_path / "idempotent.sqlite3"
    store = build_repository(f"sqlite:///{database.as_posix()}")
    monkeypatch.setattr(api, "_store", store)
    library = store.create_library("idem", 1, ["CCO"], "test")
    request = {
        "library_id": library["id"],
        "target_variant": "wild-type",
        "assay_type": "biochemical_ic50",
    }
    with TestClient(app) as client:
        first = client.post("/api/v1/screenings", json=request).json()
        second = client.post("/api/v1/screenings", json=request).json()
    assert first["screening_id"] == second["screening_id"]
    assert store.counts()["screenings"] == 1


def test_dossier_endpoints_require_a_completed_job(monkeypatch):
    import apps.api.main as api

    monkeypatch.setattr(api, "_store", _fixture_store())
    client = TestClient(app)
    library = client.post("/api/v1/libraries", json={"name": "pending", "compound_count": 2}).json()
    screening = client.post("/api/v1/screenings", json={"library_id": library["id"]}).json()
    assert screening["state"] == "QUEUED"
    results = client.get(f"/api/v1/screenings/{screening['screening_id']}/results")
    assert results.status_code == 409
    assert "unavailable while job is QUEUED" in results.json()["detail"]
    assert client.get("/api/v1/screenings/missing/results").status_code == 404


def test_persisted_state_survives_a_restart(tmp_path):
    database = tmp_path / "restart.sqlite3"
    url = f"sqlite:///{database.as_posix()}"
    store = build_repository(url)
    library = store.create_library("restart", 2, ["CCO", "c1ccccc1"], "test")
    store.save_screening(
        {
            "screening_id": "sc_restart",
            "job_id": "job_restart",
            "library_id": library["id"],
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "request_fingerprint": "fp_restart",
        }
    )
    store.save_job(
        {
            "job_id": "job_restart",
            "screening_id": "sc_restart",
            "state": "PREDICTING",
            "checkpoint": {"stages": {"VALIDATING": {"valid": 2, "invalid": 0}}},
            "warnings": [],
            "created_at": "0",
            "updated_at": "0",
            "started_at": None,
            "finished_at": None,
        }
    )
    reopened = build_repository(url)
    job = reopened.get_job("job_restart")
    assert job["state"] == "PREDICTING"
    run_screening("sc_restart", reopened)
    assert reopened.get_job("job_restart")["state"] == "COMPLETED_WITH_WARNINGS"


def test_screening_without_structures_completes_with_a_recorded_absence():
    store = _fixture_store()
    ids = _submit(store, "f", [])
    job = run_screening(ids["screening_id"], store)
    assert job["state"] == "COMPLETED_WITH_WARNINGS"
    assert any("no submitted structures" in warning["reason"] for warning in job["warnings"])


@pytest.mark.parametrize(
    ("endpoint", "smiles"),
    [("solubility", "CCO"), ("herg", "c1ccccc1"), ("clearance", "CCN")],
)
def test_admet_predictions_abstain_without_a_labelled_dataset(endpoint, smiles):
    client = TestClient(app)
    response = client.post(
        "/api/v1/predictions/admet",
        json={"compound_id": "cmp_admet", "endpoint": endpoint, "smiles": smiles},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] is None
    assert body["abstention"]["verdict"] == "abstain"
    assert "no labelled ADMET dataset" in body["abstention"]["reasons"][0]


def test_results_surface_rejected_structures_with_their_reasons(monkeypatch):
    import apps.api.main as api

    store = _fixture_store()
    ids = _submit(store, "surface", ["CCO", "not-a-smiles"])
    run_screening(ids["screening_id"], store)
    monkeypatch.setattr(api, "_store", store)

    with TestClient(app) as client:
        payload = client.get(f"/api/v1/screenings/{ids['screening_id']}/results").json()

    assert len(payload["results"]) == 1
    assert len(payload["rejected"]) == 1
    rejected = payload["rejected"][0]
    assert rejected["verdict"] == "invalid"
    assert rejected["original_smiles"] == "not-a-smiles"
    assert rejected["reason"]
    assert rejected["position"] == 1


def test_abstained_point_estimate_is_withheld_on_every_surface(monkeypatch):
    import apps.api.main as api

    store = _fixture_store()
    ids = _submit(store, "withheld", ["CCO"])
    run_screening(ids["screening_id"], store)
    monkeypatch.setattr(api, "_store", store)

    with TestClient(app) as client:
        prediction = client.post(
            "/api/v1/predictions/egfr",
            json={
                "compound_id": "cmp_withheld",
                "endpoint": "egfr",
                "target_variant": "wild-type",
                "assay_type": "biochemical_ic50",
                "smiles": "CCO",
            },
        ).json()
        results = client.get(f"/api/v1/screenings/{ids['screening_id']}/results").json()
        review = client.get(f"/api/v1/screenings/{ids['screening_id']}/review-queue").json()

    assert prediction["abstention"]["verdict"] == "abstain"
    assert prediction["abstention"]["reasons"]
    assert prediction["prediction"] is None
    assert prediction["uncertainty"]["method"] == "weighted_conformal"

    dossier = results["results"][0]
    assert dossier["abstention"] == prediction["abstention"]
    assert dossier["prediction"] is None
    assert dossier["uncertainty"] == prediction["uncertainty"]
    assert review["candidates"][0]["prediction"] is None
