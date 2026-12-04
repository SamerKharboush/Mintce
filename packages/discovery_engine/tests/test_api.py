import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import apps.api.main as main_module
from apps.api.main import DossierResponse, TraceabilityTuple, app
from apps.api.storage import InMemoryRepository

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_api_store(monkeypatch):
    monkeypatch.setattr(main_module, "_store", InMemoryRepository())


def test_health_library_screening_and_explicit_unavailable_results():
    assert client.get("/health/live").status_code == 200
    response = client.post(
        "/api/v1/libraries",
        json={"name": "EGFR screening", "compound_count": 10000},
    )
    assert response.status_code == 200
    library = response.json()
    assert client.get(f"/api/v1/libraries/{library['id']}").json() == library

    missing_library = client.post(
        "/api/v1/screenings",
        json={"library_id": "missing-library"},
    )
    assert missing_library.status_code == 404
    screening = client.post(
        "/api/v1/screenings",
        json={"library_id": library["id"]},
    ).json()
    results = client.get(f"/api/v1/screenings/{screening['screening_id']}/results")
    review_queue = client.get(f"/api/v1/screenings/{screening['screening_id']}/review-queue")
    assert results.status_code == 409
    assert review_queue.status_code == 409
    assert "unavailable while job is QUEUED" in results.json()["detail"]


def test_compound_dossier_and_unknown_screenings_are_not_fabricated():
    assert client.get("/api/v1/compounds/cmp_missing").status_code == 404
    assert client.get("/api/v1/compounds/cmp_missing/dossier").status_code == 404
    assert client.get("/api/v1/screenings/missing/results").status_code == 404
    assert client.get("/api/v1/screenings/missing/review-queue").status_code == 404


def test_egfr_label_purity_is_enforced():
    response = client.post(
        "/api/v1/predictions/egfr",
        json={
            "compound_id": "cmp_1",
            "endpoint": "egfr",
            "target_variant": "L858R",
            "assay_type": "biochemical_ic50",
            "smiles": "CCO",
        },
    )
    assert response.status_code == 422


def test_prediction_api_requires_uncertainty_and_abstention_and_does_not_fake_scores():
    response = client.post(
        "/api/v1/predictions/egfr",
        json={
            "compound_id": "cmp_1",
            "endpoint": "egfr",
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "smiles": "CCO",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["training_provenance"].startswith("trained on synthetic fixture")
    assert body["prediction"] is None or isinstance(body["prediction"], float)
    assert set(body["abstention"]) >= {"verdict", "reasons"}

    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictionResponse"]
    assert {"uncertainty", "abstention"}.issubset(set(schema["required"]))


def test_machine_checked_decision_rules_and_score_typing():
    failed = client.post(
        "/api/v1/decisions",
        json={
            "compound_id": "cmp_1",
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "admet": "fail",
            "target": "pass",
            "structure": "pass",
            "docking_score": -9.1,
        },
    )
    assert failed.status_code == 200
    assert failed.json()["overall_verdict"] == "fail"
    assert failed.json()["docking_score"] == -9.1
    assert "binding_affinity" not in failed.json()

    abstaining = client.post(
        "/api/v1/decisions",
        json={
            "compound_id": "cmp_2",
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "admet": "abstain",
            "target": "pass",
            "structure": "pass",
        },
    )
    assert abstaining.status_code == 200
    assert abstaining.json()["overall_verdict"] == "abstain"

    missing_label = client.post(
        "/api/v1/decisions",
        json={
            "compound_id": "cmp_3",
            "target_variant": None,
            "assay_type": "biochemical_ic50",
            "admet": "pass",
            "target": "pass",
            "structure": "pass",
        },
    )
    assert missing_label.status_code == 422

    ambiguous_label = client.post(
        "/api/v1/decisions",
        json={
            "compound_id": "cmp_5",
            "target_variant": "WT",
            "assay_type": "IC50",
            "admet": "pass",
            "target": "pass",
            "structure": "pass",
        },
    )
    assert ambiguous_label.status_code == 422

    unsupported_safety = client.post(
        "/api/v1/decisions",
        json={
            "compound_id": "cmp_4",
            "target_variant": "wild-type",
            "assay_type": "biochemical_ic50",
            "admet": "pass",
            "target": "pass",
            "structure": "pass",
            "safe": True,
            "docking_score": -11.2,
        },
    )
    assert unsupported_safety.status_code == 422


def test_docking_score_is_never_serialized_as_binding_affinity():
    response = client.post(
        "/api/v1/docking/jobs",
        json={"compound_ids": ["cmp_1"], "pdb_id": "1M17", "target_variant": "wild-type"},
    )
    assert response.status_code == 200
    assert response.json()["docking_score"] is None
    assert "binding_affinity" not in response.json()
    assert "binding_affinity" not in client.get("/openapi.json").text


def test_dossiers_require_complete_traceability_and_public_uncertainty_fields():
    schema = client.get("/openapi.json").json()["components"]["schemas"]
    dossier_required = set(schema["DossierResponse"]["required"])
    assert {"traceability", "uncertainty", "abstention"}.issubset(dossier_required)
    trace_required = set(schema["TraceabilityTuple"]["required"])
    assert trace_required == {
        "screening_id",
        "dataset_version",
        "curation_version",
        "split_protocol",
        "model_version",
        "model_hash",
        "protein_structure_version",
        "docking_protocol_version",
        "software_environment",
        "timestamp",
    }

    trace = {
        "screening_id": "screen-1",
        "dataset_version": "fixture-v1",
        "curation_version": "curation-v1",
        "split_protocol": "scaffold-v1",
        "model_version": "model-v1",
        "model_hash": "a" * 64,
        "protein_structure_version": "1M17-v1",
        "docking_protocol_version": "vina-v1",
        "software_environment": "environment.lock",
        "timestamp": "2026-01-01T00:00:00Z",
    }
    assert TraceabilityTuple(**trace).model_hash == "a" * 64
    with pytest.raises(ValidationError, match="pattern"):
        TraceabilityTuple(**{**trace, "model_hash": "not-a-hash"})
    with pytest.raises(ValidationError, match="timezone"):
        TraceabilityTuple(**{**trace, "timestamp": "2026-01-01T00:00:00"})

    with pytest.raises(ValidationError, match="experimental_evidence"):
        DossierResponse(
            compound_id="cmp-1",
            target_variant="wild-type",
            assay_type="biochemical_ic50",
            admet="pass",
            target="pass",
            structure="pass",
            overall_verdict="pass",
            docking_score=-8.0,
            cofolding_score=None,
            uncertainty={"method": "test", "interval": [0.0, 1.0], "coverage": 0.9},
            abstention={"verdict": "predict", "reasons": []},
            applicability_domain={"status": "in", "similarity": 0.8},
            training_provenance="test-only synthetic provenance",
            experimental_evidence=False,
            safe=True,
            promising=False,
            traceability=trace,
        )


def test_model_and_benchmark_endpoints_report_actual_availability():
    models = client.get("/api/v1/models")
    assert models.status_code == 200
    model_records = models.json()["models"]
    assert {record["model"] for record in model_records}
    assert all("available" in record and "reason" in record for record in model_records)

    unavailable_card = client.get("/api/v1/model-cards/chemprop-v2-chemeleon")
    assert unavailable_card.status_code == 404
    assert client.get("/api/v1/model-cards/not-a-model").status_code == 404

    benchmark = client.post(
        "/api/v1/benchmarks",
        json={
            "dataset_key": "fixture",
            "endpoint": "egfr",
            "splits": ["scaffold"],
        },
    )
    assert benchmark.status_code == 200
    benchmark_id = benchmark.json()["benchmark_id"]
    assert client.get(f"/api/v1/benchmarks/{benchmark_id}").status_code == 200
    leaderboard = client.get(f"/api/v1/benchmarks/{benchmark_id}/leaderboard")
    assert leaderboard.status_code == 409


def test_docking_rejects_mutant_and_empty_compounds():
    mutant = client.post(
        "/api/v1/docking/jobs",
        json={"compound_ids": ["cmp_1"], "pdb_id": "1M17", "target_variant": "L858R"},
    )
    assert mutant.status_code == 422
    empty = client.post(
        "/api/v1/docking/jobs",
        json={"compound_ids": [], "pdb_id": "1M17", "target_variant": "wild-type"},
    )
    assert empty.status_code == 422
