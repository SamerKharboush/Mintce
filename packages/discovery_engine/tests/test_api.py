from fastapi.testclient import TestClient

from apps.api.main import app


client = TestClient(app)


def test_health_and_library_contract():
    assert client.get("/health/live").status_code == 200
    response = client.post(
        "/api/v1/libraries",
        json={"name": "EGFR screening", "compound_count": 10000},
    )
    assert response.status_code == 200
    library = response.json()
    assert client.get(f"/api/v1/libraries/{library['id']}").json() == library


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


def test_docking_rejects_mutant_and_affinity_field():
    response = client.post(
        "/api/v1/docking/jobs",
        json={"compound_ids": ["cmp_1"], "pdb_id": "1M17", "target_variant": "L858R"},
    )
    assert response.status_code == 422
