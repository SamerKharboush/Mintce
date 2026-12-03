import json

import pytest

from benchmark_engine.reproduce.mlflow_archive import archive_repro_run


def test_mlflow_archives_repro_artifacts_as_demonstration_only(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "dataset_card.json").write_text(
        json.dumps({"key": "fixture", "curation_version": "1.0.0", "frozen": False}),
        encoding="utf-8",
    )
    for name in (
        "environment.lock",
        "metrics.json",
        "model_cards.json",
        "predictions.parquet",
        "protocol.yaml",
        "split_manifest.json",
    ):
        (artifacts / name).write_text("demonstration artifact", encoding="utf-8")

    database_path = (tmp_path / "mlflow.db").as_posix()
    artifact_uri = (tmp_path / "archive-artifacts").as_uri()
    run_id = archive_repro_run(
        artifacts,
        tracking_uri=f"sqlite:///{database_path}",
        artifact_uri=artifact_uri,
    )
    run = mlflow.get_run(run_id)
    assert run.data.tags["evidence_status"] == "demonstration_only"
    assert run.data.tags["dataset_frozen"] == "false"
    assert run.data.tags["model_weight_artifacts_archived"] == "false"
    assert run.data.tags["traceability_complete"] == "false"
    assert run.data.params["dataset_key"] == "fixture"
    paths = {
        artifact.path
        for artifact in mlflow.artifacts.list_artifacts(
            run_id=run_id, artifact_path="reproducibility_artifacts"
        )
    }
    assert "reproducibility_artifacts/dataset_card.json" in paths
    assert "reproducibility_artifacts/environment.lock" in paths
    assert "archive_manifest.json" in {
        artifact.path for artifact in mlflow.artifacts.list_artifacts(run_id=run_id)
    }


def test_mlflow_archive_refuses_an_incomplete_artifact_set(tmp_path):
    with pytest.raises(ValueError, match="artifact set is incomplete"):
        archive_repro_run(tmp_path)
