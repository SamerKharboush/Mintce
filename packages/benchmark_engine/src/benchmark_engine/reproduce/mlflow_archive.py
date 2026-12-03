"""Archive completed reproducibility artifacts in a local or configured MLflow store."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REQUIRED_ARTIFACTS = {
    "dataset_card.json",
    "environment.lock",
    "metrics.json",
    "model_cards.json",
    "predictions.parquet",
    "protocol.yaml",
    "split_manifest.json",
}


def archive_repro_run(
    artifact_dir: str | Path,
    *,
    tracking_uri: str | None = None,
    artifact_uri: str | None = None,
) -> str:
    """Log the measured artifact set as a clearly labelled synthetic demonstration run."""
    root = Path(artifact_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"reproducibility artifact directory does not exist: {root}")
    missing = sorted(name for name in REQUIRED_ARTIFACTS if not (root / name).is_file())
    if missing:
        raise ValueError(f"reproducibility artifact set is incomplete: {missing}")

    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "MLflow archiving requires the benchmark-engine 'archive' optional dependency"
        ) from exc

    dataset_card = json.loads((root / "dataset_card.json").read_text(encoding="utf-8"))
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri is None:
        database_path = Path("mlflow.db").resolve().as_posix()
        uri = f"sqlite:///{database_path}"
    mlflow.set_tracking_uri(uri)
    experiment_name = "AI Discovery Reproducibility"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        location = artifact_uri or Path("mlartifacts").resolve().as_uri()
        experiment_id = mlflow.create_experiment(
            experiment_name,
            artifact_location=location,
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)

    with mlflow.start_run(run_name="synthetic-fixture-reproduction") as run:
        mlflow.set_tags(
            {
                "evidence_status": "demonstration_only",
                "dataset_frozen": str(bool(dataset_card.get("frozen", False))).lower(),
                "model_weight_artifacts_archived": "false",
                "traceability_complete": "false",
            }
        )
        mlflow.log_params(
            {
                "dataset_key": str(dataset_card.get("key", "unavailable")),
                "dataset_card_version": str(dataset_card.get("curation_version", "unavailable")),
                "artifact_count": sum(path.is_file() for path in root.iterdir()),
            }
        )
        mlflow.log_dict(
            {
                "archive_scope": "synthetic_fixture_reproducibility",
                "evidence_status": "demonstration_only",
                "dataset_frozen": bool(dataset_card.get("frozen", False)),
                "model_weight_artifacts_archived": False,
                "full_campaign_traceability_present": False,
                "limitations": [
                    "This archive is a reproducibility benchmark, not a screening campaign.",
                    "No 10,000-compound experimental library or model weights were archived.",
                ],
            },
            "archive_manifest.json",
        )
        mlflow.log_artifacts(str(root), artifact_path="reproducibility_artifacts")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts/repro/run/artifacts"),
    )
    parser.add_argument("--tracking-uri")
    parser.add_argument("--artifact-uri")
    args = parser.parse_args()
    run_id = archive_repro_run(
        args.artifact_dir,
        tracking_uri=args.tracking_uri,
        artifact_uri=args.artifact_uri,
    )
    print(f"MLflow archive run: {run_id}")


if __name__ == "__main__":
    main()
