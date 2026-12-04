"""Synchronous screening pipeline (spec §6.3, §7-§10).

Pure of FastAPI: it takes a screening id and a :class:`~apps.api.storage.Repository` and
drives :class:`~discovery_engine.state.JobStateMachine` through every stage. Existing
components do the chemistry, fitting, conformal calibration, domain check, predicates and
ranking; this module only wires them and records measured absences.

Nothing here produces a scientific result. The only labelled table is the synthetic
fixture, so every served EGFR model is labelled a wiring demonstration in its stored record
and API response. ADMET axes and every structure tier have no data or tool here, so they
abstain with the reason recorded.
"""

from __future__ import annotations

import csv
import hashlib
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from benchmark_engine.datasets.catalog import load_catalog
from benchmark_engine.datasets.curation import load_egfr_csv
from benchmark_engine.models import fit_preprocessing, select_columns
from benchmark_engine.models.ladder import MODEL_LADDER, RUNGS, ModelLadder
from benchmark_engine.models.status import availability_for
from benchmark_engine.splits import random_split
from chemops.descriptors import DESCRIPTOR_SCOPE_CURATED
from chemops.fingerprints import fingerprint_matrix
from chemops.smiles import parse_smiles
from chemops.standardize import STANDARDISATION_VERSION, StandardisationPolicy, standardise
from discovery_engine.cascade import (
    CascadeConfig,
    CascadeTierTelemetry,
    summarize_cascade_telemetry,
)
from discovery_engine.predicates import CompoundEvidence, evaluate_compound_evidence
from discovery_engine.ranking import ParetoRanker
from discovery_engine.state import JobState, JobStateMachine
from discovery_engine.structure import StructureRecord, probe_structure_readiness
from rdkit import Chem
from trustbioeval.abstention.policy import AbstentionDecision, regression_decision
from trustbioeval.applicability.domain import ApplicabilityDomain, DomainThresholds
from trustbioeval.calibration.job import CalibrationSet, ValidationSet, calibrate_thresholds
from trustbioeval.conformal.weighted import WeightedConformal, kmm_weights

from apps.api.storage import Repository

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = REPO_ROOT / "datasets" / "fixtures" / "egfr_synthetic.csv"

#: Spec §4.1 ranks 0-3: the only rungs with a runtime in this environment.
AVAILABLE_RUNGS = ("mean-majority", "ridge", "rf-morgan", "lightgbm-rdkit")
#: Spec §4.1 rank 1 is the regression baseline used as the served EGFR value; the other
#: available rungs contribute real ensemble disagreement, never a substitute representation.
PRIMARY_RUNG = "ridge"
FIT_SEED = 42
TRAIN_FRAC = 0.5
CALIBRATION_FRAC = 0.25
VALIDATION_FRAC = 0.25

SYNTHETIC_TRAINING = (
    "trained on synthetic fixture datasets/fixtures/egfr_synthetic.csv; "
    "wiring demonstration, not a validated scientific result"
)
ABSENT_ADMET_TRAINING = (
    "absent: no labelled dataset for solubility, hERG or clearance is available; no ADMET "
    "model was trained and no ADMET value is imputed"
)
ABSENT_DOCKING_PROTOCOL = "absent: no docking protocol is registered in this environment"
ABSENT_MODEL_VERSION = "absent: no model was trained for this endpoint"
ABSENT_DATASET_VERSION = "absent: no dataset was loaded for this endpoint"
ABSENT_CURATION_VERSION = "absent: no curation version was measured"
ABSENT_SPLIT_PROTOCOL = "absent: no split was produced"
NO_ADMET_DATA = (
    "no labelled ADMET dataset (solubility/hERG/clearance) in this environment; the ADMET "
    "axis cannot be assessed and no favourable model score can override it"
)

STAGE_STATES = (
    JobState.VALIDATING,
    JobState.STANDARDIZING,
    JobState.PREDICTING,
    JobState.EVALUATING_RELIABILITY,
    JobState.SELECTING_DOCKING_CANDIDATES,
    JobState.DOCKING,
    JobState.POSE_VALIDATION,
    JobState.RANKING,
)
TERMINAL_STATES = {
    JobState.COMPLETED,
    JobState.COMPLETED_WITH_WARNINGS,
    JobState.FAILED,
    JobState.CANCELLED,
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _absence_hash(reason: str) -> str:
    """A real hash of the recorded absence, never a placeholder hex string."""
    return _digest(f"absent:{reason}")


def software_environment() -> str:
    """Measured runtime versions; part of the standardisation identity (spec §3.7.6)."""
    parts = [f"python={platform.python_version()}"]
    for package in ("rdkit", "scikit-learn", "lightgbm", "sqlalchemy"):
        try:
            parts.append(f"{package}={version(package)}")
        except PackageNotFoundError:
            parts.append(f"{package}=absent")
    return ";".join(parts)


@dataclass(frozen=True)
class ReliabilityContext:
    """Fixture-derived models, calibration outputs and measured absences."""

    dataset_version: str
    curation_version: str
    split_protocol: str
    model_version: str
    model_hash: str
    fixture_sha256: str | None
    train_mols: tuple[Chem.Mol, ...]
    train_block: np.ndarray
    n_descriptors: int
    train_fingerprints: np.ndarray
    available_rungs: tuple[str, ...]
    unavailable_rungs: tuple[tuple[str, str], ...]
    models: dict[str, Any]
    representations: dict[str, str]
    calibration_scores: np.ndarray | None
    conformal: WeightedConformal | None
    thresholds: Any | None
    domain: ApplicabilityDomain | None
    warnings: tuple[str, ...]


def _empty_context(reasons: tuple[str, ...]) -> ReliabilityContext:
    absent = "; ".join(reasons) if reasons else "no calibration context was produced"
    return ReliabilityContext(
        dataset_version=ABSENT_DATASET_VERSION,
        curation_version=ABSENT_CURATION_VERSION,
        split_protocol=ABSENT_SPLIT_PROTOCOL,
        model_version=ABSENT_MODEL_VERSION,
        model_hash=_absence_hash(absent),
        fixture_sha256=None,
        train_mols=(),
        train_block=np.empty((0, 0)),
        n_descriptors=0,
        train_fingerprints=np.empty((0, 0), dtype=np.uint8),
        available_rungs=(),
        unavailable_rungs=tuple(
            (model, availability_for(model, endpoint="egfr", split="(pipeline)").reason)
            for model in MODEL_LADDER
        ),
        models={},
        representations={},
        calibration_scores=None,
        conformal=None,
        thresholds=None,
        domain=None,
        warnings=reasons,
    )


def _fixture_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _curation_version() -> str:
    for entry in load_catalog():
        if entry.key == "egfr_ic50":
            return entry.curation_version
    return ABSENT_CURATION_VERSION


@lru_cache(maxsize=4)
def reliability_context(fixture_path: str = "") -> ReliabilityContext:
    """Fit the available rungs and run the real calibration job on the synthetic fixture."""
    path = Path(fixture_path) if fixture_path else FIXTURE_PATH
    if not path.is_file():
        return _empty_context(
            (f"fixture unavailable: {path} is not present; no model was trained or calibrated",)
        )
    try:
        sha = _fixture_sha256(path)
        labels = {label.activity_id: label for label in load_egfr_csv(path)}
        ids: list[str] = []
        values: list[float] = []
        mols: dict[str, Chem.Mol] = {}
        parents: dict[str, str] = {}
        years: dict[str, int] = {}
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                label = labels.get(row["activity_id"])
                if label is None or not label.primary_eligible or label.pic50 is None:
                    continue
                record = standardise(row["smiles"], StandardisationPolicy())
                cid = row["activity_id"]
                ids.append(cid)
                values.append(float(label.pic50))
                mols[cid] = Chem.MolFromSmiles(record.canonical_smiles)
                parents[cid] = record.canonical_smiles
                years[cid] = int(row["document_year"])
        if len(ids) < 6:
            raise ValueError(
                f"fixture has only {len(ids)} primary-eligible rows; at least 6 are needed "
                "for train/calibration/validation partitions"
            )
        y = np.asarray(values, dtype=float)
        fold = random_split(
            ids,
            parents,
            seed=FIT_SEED,
            train_frac=TRAIN_FRAC,
            val_frac=CALIBRATION_FRAC,
            dataset_version=f"synthetic-fixture:{sha}",
            source_release="synthetic-fixture",
            curation_version=_curation_version(),
            standardisation_version=STANDARDISATION_VERSION,
        )
        cal_ids, val_ids = list(fold.validation_ids), list(fold.test_ids)
        if not cal_ids or not val_ids:
            raise ValueError("split produced an empty calibration or validation partition")
        train_mols = [mols[cid] for cid in fold.train_ids]
        train_block, cal_block, n_desc = fit_preprocessing(
            train_mols, [mols[cid] for cid in cal_ids], DESCRIPTOR_SCOPE_CURATED
        )
        _, val_block, _ = fit_preprocessing(
            train_mols, [mols[cid] for cid in val_ids], DESCRIPTOR_SCOPE_CURATED
        )
        ladder = ModelLadder(endpoint="egfr_pic50", task="regression")
        models: dict[str, Any] = {}
        representations: dict[str, str] = {}
        cal_preds: dict[str, np.ndarray] = {}
        val_preds: dict[str, np.ndarray] = {}
        unavailable: list[tuple[str, str]] = []
        warnings: list[str] = []
        for rung in MODEL_LADDER:
            availability = availability_for(
                rung, endpoint="egfr_pic50", split="random(train/calibration/validation)"
            )
            if not availability.available:
                unavailable.append((rung, availability.reason))
                continue
            if rung not in AVAILABLE_RUNGS:
                # No representation exists here for a spec rung outside the classical four.
                unavailable.append(
                    (rung, f"no execution adapter is wired for rung {rung}; no substitute was used")
                )
                continue
            spec = next(item for item in RUNGS if item.model == rung)
            train_x, cal_x = select_columns(
                train_block, cal_block, spec.representation, n_desc=n_desc
            )
            val_x = select_columns(train_block, val_block, spec.representation, n_desc=n_desc)[1]
            estimator = ladder.train_one(
                rung, train_x, y[[ids.index(cid) for cid in fold.train_ids]], FIT_SEED
            )
            models[rung] = estimator
            representations[rung] = spec.representation
            cal_preds[rung] = np.asarray(estimator.predict(cal_x), dtype=float)
            val_preds[rung] = np.asarray(estimator.predict(val_x), dtype=float)
        if PRIMARY_RUNG not in models:
            raise ValueError("the primary classical rung did not train; no prediction is invented")
        calibration_scores = np.abs(
            cal_preds[PRIMARY_RUNG] - y[[ids.index(cid) for cid in cal_ids]]
        )
        validation_scores = np.abs(val_preds[PRIMARY_RUNG] - y[[ids.index(cid) for cid in val_ids]])
        train_fps = fingerprint_matrix(train_mols)
        cal_fps = fingerprint_matrix([mols[cid] for cid in cal_ids])
        val_fps = fingerprint_matrix([mols[cid] for cid in val_ids])
        weights = kmm_weights(cal_fps, val_fps, seed=FIT_SEED)
        similarities = val_fps.astype(bool) @ train_fps.astype(bool).T
        union = val_fps.sum(axis=1)[:, None] + train_fps.sum(axis=1)[None, :] - similarities
        mean_similarity = np.divide(
            similarities, union, out=np.zeros_like(similarities, dtype=float), where=union > 0
        ).mean(axis=1)
        nearest_similarity = np.divide(
            similarities, union, out=np.zeros_like(similarities, dtype=float), where=union > 0
        ).max(axis=1)
        disagreement = np.std(np.vstack([val_preds[rung] for rung in models]), axis=0, ddof=0)
        # Risk target is a measured held-out error quantile, chosen on the validation
        # partition that the calibration job itself consumes; no literal cutoff is invented.
        risk_target = float(np.quantile(validation_scores, 0.9))
        validation = ValidationSet(
            scores=validation_scores,
            weights=np.ones(len(val_ids)),
            labels=np.zeros(len(val_ids)),
            half_widths=validation_scores,
            disagreements=disagreement,
            nearest_similarities=nearest_similarity,
            mean_similarities=mean_similarity,
            errors=validation_scores,
        )
        calibration = CalibrationSet(scores=calibration_scores, weights=weights)
        try:
            thresholds = calibrate_thresholds(
                calibration=calibration,
                validation=validation,
                task="regression",
                risk_target=risk_target,
                n_bootstrap=100,
                seed=FIT_SEED,
            )
            domain = ApplicabilityDomain(
                train_fps,
                DomainThresholds(
                    s_in=thresholds.s_star,
                    s_out=thresholds.s_out,
                    s_distribution=thresholds.s_distribution,
                ),
            )
        except ValueError as exc:
            thresholds, domain = None, None
            warnings.append(f"calibration unavailable: {exc}")
        model_version = f"{PRIMARY_RUNG}-synthetic-fixture-{sha[:12]}"
        model_hash = _digest(
            f"{model_version}|{PRIMARY_RUNG}|{FIT_SEED}|{sha}|"
            f"{representations[PRIMARY_RUNG]}|{n_desc}"
        )
        return ReliabilityContext(
            dataset_version=f"synthetic-fixture:{sha}",
            curation_version=_curation_version(),
            split_protocol=(
                f"random_split(seed={FIT_SEED},train={TRAIN_FRAC},calibration={CALIBRATION_FRAC},"
                f"validation={VALIDATION_FRAC}); train-only preprocessing; "
                f"standardisation={STANDARDISATION_VERSION}"
            ),
            model_version=model_version,
            model_hash=model_hash,
            fixture_sha256=sha,
            train_mols=tuple(train_mols),
            train_block=train_block,
            n_descriptors=n_desc,
            train_fingerprints=train_fps,
            available_rungs=tuple(models),
            unavailable_rungs=tuple(unavailable),
            models=models,
            representations=representations,
            calibration_scores=calibration_scores,
            conformal=WeightedConformal(weights=weights),
            thresholds=thresholds,
            domain=domain,
            warnings=tuple(warnings),
        )
    except Exception as exc:  # noqa: BLE001  a broken fixture is a recorded absence, not a crash
        return _empty_context((f"fixture calibration failed: {exc}",))


def traceability_for(context: ReliabilityContext, screening_id: str) -> dict[str, str]:
    return {
        "screening_id": screening_id,
        "dataset_version": context.dataset_version,
        "curation_version": context.curation_version,
        "split_protocol": context.split_protocol,
        "model_version": context.model_version,
        "model_hash": context.model_hash,
        "protein_structure_version": StructureRecord().structure_version,
        "docking_protocol_version": ABSENT_DOCKING_PROTOCOL,
        "software_environment": software_environment(),
        "timestamp": _now(),
    }


def _unavailable_decision(reason: str, verdict: str = "abstain") -> dict[str, Any]:
    return {"verdict": verdict, "reasons": [reason]}


def _absent_uncertainty(reason: str) -> dict[str, Any]:
    return {"method": f"absent: {reason}", "interval": [0.0, 0.0], "coverage": 0.0}


def disclosed_prediction(value: float | None, verdict: str) -> float | None:
    """Withhold the point estimate unless the abstention verdict permits disclosure.

    One rule for every API surface: ``abstain`` and ``invalid`` are answers, not failed
    requests, but their point estimate is not published. ``predict`` and ``caution`` may
    carry the measured estimate together with its required uncertainty and verdict.
    """
    return value if verdict in {"predict", "caution"} else None


def _prediction_values(
    context: ReliabilityContext, mols: list[Chem.Mol]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not mols:
        # No compounds: no fingerprint and no model call, never an empty prediction.
        return np.empty((0, 0), dtype=np.uint8), {
            rung: np.empty(0) for rung in context.available_rungs
        }
    _, query_block, _ = fit_preprocessing(list(context.train_mols), mols, DESCRIPTOR_SCOPE_CURATED)
    values: dict[str, np.ndarray] = {}
    for rung in context.available_rungs:
        query_x = select_columns(
            context.train_block,
            query_block,
            context.representations[rung],
            n_desc=context.n_descriptors,
        )[1]
        values[rung] = np.asarray(context.models[rung].predict(query_x), dtype=float)
    return fingerprint_matrix(mols), values


def _reliability(
    context: ReliabilityContext,
    value: float,
    fingerprint: np.ndarray,
    disagreement: float,
) -> dict[str, Any]:
    if context.thresholds is None or context.conformal is None or context.domain is None:
        reason = (
            context.warnings[0] if context.warnings else "no calibrated thresholds are available"
        )
        return {
            "point_estimate": None,
            "prediction": None,
            "interval": [0.0, 0.0],
            "coverage": 0.0,
            "domain": {"status": "out", "similarity": 0.0},
            "abstention": _unavailable_decision(f"calibration_unavailable: {reason}"),
            "half_width": None,
        }
    interval = context.conformal.regression_intervals(
        context.calibration_scores,
        np.asarray([value], dtype=float),
        context.thresholds.alpha,
    )
    lower, upper = float(interval.lower[0]), float(interval.upper[0])
    assessment = context.domain.assess(fingerprint.reshape(1, -1))[0]
    decision: AbstentionDecision = regression_decision(
        half_width=(upper - lower) / 2.0,
        w_star=context.thresholds.w_star,
        domain_status=assessment.status,
        disagreement=disagreement,
        d_star=context.thresholds.d_star,
    )
    return {
        "point_estimate": float(value),
        "prediction": disclosed_prediction(float(value), decision.verdict),
        "interval": [lower, upper],
        "coverage": float(context.thresholds.coverage),
        "domain": {"status": assessment.status, "similarity": float(assessment.similarity)},
        "abstention": {"verdict": decision.verdict, "reasons": list(decision.reasons)},
        "half_width": (upper - lower) / 2.0,
    }


def serve_prediction(
    *,
    compound_id: str,
    endpoint: str,
    smiles: str,
    fixture_path: str = "",
) -> dict[str, Any]:
    """One prediction response; abstention is always present, never an HTTP error."""
    if endpoint != "egfr":
        return {
            "compound_id": compound_id,
            "endpoint": endpoint,
            "prediction": None,
            "uncertainty": _absent_uncertainty("no labelled ADMET dataset or calibrated model"),
            "abstention": _unavailable_decision(NO_ADMET_DATA),
            "applicability_domain": {"status": "out", "similarity": 0.0},
            "model_version": ABSENT_MODEL_VERSION,
            "dataset_version": ABSENT_DATASET_VERSION,
            "training_provenance": ABSENT_ADMET_TRAINING,
        }
    try:
        record = standardise(smiles, StandardisationPolicy())
        mol = Chem.MolFromSmiles(record.canonical_smiles)
        if mol is None:
            raise ValueError("standardised parent did not parse")
    except ValueError as exc:
        return {
            "compound_id": compound_id,
            "endpoint": endpoint,
            "prediction": None,
            "uncertainty": _absent_uncertainty("invalid SMILES"),
            "abstention": _unavailable_decision(f"invalid_smiles: {exc}", verdict="invalid"),
            "applicability_domain": {"status": "out", "similarity": 0.0},
            "model_version": ABSENT_MODEL_VERSION,
            "dataset_version": ABSENT_DATASET_VERSION,
            "training_provenance": SYNTHETIC_TRAINING,
        }
    context = reliability_context(fixture_path)
    if not context.available_rungs:
        reason = context.warnings[0] if context.warnings else "no model was trained"
        return {
            "compound_id": compound_id,
            "endpoint": endpoint,
            "prediction": None,
            "uncertainty": _absent_uncertainty("no model or calibration"),
            "abstention": _unavailable_decision(f"calibration_unavailable: {reason}"),
            "applicability_domain": {"status": "out", "similarity": 0.0},
            "model_version": ABSENT_MODEL_VERSION,
            "dataset_version": ABSENT_DATASET_VERSION,
            "training_provenance": SYNTHETIC_TRAINING,
        }
    fingerprints, values = _prediction_values(context, [mol])
    disagreement = float(np.std(np.vstack([values[r] for r in context.available_rungs])[:, 0]))
    outcome = _reliability(
        context,
        float(values[PRIMARY_RUNG][0]),
        fingerprints[0],
        disagreement,
    )
    uncertainty = {
        "method": "weighted_conformal",
        "interval": outcome["interval"],
        "coverage": outcome["coverage"],
    }
    if outcome["point_estimate"] is None:
        uncertainty = _absent_uncertainty("calibration job produced no thresholds")
    return {
        "compound_id": compound_id,
        "endpoint": endpoint,
        "prediction": outcome["prediction"],
        "uncertainty": uncertainty,
        "abstention": outcome["abstention"],
        "applicability_domain": outcome["domain"],
        "model_version": context.model_version,
        "dataset_version": context.dataset_version,
        "training_provenance": SYNTHETIC_TRAINING,
    }


def _warning(warnings: list[dict[str, str]], stage: str, reason: str, **extra: str) -> None:
    warnings.append({"stage": stage, "reason": reason, **extra})


def _save_job(store: Repository, job: dict[str, Any]) -> None:
    job["updated_at"] = _now()
    store.save_job(job)


def _state(job: dict[str, Any], machine: JobStateMachine, store: Repository) -> None:
    job["state"] = machine.state.value
    _save_job(store, job)


def _validated_rows(
    smiles: list[str], screening_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for position, value in enumerate(smiles):
        try:
            mol = parse_smiles(value)
        except ValueError as exc:
            invalid.append(
                {
                    "screening_id": screening_id,
                    "compound_id": f"invalid:{screening_id}:{position}",
                    "original_smiles": value,
                    "valid": False,
                    "invalid_reason": str(exc),
                    "position": position,
                }
            )
            continue
        valid.append({"position": position, "original_smiles": value, "mol": mol})
    return valid, invalid


def _structure_absence(stage: str) -> list[dict[str, str]]:
    """Measured reasons for every absent tier; nothing is invented to look complete."""
    readiness = probe_structure_readiness(StructureRecord())
    tools = {tool.tool: tool for tool in readiness.tools}
    vina = tools["vina"]
    gnina = tools["gnina"]
    posebusters = tools["posebusters"]
    runtime = availability_for(
        "chemprop-v2-random", endpoint="egfr_pic50", split="(structure tiers)"
    ).reason
    return [
        {"stage": stage, "tier": "vina", "reason": vina.reason},
        {"stage": stage, "tier": "gnina", "reason": gnina.reason},
        {
            "stage": stage,
            "tier": "boltzina",
            "reason": f"boltzina GPU runtime absent: {runtime}",
        },
        {
            "stage": stage,
            "tier": "boltz2",
            "reason": f"boltz2 GPU runtime absent: {runtime}",
        },
        {"stage": stage, "tier": "pose_validation", "reason": readiness.redocking_reason},
        {"stage": stage, "tier": "posebusters", "reason": posebusters.reason},
    ]


def _cascade_telemetry(input_size: int, absences: list[dict[str, str]]) -> dict[str, Any]:
    by_tier = {item["tier"]: item["reason"] for item in absences}
    records = tuple(
        CascadeTierTelemetry(
            name=name,
            entered=input_size if index == 0 else 0,
            retained=0,
            # Only the first tier is measured absent; the rest are skipped downstream.
            status="unavailable" if index == 0 else "skipped",
            reason=by_tier[name],
        )
        for index, name in enumerate(("vina", "gnina", "boltzina", "boltz2"))
    )
    # The spec's cascade plan is written for a 10,000-compound budget. For a smaller
    # library the plan uses the smallest valid retention tuple, which records the same
    # measured absences without pretending a retention rate was measured.
    if input_size < 10_000:
        config = CascadeConfig(input_size=max(1, input_size), retention=(1, 1, 1, 1))
    else:
        config = CascadeConfig(input_size=input_size)
    return summarize_cascade_telemetry(config, records)


def _dossier(
    *,
    compound: dict[str, Any],
    screening: dict[str, Any],
    prediction: dict[str, Any],
    context: ReliabilityContext,
) -> tuple[dict[str, Any], dict[str, Any]]:
    target_verdict = {
        "predict": "pass",
        "caution": "caution",
        "abstain": "abstain",
        "invalid": "abstain",
    }[prediction["abstention"]["verdict"]]
    evidence = CompoundEvidence(
        compound_id=compound["compound_id"],
        target_variant=screening["target_variant"],
        assay_type=screening["assay_type"],
        # P1/P5: no ADMET data and no structure evidence here, so neither axis can raise
        # the overall verdict above abstention.
        admet="abstain",
        target=target_verdict,
        structure="abstain",
        experimental_evidence=False,
        safe=False,
        promising=False,
    )
    overall = evaluate_compound_evidence(evidence)
    dossier = {
        "compound_id": compound["compound_id"],
        "target_variant": screening["target_variant"],
        "assay_type": screening["assay_type"],
        "admet": "abstain",
        "target": target_verdict,
        "structure": "abstain",
        "overall_verdict": overall,
        "docking_score": None,
        "cofolding_score": None,
        "prediction": disclosed_prediction(
            prediction["prediction"], prediction["abstention"]["verdict"]
        ),
        "applicability_domain": prediction.get("applicability_domain"),
        "uncertainty": prediction["uncertainty"],
        "abstention": prediction["abstention"],
        "experimental_evidence": False,
        "safe": False,
        "promising": False,
        "training_provenance": prediction["training_provenance"],
        "traceability": traceability_for(context, screening["screening_id"]),
        "admet_axis_reason": NO_ADMET_DATA,
        "structure_axis_reason": ABSENT_DOCKING_PROTOCOL,
        "screening_id": screening["screening_id"],
    }
    decision = {
        "compound_id": compound["compound_id"],
        "screening_id": screening["screening_id"],
        "target_variant": screening["target_variant"],
        "assay_type": screening["assay_type"],
        "admet": "abstain",
        "target": target_verdict,
        "structure": "abstain",
        "overall_verdict": overall,
        "docking_score": None,
        "cofolding_score": None,
        "experimental_evidence": False,
        "safe": False,
        "promising": False,
    }
    return dossier, decision


def run_screening(
    screening_id: str,
    store: Repository,
    *,
    fixture_path: str = "",
) -> dict[str, Any]:
    """Drive one screening. Resumable from the persisted state and checkpoint."""
    screening = store.get_screening(screening_id)
    if screening is None:
        raise ValueError(f"screening not found: {screening_id}")
    job = store.get_job(screening["job_id"])
    if job is None:
        raise ValueError(f"job not found: {screening['job_id']}")
    state = JobState(job["state"])
    if state in TERMINAL_STATES:
        return job
    machine = JobStateMachine(state)
    warnings = list(job.get("warnings", []))
    checkpoint = job.setdefault("checkpoint", {})
    stages = checkpoint.setdefault("stages", {})
    if job.get("started_at") is None:
        job["started_at"] = _now()
    library = store.get_library(screening["library_id"])
    smiles = list(library["smiles"]) if library is not None else []
    if not smiles:
        _warning(
            warnings,
            "SUBMISSION",
            "library has no submitted structures; no screening stage was run",
        )
        for stage in STAGE_STATES:
            machine.transition(stage)
            _state(job, machine, store)
            stages[stage.value] = {"compounds": 0, "reason": warnings[-1]["reason"]}
        machine.transition(JobState.COMPLETED_WITH_WARNINGS)
        job["warnings"] = warnings
        job["finished_at"] = _now()
        _state(job, machine, store)
        return job

    context = reliability_context(fixture_path)
    for reason in context.warnings:
        if not any(item["reason"] == reason for item in warnings):
            _warning(warnings, "EVALUATING_RELIABILITY", reason)
    for rung, reason in context.unavailable_rungs:
        _warning(warnings, "PREDICTING", reason, model=rung)
    _warning(warnings, "PREDICTING", SYNTHETIC_TRAINING)
    _warning(warnings, "EVALUATING_RELIABILITY", NO_ADMET_DATA)

    start = STAGE_STATES.index(state) if state in STAGE_STATES else 0
    valid_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    compounds: list[dict[str, Any]] = []
    prediction_records: list[dict[str, Any]] = []

    for stage in STAGE_STATES[start:]:
        if machine.state is not stage:
            # A resumed job enters already in its stage; only advance if it does not.
            machine.transition(stage)
        _state(job, machine, store)
        if stage is JobState.VALIDATING:
            valid_rows, invalid_rows = _validated_rows(smiles, screening_id)
            store.save_compounds(invalid_rows)
            stages[stage.value] = {
                "valid": len(valid_rows),
                "invalid": len(invalid_rows),
                "invalid_rows": [
                    {"compound_id": row["compound_id"], "reason": row["invalid_reason"]}
                    for row in invalid_rows
                ],
            }
        elif stage is JobState.STANDARDIZING:
            if not valid_rows:
                valid_rows, invalid_rows = _validated_rows(smiles, screening_id)
                store.save_compounds(invalid_rows)
            policy = StandardisationPolicy()
            seen: set[str] = set()
            for row in valid_rows:
                record = standardise(row["original_smiles"], policy)
                if record.compound_id in seen:
                    continue
                seen.add(record.compound_id)
                compounds.append(
                    {
                        "screening_id": screening_id,
                        "compound_id": record.compound_id,
                        "original_smiles": record.original_smiles,
                        "parent_smiles": record.parent_smiles,
                        "canonical_smiles": record.canonical_smiles,
                        "policy_version": record.policy_version,
                        "policy_string": record.policy_string,
                        "retained_fragment": record.retained_fragment,
                        "fragment_reason": record.fragment_reason,
                        "stereo_preserved": record.stereo_preserved,
                        "valid": True,
                        "position": row["position"],
                        "origin": library.get("origin", "submitted"),
                    }
                )
            store.save_compounds(compounds)
            stages[stage.value] = {
                "compounds": len(compounds),
                "standardisation_version": STANDARDISATION_VERSION,
                "tautomer_policy": policy.tautomer_policy,
                "charge_policy": policy.charge_policy,
            }
        elif stage is JobState.PREDICTING:
            if not compounds:
                # A resumed job re-reads the standardised compounds it already stored.
                compounds = store.compounds_for_screening(screening_id)
            mols = [Chem.MolFromSmiles(item["parent_smiles"]) for item in compounds]
            fingerprints, values = _prediction_values(context, mols)
            for index, compound in enumerate(compounds):
                prediction_records.append(
                    {
                        "record_id": f"{screening_id}:{compound['compound_id']}:egfr",
                        "screening_id": screening_id,
                        "compound_id": compound["compound_id"],
                        "endpoint": "egfr",
                        "target_variant": screening["target_variant"],
                        "assay_type": screening["assay_type"],
                        "prediction": (
                            float(values[PRIMARY_RUNG][index]) if context.available_rungs else None
                        ),
                        "model": PRIMARY_RUNG if context.available_rungs else None,
                        "model_version": context.model_version,
                        "dataset_version": context.dataset_version,
                        "training_provenance": SYNTHETIC_TRAINING,
                        "uncertainty": _absent_uncertainty("reliability evaluation pending"),
                        "abstention": _unavailable_decision("reliability_evaluation_pending"),
                        "applicability_domain": {"status": "out", "similarity": 0.0},
                        "rung_values": (
                            {rung: float(values[rung][index]) for rung in context.available_rungs}
                            if context.available_rungs
                            else {}
                        ),
                        "disagreement": (
                            float(
                                np.std(
                                    np.vstack([values[r][index] for r in context.available_rungs])
                                )
                            )
                            if context.available_rungs
                            else None
                        ),
                        "traceability": traceability_for(context, screening_id),
                    }
                )
            for row in invalid_rows:
                prediction_records.append(
                    {
                        "record_id": f"{screening_id}:{row['compound_id']}:egfr",
                        "screening_id": screening_id,
                        "compound_id": row["compound_id"],
                        "endpoint": "egfr",
                        "target_variant": screening["target_variant"],
                        "assay_type": screening["assay_type"],
                        "prediction": None,
                        "model": None,
                        "model_version": ABSENT_MODEL_VERSION,
                        "dataset_version": ABSENT_DATASET_VERSION,
                        "training_provenance": SYNTHETIC_TRAINING,
                        "uncertainty": _absent_uncertainty(row["invalid_reason"]),
                        "abstention": _unavailable_decision(
                            f"invalid_smiles: {row['invalid_reason']}", verdict="invalid"
                        ),
                        "applicability_domain": {"status": "out", "similarity": 0.0},
                        "rung_values": {},
                        "disagreement": None,
                        "traceability": traceability_for(context, screening_id),
                    }
                )
            store.save_predictions(prediction_records)
            stages[stage.value] = {
                "rungs": list(context.available_rungs),
                "unavailable_rungs": [item[0] for item in context.unavailable_rungs],
                "predictions": len(prediction_records),
            }
        elif stage is JobState.EVALUATING_RELIABILITY:
            if not compounds:
                compounds = store.compounds_for_screening(screening_id)
            stored = store.predictions_for_screening(screening_id)
            if not stored:
                stored = prediction_records
            by_compound = {item["compound_id"]: item for item in compounds}
            fingerprints, values = _prediction_values(
                context,
                [
                    Chem.MolFromSmiles(by_compound[item["compound_id"]]["parent_smiles"])
                    for item in stored
                    if item["compound_id"] in by_compound
                ],
            )
            value_index = {
                item["compound_id"]: index
                for index, item in enumerate(
                    [item for item in stored if item["compound_id"] in by_compound]
                )
            }
            dossiers: list[dict[str, Any]] = []
            decisions: list[dict[str, Any]] = []
            reviews: list[dict[str, Any]] = []
            updated: list[dict[str, Any]] = []
            for position, record in enumerate(stored):
                compound = by_compound.get(record["compound_id"])
                if compound is None:
                    continue
                row = value_index[record["compound_id"]]
                if record["abstention"]["verdict"] == "invalid":
                    outcome = {
                        "point_estimate": None,
                        "prediction": None,
                        "interval": [0.0, 0.0],
                        "coverage": 0.0,
                        "domain": {"status": "out", "similarity": 0.0},
                        "abstention": record["abstention"],
                        "half_width": None,
                    }
                else:
                    outcome = _reliability(
                        context,
                        float(values[PRIMARY_RUNG][row]),
                        fingerprints[row],
                        float(record["disagreement"] or 0.0),
                    )
                uncertainty = (
                    {
                        "method": "weighted_conformal",
                        "interval": outcome["interval"],
                        "coverage": outcome["coverage"],
                    }
                    if outcome["point_estimate"] is not None
                    else _absent_uncertainty(
                        "invalid SMILES"
                        if record["abstention"]["verdict"] == "invalid"
                        else "calibration job produced no thresholds"
                    )
                )
                record.update(
                    {
                        # Internal record keeps the measured estimate for audit; public
                        # disclosure is decided by the abstention verdict in ``_dossier``.
                        "prediction": outcome["point_estimate"],
                        "point_estimate": outcome["point_estimate"],
                        "uncertainty": uncertainty,
                        "abstention": outcome["abstention"],
                        "applicability_domain": outcome["domain"],
                        "traceability": traceability_for(context, screening_id),
                        "training_provenance": record["training_provenance"],
                        "uncertainty_half_width": outcome["half_width"],
                        "applicability_similarity": outcome["domain"]["similarity"],
                    }
                )
                updated.append(record)
                dossier, decision = _dossier(
                    compound=compound,
                    screening=screening,
                    prediction=record,
                    context=context,
                )
                dossiers.append(dossier)
                decisions.append(decision)
                if dossier["overall_verdict"] in {"abstain", "caution", "review"}:
                    reviews.append(
                        {
                            "record_id": f"{screening_id}:{compound['compound_id']}:review",
                            "screening_id": screening_id,
                            "compound_id": compound["compound_id"],
                            "position": position,
                            "reasons": list(record["abstention"]["reasons"]),
                            "admet_axis_reason": NO_ADMET_DATA,
                            "structure_axis_reason": ABSENT_DOCKING_PROTOCOL,
                        }
                    )
            store.save_predictions(updated)
            store.save_dossiers(dossiers)
            store.save_decisions(decisions)
            store.save_review_entries(reviews)
            verdict_counts: dict[str, int] = {}
            for dossier in dossiers:
                key = dossier["abstention"]["verdict"]
                verdict_counts[key] = verdict_counts.get(key, 0) + 1
            stages[stage.value] = {
                "dossiers": len(dossiers),
                "abstention_verdicts": verdict_counts,
                "review_queue": len(reviews),
                "calibration_thresholds": context.thresholds.to_dict()
                if context.thresholds
                else None,
            }
        elif stage is JobState.SELECTING_DOCKING_CANDIDATES:
            candidates = [
                item
                for item in store.predictions_for_screening(screening_id)
                if item["abstention"]["verdict"] == "predict"
            ]
            stages[stage.value] = {
                "eligible": len(candidates),
                "rule": "only predict-verdict compounds enter the docking candidate set",
            }
        elif stage is JobState.DOCKING:
            absences = _structure_absence(stage.value)
            for absence in absences:
                _warning(warnings, stage.value, absence["reason"], tier=absence["tier"])
            telemetry = _cascade_telemetry(len(smiles), absences)
            stages[stage.value] = telemetry
        elif stage is JobState.POSE_VALIDATION:
            absence = _structure_absence(stage.value)
            for item in absence:
                _warning(warnings, stage.value, item["reason"], tier=item["tier"])
            stages[stage.value] = {
                "redocking_rmsd": None,
                "posebusters_passed": None,
                "absences": absence,
            }
        elif stage is JobState.RANKING:
            eligible = [
                item
                for item in store.predictions_for_screening(screening_id)
                if item["abstention"]["verdict"] == "predict"
                and item.get("uncertainty_half_width") is not None
            ]
            rows = [
                {
                    "compound_id": item["compound_id"],
                    "egfr_prediction": float(item["prediction"]),
                    "applicability_similarity": float(item.get("applicability_similarity") or 0.0),
                    "uncertainty_half_width": float(item["uncertainty_half_width"]),
                }
                for item in eligible
            ]
            front = ParetoRanker(
                maximize=("egfr_prediction", "applicability_similarity"),
                minimize=("uncertainty_half_width",),
            ).rank(rows)
            stages[stage.value] = {
                "eligible": len(eligible),
                "pareto_front": [row["compound_id"] for row in front],
                "axes": [
                    "predicted EGFR potency",
                    "applicability domain",
                    "weighted conformal interval half width",
                ],
                "unavailable_axes": [
                    "solubility",
                    "hERG",
                    "clearance",
                    "docking plausibility",
                    "SA score",
                ],
            }

        job["warnings"] = warnings
        job["checkpoint"] = checkpoint
        next_index = STAGE_STATES.index(stage) + 1
        if next_index < len(STAGE_STATES):
            machine.transition(STAGE_STATES[next_index])
        else:
            machine.transition(
                JobState.COMPLETED if not warnings else JobState.COMPLETED_WITH_WARNINGS
            )
            job["finished_at"] = _now()
        _state(job, machine, store)
    return store.get_job(job["job_id"]) or job
