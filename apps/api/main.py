from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from benchmark_engine.models.ladder import MODEL_LADDER
from benchmark_engine.models.status import availability_for
from discovery_engine.predicates import (
    AxisVerdict,
    CompoundEvidence,
    evaluate_compound_evidence,
)
from discovery_engine.state import JobState
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator

from apps.api.pipeline import serve_prediction
from apps.api.runner import InProcessJobRunner
from apps.api.storage import build_repository, fingerprint_request

_store = build_repository()
_runner = InProcessJobRunner()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = _store
    app.state.resumed_jobs = _runner.resume_pending(_store)
    yield


app = FastAPI(
    title="Molecular Intelligence & Discovery Platform",
    version="0.1.0",
    lifespan=lifespan,
)


class Uncertainty(BaseModel):
    method: str = Field(min_length=1)
    interval: tuple[FiniteFloat, FiniteFloat]
    coverage: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_interval(self) -> Uncertainty:
        if self.interval[0] > self.interval[1]:
            raise ValueError("uncertainty interval lower endpoint exceeds upper endpoint")
        return self


class Abstention(BaseModel):
    verdict: Literal["predict", "caution", "abstain", "invalid"]
    reasons: list[str] = Field()


class ApplicabilityDomain(BaseModel):
    status: Literal["in", "moderate", "out"]
    similarity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class PredictionRequest(BaseModel):
    compound_id: str = Field(min_length=1)
    endpoint: Literal["egfr", "solubility", "herg", "clearance"]
    target_variant: str | None = None
    assay_type: str | None = None
    smiles: str = Field(min_length=1)


class PredictionResponse(BaseModel):
    compound_id: str = Field(min_length=1)
    endpoint: Literal["egfr", "solubility", "herg", "clearance"]
    # Null is the honest value when no calibrated model exists. Abstention is never omitted.
    prediction: float | None = Field(default=None, allow_inf_nan=False)
    uncertainty: Uncertainty
    abstention: Abstention
    applicability_domain: ApplicabilityDomain
    model_version: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    training_provenance: str = Field(min_length=1)


class ScreeningRequest(BaseModel):
    library_id: str = Field(min_length=1)
    target_variant: Literal["wild-type"] = "wild-type"
    assay_type: Literal["biochemical_ic50"] = "biochemical_ic50"


class ScreeningJob(BaseModel):
    screening_id: str
    job_id: str
    state: str


class DockingJobRequest(BaseModel):
    compound_ids: list[str] = Field(min_length=1)
    pdb_id: str
    target_variant: str = "wild-type"

    @field_validator("compound_ids")
    @classmethod
    def validate_compound_ids(cls, values: list[str]) -> list[str]:
        if any(not compound_id.strip() for compound_id in values):
            raise ValueError("compound_ids must not contain blank ids")
        return values

    def validate_v1(self) -> None:
        if self.pdb_id.upper() != "1M17":
            raise ValueError("v1 validates PDB 1M17")
        if self.target_variant != "wild-type":
            raise ValueError("v1 does not accept target variants other than wild-type")


class DockingJobResponse(BaseModel):
    job_id: str
    state: str
    docking_score: float | None


class DecisionRequest(BaseModel):
    compound_id: str = Field(min_length=1)
    target_variant: Literal["wild-type"] | None
    assay_type: Literal["biochemical_ic50"] | None
    admet: AxisVerdict
    target: AxisVerdict
    structure: AxisVerdict
    docking_score: float | None = Field(default=None, allow_inf_nan=False)
    cofolding_score: float | None = Field(default=None, allow_inf_nan=False)
    experimental_evidence: bool = False
    safe: bool = False
    promising: bool = False


class DecisionResponse(BaseModel):
    compound_id: str
    target_variant: str
    assay_type: str
    admet: AxisVerdict
    target: AxisVerdict
    structure: AxisVerdict
    overall_verdict: Literal["fail", "abstain", "review", "caution", "pass"]
    docking_score: float | None
    cofolding_score: float | None
    experimental_evidence: bool
    safe: bool
    promising: bool


class TraceabilityTuple(BaseModel):
    screening_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    curation_version: str = Field(min_length=1)
    split_protocol: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    model_hash: str = Field(pattern=r"^[A-Fa-f0-9]{64}$")
    protein_structure_version: str = Field(min_length=1)
    docking_protocol_version: str = Field(min_length=1)
    software_environment: str = Field(min_length=1)
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("traceability timestamp must include a timezone")
        return value


class DossierResponse(BaseModel):
    compound_id: str = Field(min_length=1)
    target_variant: Literal["wild-type"]
    assay_type: Literal["biochemical_ic50"]
    admet: AxisVerdict
    target: AxisVerdict
    structure: AxisVerdict
    overall_verdict: Literal["fail", "abstain", "review", "caution", "pass"]
    docking_score: float | None = Field(allow_inf_nan=False)
    cofolding_score: float | None = Field(allow_inf_nan=False)
    # Null is the disclosed value when the abstention verdict withholds the estimate.
    prediction: float | None = Field(default=None, allow_inf_nan=False)
    uncertainty: Uncertainty
    abstention: Abstention
    # Absent only in dossiers written before the applicability domain was recorded here.
    applicability_domain: ApplicabilityDomain | None = None
    training_provenance: str = Field(min_length=1)
    experimental_evidence: bool
    safe: bool
    promising: bool
    traceability: TraceabilityTuple

    @model_validator(mode="after")
    def validate_safety_claim(self) -> DossierResponse:
        if (self.safe or self.promising) and not self.experimental_evidence:
            raise ValueError("safe/promising requires experimental_evidence=true")
        return self


class RejectedCompound(BaseModel):
    """An input structure rejected before prediction; never a failed screening or a score."""

    compound_id: str = Field(min_length=1)
    original_smiles: str
    reason: str = Field(min_length=1)
    position: int = Field(ge=0)
    verdict: Literal["invalid"] = "invalid"


class ScreeningResults(BaseModel):
    screening_id: str
    results: list[DossierResponse]
    rejected: list[RejectedCompound] = Field(default_factory=list)


class ReviewQueueResponse(BaseModel):
    screening_id: str
    candidates: list[DossierResponse]


class LibraryUpload(BaseModel):
    name: str = Field(min_length=1)
    compound_count: int = Field(ge=1, le=10_000)
    smiles: list[str] | None = None
    origin: str = "submitted"


class LibraryInfo(BaseModel):
    id: str
    name: str
    compound_count: int


class BenchmarkRequest(BaseModel):
    dataset_key: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    splits: list[str] = Field(min_length=1)


def _now() -> str:
    return datetime.now(UTC).isoformat()


@app.post("/api/v1/libraries", response_model=LibraryInfo)
def create_library(request: LibraryUpload) -> LibraryInfo:
    smiles = request.smiles or []
    if smiles and len(smiles) != request.compound_count:
        raise HTTPException(
            status_code=422, detail="compound_count must match the number of submitted SMILES"
        )
    record = _store.create_library(request.name, request.compound_count, smiles, request.origin)
    return LibraryInfo(
        id=record["id"], name=record["name"], compound_count=record["compound_count"]
    )


@app.get("/api/v1/libraries/{library_id}", response_model=LibraryInfo)
def get_library(library_id: str) -> LibraryInfo:
    record = _store.get_library(library_id)
    if record is None:
        raise HTTPException(status_code=404, detail="library not found")
    return LibraryInfo(**{key: record[key] for key in ("id", "name", "compound_count")})


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready() -> dict[str, object]:
    backend = _store.engine.url.get_backend_name() if hasattr(_store, "engine") else "memory"
    return {
        "status": "ready",
        "scope": "persistent store; single-process job runner",
        "persistence": f"sqlalchemy:{backend}",
        "workers": "in-process thread only; no broker",
        "inference": "fixture-trained classical ladder; synthetic wiring demonstration",
        **_store.counts(),
    }


def _new_job(screening_id: str) -> dict[str, object]:
    now = _now()
    return {
        "job_id": str(uuid4()),
        "screening_id": screening_id,
        "state": JobState.QUEUED.value,
        "checkpoint": {"stages": {}},
        "warnings": [],
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "finished_at": None,
    }


@app.post("/api/v1/screenings", response_model=ScreeningJob)
def create_screening(request: ScreeningRequest) -> ScreeningJob:
    library = _store.get_library(request.library_id)
    if library is None:
        raise HTTPException(status_code=404, detail="library not found")
    fingerprint = fingerprint_request(request.model_dump())
    existing = _store.find_screening_by_fingerprint(fingerprint)
    if existing is not None:
        job = _store.get_job(existing["job_id"])
        return ScreeningJob(
            screening_id=existing["screening_id"],
            job_id=existing["job_id"],
            state=job["state"] if job else JobState.QUEUED.value,
        )
    screening_id = str(uuid4())
    job = _new_job(screening_id)
    _store.save_screening(
        {
            "screening_id": screening_id,
            "job_id": job["job_id"],
            "library_id": request.library_id,
            "target_variant": request.target_variant,
            "assay_type": request.assay_type,
            "request_fingerprint": fingerprint,
        }
    )
    _store.save_job(job)
    if library["smiles"]:
        _runner.submit(screening_id, _store)
    return ScreeningJob(
        screening_id=screening_id, job_id=str(job["job_id"]), state=JobState.QUEUED.value
    )


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = _store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


def _get_screening(screening_id: str) -> dict[str, object]:
    screening = _store.get_screening(screening_id)
    if screening is None:
        raise HTTPException(status_code=404, detail="screening not found")
    return screening


def _require_completed_screening(screening_id: str) -> dict[str, object]:
    screening = _get_screening(screening_id)
    job = _store.get_job(str(screening["job_id"]))
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job["state"] not in (
        JobState.COMPLETED.value,
        JobState.COMPLETED_WITH_WARNINGS.value,
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"screening results are unavailable while job is {job['state']}",
        )
    return screening


@app.get("/api/v1/screenings/{screening_id}/results", response_model=ScreeningResults)
def get_screening_results(screening_id: str) -> ScreeningResults:
    _require_completed_screening(screening_id)
    rejected = [
        RejectedCompound(
            compound_id=row["compound_id"],
            original_smiles=row["original_smiles"],
            reason=row["invalid_reason"],
            position=row["position"],
        )
        for row in _store.rejected_compounds_for_screening(screening_id)
    ]
    return ScreeningResults(
        screening_id=screening_id,
        results=_store.dossiers_for_screening(screening_id),
        rejected=rejected,
    )


@app.get(
    "/api/v1/screenings/{screening_id}/review-queue",
    response_model=ReviewQueueResponse,
)
def get_screening_review_queue(screening_id: str) -> ReviewQueueResponse:
    _require_completed_screening(screening_id)
    dossiers = {item["compound_id"]: item for item in _store.dossiers_for_screening(screening_id)}
    candidates = [
        dossiers[entry["compound_id"]]
        for entry in _store.review_queue_for_screening(screening_id)
        if entry["compound_id"] in dossiers
    ]
    return ReviewQueueResponse(screening_id=screening_id, candidates=candidates)


@app.get("/api/v1/compounds/{compound_id}")
def get_compound(compound_id: str) -> dict[str, object]:
    if not compound_id.strip():
        raise HTTPException(status_code=422, detail="compound_id must not be blank")
    record = _store.get_compound(compound_id)
    if record is None:
        raise HTTPException(status_code=404, detail="compound identity not found")
    return record


@app.get("/api/v1/compounds/{compound_id}/dossier", response_model=DossierResponse)
def get_compound_dossier(compound_id: str) -> DossierResponse:
    if not compound_id.strip():
        raise HTTPException(status_code=422, detail="compound_id must not be blank")
    record = _store.get_dossier(compound_id)
    if record is None:
        raise HTTPException(status_code=404, detail="compound dossier not found")
    return DossierResponse(**record)


@app.post("/api/v1/predictions/admet", response_model=PredictionResponse)
def predict_admet(request: PredictionRequest) -> PredictionResponse:
    if request.endpoint == "egfr":
        raise HTTPException(status_code=422, detail="use /api/v1/predictions/egfr")
    if request.target_variant or request.assay_type:
        raise HTTPException(
            status_code=422, detail="ADMET predictions must not use target label keys"
        )
    return PredictionResponse(
        **serve_prediction(
            compound_id=request.compound_id,
            endpoint=request.endpoint,
            smiles=request.smiles,
        )
    )


@app.post("/api/v1/decisions", response_model=DecisionResponse)
def decide_compound(request: DecisionRequest) -> DecisionResponse:
    try:
        evidence = CompoundEvidence(**request.model_dump())
        verdict = evaluate_compound_evidence(evidence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if evidence.target_variant is None or evidence.assay_type is None:
        raise HTTPException(status_code=422, detail="target_variant and assay_type are required")
    response = DecisionResponse(
        compound_id=evidence.compound_id,
        target_variant=evidence.target_variant,
        assay_type=evidence.assay_type,
        admet=evidence.admet,
        target=evidence.target,
        structure=evidence.structure,
        overall_verdict=verdict,
        docking_score=evidence.docking_score,
        cofolding_score=evidence.cofolding_score,
        experimental_evidence=evidence.experimental_evidence,
        safe=evidence.safe,
        promising=evidence.promising,
    )
    _store.save_decision(response.model_dump())
    return response


@app.post("/api/v1/predictions/egfr", response_model=PredictionResponse)
def predict_egfr(request: PredictionRequest) -> PredictionResponse:
    if request.endpoint != "egfr":
        raise HTTPException(status_code=422, detail="endpoint must be egfr")
    if request.target_variant != "wild-type" or request.assay_type != "biochemical_ic50":
        raise HTTPException(status_code=422, detail="EGFR v1 requires wild-type biochemical IC50")
    return PredictionResponse(
        **serve_prediction(
            compound_id=request.compound_id,
            endpoint="egfr",
            smiles=request.smiles,
        )
    )


@app.post("/api/v1/docking/jobs", response_model=DockingJobResponse)
def create_docking_job(request: DockingJobRequest) -> dict[str, object]:
    try:
        request.validate_v1()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not request.compound_ids:
        raise HTTPException(status_code=422, detail="compound_ids must not be empty")
    return {"job_id": str(uuid4()), "state": JobState.QUEUED.value, "docking_score": None}


@app.get("/api/v1/models")
def list_models() -> dict[str, list[dict[str, object]]]:
    return {
        "models": [
            availability_for(model, endpoint="egfr", split="scaffold").to_dict()
            for model in MODEL_LADDER
        ]
    }


@app.get("/api/v1/model-cards/{model_id}")
def get_model_card(model_id: str) -> dict[str, object]:
    if model_id not in MODEL_LADDER:
        raise HTTPException(status_code=404, detail="model not found")
    raise HTTPException(status_code=404, detail="no model card artifact is registered")


@app.post("/api/v1/benchmarks")
def create_benchmark(request: BenchmarkRequest) -> dict[str, object]:
    benchmark_id = str(uuid4())
    record = {
        "benchmark_id": benchmark_id,
        **request.model_dump(),
        "state": JobState.QUEUED.value,
    }
    _store.save_benchmark(record)
    return record


@app.get("/api/v1/benchmarks/{benchmark_id}")
def get_benchmark(benchmark_id: str) -> dict[str, object]:
    record = _store.get_benchmark(benchmark_id)
    if record is None:
        raise HTTPException(status_code=404, detail="benchmark not found")
    return record


@app.get("/api/v1/benchmarks/{benchmark_id}/leaderboard")
def get_benchmark_leaderboard(benchmark_id: str) -> dict[str, object]:
    benchmark = _get_benchmark_or_404(benchmark_id)
    if benchmark["state"] != JobState.COMPLETED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"benchmark leaderboard is unavailable while job is {benchmark['state']}",
        )
    # A completed benchmark with no executed run reports no rows and says so; it never
    # invites a ranking it cannot measure.
    return {
        "benchmark_id": benchmark_id,
        "state": benchmark["state"],
        "rows": [],
        "reason": (
            "no benchmark run has been executed for this id in this environment; no "
            "leaderboard rows exist and none were estimated"
        ),
    }


def _get_benchmark_or_404(benchmark_id: str) -> dict[str, object]:
    benchmark = _store.get_benchmark(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="benchmark not found")
    return benchmark
