from __future__ import annotations

from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from discovery_engine.state import JobState, JobStateMachine


app = FastAPI(title="Molecular Intelligence & Discovery Platform", version="0.1.0")


class Uncertainty(BaseModel):
    method: str
    interval: list[float]
    coverage: float = Field(ge=0.0, le=1.0)


class Abstention(BaseModel):
    verdict: Literal["predict", "caution", "abstain", "invalid"]
    reasons: list[str]


class ApplicabilityDomain(BaseModel):
    status: Literal["in", "moderate", "out"]
    similarity: float


class PredictionRequest(BaseModel):
    compound_id: str
    endpoint: Literal["egfr", "solubility", "herg", "clearance"]
    target_variant: str | None = None
    assay_type: str | None = None
    smiles: str


class PredictionResponse(BaseModel):
    compound_id: str
    endpoint: str
    prediction: float
    uncertainty: Uncertainty
    abstention: Abstention
    applicability_domain: ApplicabilityDomain
    model_version: str
    dataset_version: str


class ScreeningRequest(BaseModel):
    library_id: str
    target_variant: str = "wild-type"
    assay_type: str = "biochemical_ic50"


class ScreeningJob(BaseModel):
    screening_id: str
    job_id: str
    state: str


class DockingJobRequest(BaseModel):
    compound_ids: list[str]
    pdb_id: str
    target_variant: str = "wild-type"

    def validate_v1(self) -> None:
        if self.pdb_id.upper() != "1M17":
            raise ValueError("v1 validates PDB 1M17")
        if self.target_variant != "wild-type":
            raise ValueError("v1 does not accept target variants other than wild-type")


_jobs: dict[str, JobStateMachine] = {}
_libraries: dict[str, dict[str, object]] = {}
_benchmarks: dict[str, dict[str, object]] = {}


class LibraryUpload(BaseModel):
    name: str
    compound_count: int = Field(ge=1, le=10_000)


class LibraryInfo(BaseModel):
    id: str
    name: str
    compound_count: int


class BenchmarkRequest(BaseModel):
    dataset_key: str
    endpoint: str
    splits: list[str]


@app.post("/api/v1/libraries", response_model=LibraryInfo)
def create_library(request: LibraryUpload) -> LibraryInfo:
    library_id = str(uuid4())
    info = LibraryInfo(id=library_id, name=request.name, compound_count=request.compound_count)
    _libraries[library_id] = info.model_dump()
    return info


@app.get("/api/v1/libraries/{library_id}", response_model=LibraryInfo)
def get_library(library_id: str) -> LibraryInfo:
    info = _libraries.get(library_id)
    if info is None:
        raise HTTPException(status_code=404, detail="library not found")
    return LibraryInfo(**info)


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/api/v1/screenings", response_model=ScreeningJob)
def create_screening(request: ScreeningRequest) -> ScreeningJob:
    screening_id = str(uuid4())
    job_id = str(uuid4())
    _jobs[job_id] = JobStateMachine()
    return ScreeningJob(screening_id=screening_id, job_id=job_id, state=JobState.QUEUED.value)


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, str]:
    machine = _jobs.get(job_id)
    if machine is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {"job_id": job_id, "state": machine.state.value}


@app.post("/api/v1/predictions/admet", response_model=PredictionResponse)
def predict_admet(request: PredictionRequest) -> PredictionResponse:
    if request.endpoint == "egfr":
        raise HTTPException(status_code=422, detail="use /api/v1/predictions/egfr")
    if request.target_variant or request.assay_type:
        raise HTTPException(status_code=422, detail="ADMET predictions must not use target label keys")
    raise HTTPException(
        status_code=501,
        detail="model inference is not installed; uncertainty and abstention remain required",
    )


@app.post("/api/v1/predictions/egfr", response_model=PredictionResponse)
def predict_egfr(request: PredictionRequest) -> PredictionResponse:
    if request.endpoint != "egfr":
        raise HTTPException(status_code=422, detail="endpoint must be egfr")
    if request.target_variant != "wild-type" or request.assay_type != "biochemical_ic50":
        raise HTTPException(status_code=422, detail="EGFR v1 requires wild-type biochemical IC50")
    raise HTTPException(
        status_code=501,
        detail="model inference is not installed; uncertainty and abstention remain required",
    )


@app.post("/api/v1/docking/jobs")
def create_docking_job(request: DockingJobRequest) -> dict[str, object]:
    try:
        request.validate_v1()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not request.compound_ids:
        raise HTTPException(status_code=422, detail="compound_ids must not be empty")
    return {"job_id": str(uuid4()), "state": JobState.QUEUED.value, "docking_score": None}


@app.post("/api/v1/benchmarks")
def create_benchmark(request: BenchmarkRequest) -> dict[str, object]:
    benchmark_id = str(uuid4())
    _benchmarks[benchmark_id] = request.model_dump()
    return {"benchmark_id": benchmark_id, "state": JobState.QUEUED.value}


@app.get("/api/v1/benchmarks/{benchmark_id}")
def get_benchmark(benchmark_id: str) -> dict[str, object]:
    benchmark = _benchmarks.get(benchmark_id)
    if benchmark is None:
        raise HTTPException(status_code=404, detail="benchmark not found")
    return {"benchmark_id": benchmark_id, "state": "QUEUED", **benchmark}
