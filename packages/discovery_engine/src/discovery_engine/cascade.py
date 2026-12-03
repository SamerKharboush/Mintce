"""Cost-tiered cascade planning and explicit per-tier execution telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

TierName = Literal["vina", "gnina", "boltzina", "boltz2"]
TelemetryStatus = Literal["completed", "unavailable", "skipped"]
CostStatus = Literal["no_gpu", "derived_estimate", "unavailable"]


@dataclass(frozen=True)
class ProteinStructure:
    pdb_id: str
    target_identifier: str = "CHEMBL203"
    target_variant: str = "wild-type"
    mutation: str | None = None
    structure_version: str = "1M17-v1"

    def __post_init__(self) -> None:
        if self.pdb_id.upper() != "1M17":
            raise ValueError("v1 validates PDB 1M17 as the initial human EGFR structure")
        if self.target_identifier != "CHEMBL203":
            raise ValueError("v1 is restricted to target CHEMBL203")
        if self.target_variant != "wild-type":
            raise ValueError("v1 does not accept mutated EGFR target variants")


@dataclass(frozen=True)
class CascadeConfig:
    input_size: int = 10_000
    retention: tuple[int, int, int, int] = (10_000, 1_000, 300, 50)
    gpu_hour_budget: float = 2.14
    boltz2_seconds_per_compound: float = 20.0
    boltzina_speedup_upper_bound: float = 11.8
    gnina_gpu_hours_per_compound: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.input_size, bool)
            or not isinstance(self.input_size, int)
            or self.input_size < 1
        ):
            raise ValueError("input_size must be positive")
        if len(self.retention) != 4:
            raise ValueError("retention must contain four tier values")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in self.retention
        ):
            raise ValueError("retention counts must be positive")
        entering = (self.input_size,) + self.retention[:3]
        if any(surviving > count for count, surviving in zip(entering, self.retention)):
            raise ValueError("a tier cannot retain more compounds than entered")
        if not math.isfinite(self.gpu_hour_budget) or self.gpu_hour_budget < 0.0:
            raise ValueError("gpu_hour_budget must be finite and non-negative")
        for name, value in (
            ("boltz2_seconds_per_compound", self.boltz2_seconds_per_compound),
            ("boltzina_speedup_upper_bound", self.boltzina_speedup_upper_bound),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.gnina_gpu_hours_per_compound is not None and (
            not math.isfinite(self.gnina_gpu_hours_per_compound)
            or self.gnina_gpu_hours_per_compound < 0.0
        ):
            raise ValueError("gnina_gpu_hours_per_compound must be finite and non-negative")


@dataclass(frozen=True)
class CascadeBudget:
    tier_gpu_hours: dict[TierName, float | None]
    total_gpu_hours: float | None


@dataclass(frozen=True)
class CascadeTier:
    name: TierName
    entered: int
    retained: int
    gpu_hours: float | None
    wall_clock_seconds: float | None
    cpu_only: bool
    cost_status: CostStatus
    cost_basis: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "entered": self.entered,
            "retained": self.retained,
            "gpu_hours": self.gpu_hours,
            "wall_clock_seconds": self.wall_clock_seconds,
            "cpu_only": self.cpu_only,
            "cost_status": self.cost_status,
            "cost_basis": self.cost_basis,
        }


@dataclass(frozen=True)
class CascadeResult:
    tiers: tuple[CascadeTier, ...]
    total_gpu_hours: float | None
    known_gpu_hour_estimate: float
    budget_passed: bool | None
    budget_status: Literal["estimate_incomplete", "estimate_over_budget", "estimate_within_budget"]
    full_boltz2_gpu_hours: float

    def to_dict(self) -> dict[str, object]:
        return {
            "tiers": [tier.to_dict() for tier in self.tiers],
            "total_gpu_hours": self.total_gpu_hours,
            "known_gpu_hour_estimate": self.known_gpu_hour_estimate,
            "budget_passed": self.budget_passed,
            "budget_status": self.budget_status,
            "full_boltz2_gpu_hours": self.full_boltz2_gpu_hours,
            "gpu_hour_values_are_measured": False,
        }


@dataclass(frozen=True)
class CascadeTierTelemetry:
    """Actual observed execution values or an explicit unavailable/skipped reason."""

    name: TierName
    entered: int
    retained: int
    status: TelemetryStatus
    gpu_hours: float | None = None
    wall_clock_seconds: float | None = None
    reason: str | None = None


def run_cascade(config: CascadeConfig = CascadeConfig()) -> CascadeResult:
    """Build a budget plan, keeping estimates and unknown costs explicitly distinct."""
    entered = (config.input_size,) + config.retention[:3]
    vina, gnina, boltzina, boltz2 = config.retention
    boltzina_seconds = config.boltz2_seconds_per_compound / config.boltzina_speedup_upper_bound
    gnina_gpu_hours = (
        gnina * config.gnina_gpu_hours_per_compound
        if config.gnina_gpu_hours_per_compound is not None
        else None
    )
    tier_gpu: dict[TierName, float | None] = {
        "vina": 0.0,
        "gnina": gnina_gpu_hours,
        "boltzina": entered[2] * boltzina_seconds / 3600.0,
        "boltz2": entered[3] * config.boltz2_seconds_per_compound / 3600.0,
    }
    known = sum(value for value in tier_gpu.values() if value is not None)
    total = known if all(value is not None for value in tier_gpu.values()) else None
    budget_passed = None if total is None else total <= config.gpu_hour_budget
    budget_status = (
        "estimate_incomplete"
        if total is None
        else "estimate_within_budget"
        if budget_passed
        else "estimate_over_budget"
    )
    tiers = (
        CascadeTier(
            "vina",
            entered[0],
            vina,
            0.0,
            None,
            True,
            "no_gpu",
            "Vina tier is configured as CPU-only; wall-clock cost is not measured",
        ),
        CascadeTier(
            "gnina",
            entered[1],
            gnina,
            gnina_gpu_hours,
            None,
            False,
            "unavailable" if gnina_gpu_hours is None else "derived_estimate",
            "GNINA GPU-hour cost is unknown"
            if gnina_gpu_hours is None
            else "configured per-compound estimate multiplied by tier input count",
        ),
        CascadeTier(
            "boltzina",
            entered[2],
            boltzina,
            tier_gpu["boltzina"],
            entered[2] * boltzina_seconds,
            False,
            "derived_estimate",
            "optimistic lower-bound estimate from Boltz-2 seconds / claimed maximum speedup",
        ),
        CascadeTier(
            "boltz2",
            entered[3],
            boltz2,
            tier_gpu["boltz2"],
            entered[3] * config.boltz2_seconds_per_compound,
            False,
            "derived_estimate",
            "derived from configured seconds per compound; not measured runtime",
        ),
    )
    full = config.input_size * config.boltz2_seconds_per_compound / 3600.0
    return CascadeResult(
        tiers=tiers,
        total_gpu_hours=total,
        known_gpu_hour_estimate=known,
        budget_passed=budget_passed,
        budget_status=budget_status,
        full_boltz2_gpu_hours=full,
    )


def summarize_cascade_telemetry(
    config: CascadeConfig,
    records: tuple[CascadeTierTelemetry, ...],
) -> dict[str, object]:
    """Validate an explicit record for every tier and sum actual GPU-hour observations.

    The result is incomplete if any tier was skipped or unavailable; no estimated cost is
    substituted for a missing measurement, and incomplete execution cannot pass the budget.
    """
    expected_names: tuple[TierName, ...] = ("vina", "gnina", "boltzina", "boltz2")
    by_name = {record.name: record for record in records}
    if len(by_name) != len(records):
        raise ValueError("cascade telemetry contains duplicate tier records")
    if set(by_name) != set(expected_names):
        raise ValueError("cascade telemetry must contain exactly the configured tiers")
    missing = [name for name in expected_names if name not in by_name]
    if missing:
        raise ValueError(f"cascade telemetry must record every tier; missing {missing}")
    next_entered = config.input_size
    upstream_complete = True
    for index, name in enumerate(expected_names):
        record = by_name[name]
        if record.status not in ("completed", "unavailable", "skipped"):
            raise ValueError(f"{name} telemetry has an invalid status")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (record.entered, record.retained)
        ):
            raise ValueError(f"{name} telemetry compound counts must be integers")
        if record.entered != next_entered:
            raise ValueError(f"{name} telemetry entered count does not match the cascade plan")
        if record.retained < 0 or record.retained > record.entered:
            raise ValueError(f"{name} telemetry retained count is invalid")
        if record.retained > config.retention[index]:
            raise ValueError(f"{name} telemetry retained count exceeds configured retention")
        if not upstream_complete and record.status != "skipped":
            raise ValueError(f"{name} cannot run after an unavailable or skipped upstream tier")
        if record.status == "completed":
            if record.gpu_hours is None or record.wall_clock_seconds is None:
                raise ValueError(f"completed {name} tier requires measured GPU hours and wall time")
            if (
                not math.isfinite(record.gpu_hours)
                or record.gpu_hours < 0.0
                or not math.isfinite(record.wall_clock_seconds)
                or record.wall_clock_seconds < 0.0
            ):
                raise ValueError(
                    f"completed {name} telemetry must contain finite non-negative measurements"
                )
            next_entered = record.retained
        else:
            if not record.reason or not record.reason.strip():
                raise ValueError(f"{record.status} {name} tier requires an explicit reason")
            if record.retained != 0:
                raise ValueError(
                    f"unavailable or skipped {name} tier cannot claim retained compounds"
                )
            upstream_complete = False
            next_entered = 0

    complete = all(by_name[name].status == "completed" for name in expected_names)
    total = sum(float(by_name[name].gpu_hours) for name in expected_names) if complete else None
    passed = None if total is None else total <= config.gpu_hour_budget
    return {
        "complete": complete,
        "tier_order": list(expected_names),
        "tiers": [
            {
                "name": name,
                "entered": by_name[name].entered,
                "retained": by_name[name].retained,
                "status": by_name[name].status,
                "gpu_hours": by_name[name].gpu_hours,
                "wall_clock_seconds": by_name[name].wall_clock_seconds,
                "reason": by_name[name].reason,
            }
            for name in expected_names
        ],
        "total_gpu_hours": total,
        "budget_passed": passed,
        "budget_status": (
            "measured_incomplete"
            if total is None
            else "measured_within_budget"
            if passed
            else "measured_over_budget"
        ),
    }
