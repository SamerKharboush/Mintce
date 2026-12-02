from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TierName = Literal["vina", "gnina", "boltzina", "boltz2"]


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

    def __post_init__(self) -> None:
        if self.input_size < 1:
            raise ValueError("input_size must be positive")
        if len(self.retention) != 4:
            raise ValueError("retention must contain four tier values")
        if any(value < 1 for value in self.retention):
            raise ValueError("retention counts must be positive")
        for entering, surviving in zip((self.input_size,) + self.retention[:3], self.retention):
            if surviving > entering:
                raise ValueError("a tier cannot retain more compounds than entered")
        if self.gpu_hour_budget < 0 or self.boltz2_seconds_per_compound <= 0:
            raise ValueError("GPU budget and compound cost must be positive")


@dataclass(frozen=True)
class CascadeBudget:
    tier_gpu_hours: dict[TierName, float]
    total_gpu_hours: float


@dataclass(frozen=True)
class CascadeTier:
    name: TierName
    entered: int
    retained: int
    gpu_hours: float
    wall_clock_seconds: float
    cpu_only: bool = False


@dataclass(frozen=True)
class CascadeResult:
    tiers: tuple[CascadeTier, ...]
    total_gpu_hours: float
    budget_passed: bool
    full_boltz2_gpu_hours: float


def run_cascade(config: CascadeConfig = CascadeConfig()) -> CascadeResult:
    """Calculate the deterministic cost tier and retention cascade."""
    tier0_in = config.input_size
    tier1_in = config.retention[0]
    tier2_in = config.retention[1]
    tier3_in = config.retention[2]

    boltzina_seconds = config.boltz2_seconds_per_compound / config.boltzina_speedup_upper_bound
    tier_gpu = {
        "vina": 0.0,
        "gnina": 0.0,
        "boltzina": tier2_in * boltzina_seconds / 3600.0,
        "boltz2": tier3_in * config.boltz2_seconds_per_compound / 3600.0,
    }
    tiers = (
        CascadeTier("vina", tier0_in, tier1_in, 0.0, 0.0, True),
        CascadeTier("gnina", tier1_in, config.retention[1], 0.0, 0.0),
        CascadeTier("boltzina", tier2_in, config.retention[2], tier_gpu["boltzina"], tier2_in * boltzina_seconds),
        CascadeTier("boltz2", tier3_in, config.retention[3], tier_gpu["boltz2"], tier3_in * config.boltz2_seconds_per_compound),
    )
    total = sum(tier_gpu.values())
    full = config.input_size * config.boltz2_seconds_per_compound / 3600.0
    return CascadeResult(tiers, total, total <= config.gpu_hour_budget, full)
