from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PoseValidation:
    redocking_rmsd: float
    posebusters_passed: bool
    clashes: int = 0
    chemistry_valid: bool = True

    def __post_init__(self) -> None:
        if self.redocking_rmsd < 0:
            raise ValueError("RMSD must be non-negative")
        if self.clashes < 0:
            raise ValueError("clash count must be non-negative")

    @property
    def accepted(self) -> bool:
        return (
            self.redocking_rmsd < 2.0
            and self.posebusters_passed
            and self.clashes == 0
            and self.chemistry_valid
        )
