from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PoseValidation:
    redocking_rmsd: float
    posebusters_passed: bool | None
    clashes: int | None = None
    chemistry_valid: bool | None = None
    symmetry_corrected: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.redocking_rmsd) or self.redocking_rmsd < 0:
            raise ValueError("RMSD must be finite and non-negative")
        if self.clashes is not None and (
            isinstance(self.clashes, bool) or not isinstance(self.clashes, int)
        ):
            raise ValueError("clash count must be an integer or unavailable")
        if self.clashes is not None and self.clashes < 0:
            raise ValueError("clash count must be non-negative")
        if self.posebusters_passed is not None and not isinstance(self.posebusters_passed, bool):
            raise ValueError("PoseBusters result must be true, false, or unavailable")
        if self.chemistry_valid is not None and not isinstance(self.chemistry_valid, bool):
            raise ValueError("chemical-validity result must be true, false, or unavailable")
        if not isinstance(self.symmetry_corrected, bool):
            raise ValueError("symmetry_corrected must be a boolean")

    @property
    def rejection_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if not self.symmetry_corrected:
            reasons.append("symmetry_corrected_rmsd_unavailable")
        if self.redocking_rmsd >= 2.0:
            reasons.append("redocking_rmsd_not_below_2_angstrom")
        if self.posebusters_passed is None:
            reasons.append("posebusters_result_unavailable")
        elif not self.posebusters_passed:
            reasons.append("posebusters_failed")
        if self.clashes is None:
            reasons.append("clash_count_unavailable")
        elif self.clashes != 0:
            reasons.append("pose_has_clashes")
        if self.chemistry_valid is None:
            reasons.append("chemical_validity_unavailable")
        elif not self.chemistry_valid:
            reasons.append("pose_chemistry_invalid")
        return tuple(reasons)

    @property
    def accepted(self) -> bool:
        return not self.rejection_reasons
