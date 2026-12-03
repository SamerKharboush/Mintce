from __future__ import annotations

from enum import Enum
from typing import ClassVar


class JobState(str, Enum):
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    STANDARDIZING = "STANDARDIZING"
    PREDICTING = "PREDICTING"
    EVALUATING_RELIABILITY = "EVALUATING_RELIABILITY"
    SELECTING_DOCKING_CANDIDATES = "SELECTING_DOCKING_CANDIDATES"
    DOCKING = "DOCKING"
    POSE_VALIDATION = "POSE_VALIDATION"
    RANKING = "RANKING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ScreenState(str, Enum):
    pass


class JobStateMachine:
    _allowed: ClassVar[dict[JobState, set[JobState]]] = {
        JobState.QUEUED: {JobState.VALIDATING, JobState.CANCELLED},
        JobState.VALIDATING: {JobState.STANDARDIZING, JobState.FAILED, JobState.CANCELLED},
        JobState.STANDARDIZING: {JobState.PREDICTING, JobState.FAILED, JobState.CANCELLED},
        JobState.PREDICTING: {JobState.EVALUATING_RELIABILITY, JobState.FAILED, JobState.CANCELLED},
        JobState.EVALUATING_RELIABILITY: {JobState.SELECTING_DOCKING_CANDIDATES, JobState.FAILED, JobState.CANCELLED},
        JobState.SELECTING_DOCKING_CANDIDATES: {JobState.DOCKING, JobState.COMPLETED_WITH_WARNINGS, JobState.FAILED, JobState.CANCELLED},
        JobState.DOCKING: {JobState.POSE_VALIDATION, JobState.FAILED, JobState.CANCELLED},
        JobState.POSE_VALIDATION: {JobState.RANKING, JobState.FAILED, JobState.CANCELLED},
        JobState.RANKING: {JobState.COMPLETED, JobState.COMPLETED_WITH_WARNINGS, JobState.FAILED, JobState.CANCELLED},
    }

    def __init__(self, state: JobState = JobState.QUEUED) -> None:
        self.state = state

    def transition(self, next_state: JobState) -> JobState:
        if next_state not in self._allowed.get(self.state, set()):
            raise ValueError(f"invalid transition {self.state.value} -> {next_state.value}")
        self.state = next_state
        return self.state
