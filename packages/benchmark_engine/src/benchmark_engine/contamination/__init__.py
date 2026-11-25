"""Trivial-lookup contamination probe (ticket 08). See :mod:`benchmark_engine.contamination.probe`."""

from benchmark_engine.contamination.probe import (
    DEFAULT_LOOKUP_MATCH_TOLERANCE,
    TDC_REFERENCE_STATUS,
    FoldProbeResult,
    LookupMatchRule,
    TrivialLookupProbe,
    run_contamination_probe,
)

__all__ = [
    "DEFAULT_LOOKUP_MATCH_TOLERANCE",
    "TDC_REFERENCE_STATUS",
    "FoldProbeResult",
    "LookupMatchRule",
    "TrivialLookupProbe",
    "run_contamination_probe",
]