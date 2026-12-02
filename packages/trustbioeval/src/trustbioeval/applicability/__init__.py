"""Applicability domain (spec §4.3): nearest-neighbour similarity plus density check."""

from trustbioeval.applicability.domain import (
    ApplicabilityDomain,
    DomainAssessment,
    DomainThresholds,
    tanimoto_similarity,
)

__all__ = ["ApplicabilityDomain", "DomainAssessment", "DomainThresholds", "tanimoto_similarity"]
