"""chemops — deterministic chemistry core for the discovery platform.

Holds the spec §3.7 standardisation invariants. Every public function documents the
invariant it preserves. Determinism (invariant 6) is the product, not a nicety.
"""

from chemops.smiles import is_valid_smiles, parse_smiles
from chemops.standardize import (
    STANDARDISATION_VERSION,
    StandardisationPolicy,
    StandardisedRecord,
    standardise,
)

__all__ = [
    "STANDARDISATION_VERSION",
    "StandardisationPolicy",
    "StandardisedRecord",
    "is_valid_smiles",
    "parse_smiles",
    "standardise",
]