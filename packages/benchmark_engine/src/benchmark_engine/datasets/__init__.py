"""Dataset catalog, curation and provenance (ticket 09, spec §3).

Invariant: no value is invented. Unknown values are the literal ``[NEEDS VERIFICATION]``,
which is a schema-valid state that blocks redistribution but not internal evaluation.
"""

from benchmark_engine.datasets.catalog import (
    CATALOG_PATH,
    DatasetEntry,
    freeze_entry,
    load_catalog,
    may_redistribute,
    may_use_internally,
    save_catalog,
)
from benchmark_engine.datasets.curation import (
    CensoredMeasurementError,
    EgfrLabel,
    Measurement,
    label_egfr,
    load_egfr_csv,
    parse_measurement,
)

__all__ = [
    "CATALOG_PATH",
    "CensoredMeasurementError",
    "DatasetEntry",
    "EgfrLabel",
    "Measurement",
    "freeze_entry",
    "label_egfr",
    "load_catalog",
    "load_egfr_csv",
    "may_redistribute",
    "may_use_internally",
    "parse_measurement",
    "save_catalog",
]
