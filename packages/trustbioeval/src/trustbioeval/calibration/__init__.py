"""Calibration stack (spec §4.3, §4.4): temperature scaling and the threshold job."""

from trustbioeval.calibration.temperature import TemperatureScale, fit_temperature
from trustbioeval.calibration.job import (
    CalibrationSet,
    CalibrationThresholds,
    ValidationSet,
    calibrate_thresholds,
)

__all__ = [
    "CalibrationSet",
    "CalibrationThresholds",
    "TemperatureScale",
    "ValidationSet",
    "calibrate_thresholds",
    "fit_temperature",
]
