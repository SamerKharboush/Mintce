"""Calibration job: emit ``alpha, w*, d*, s*`` from validation data (spec §4.4, §9).

Invariant: every threshold is a measured output of this job on a held-out validation
set. No scientific cutoff is a source constant. The job selects the smallest candidate
alpha whose accepted-set, shift-weighted empirical coverage reaches ``1-alpha`` and
whose risk-at-coverage is at or below the caller's target. Infeasible inputs raise;
the job never silently reports a threshold that fails the constraints.

Coverage intervals and aggregates use the project bootstrap helper; classification
risk-at-coverage uses the project risk-coverage curve (now weighted-capable).

Alpha is allocated across the independent acceptance gates (predictor, nearest-neighbour
AD, training-density AD, disagreement) so their intersection still targets ``1-alpha``.
A single shared ``1-alpha`` quantile at each gate would multiply failure probabilities
and silently under-cover — the same class of error this phase exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trustbioeval.conformal._quantile import weighted_quantile
from trustbioeval.risk_coverage import risk_coverage_curve
from trustbioeval.statistics.bootstrap import bootstrap_ci


@dataclass(frozen=True)
class CalibrationSet:
    """Calibration nonconformity scores and their shift weights."""

    scores: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class ValidationSet:
    """Held-out data used to choose thresholds. No training or test labels enter."""

    scores: np.ndarray
    weights: np.ndarray
    labels: np.ndarray
    half_widths: np.ndarray
    disagreements: np.ndarray
    nearest_similarities: np.ndarray
    mean_similarities: np.ndarray
    probabilities: np.ndarray | None = None
    errors: np.ndarray | None = None


@dataclass(frozen=True)
class CalibrationThresholds:
    """Outputs to record in the model card. Invariant: all values measured, not literals."""

    alpha: float
    w_star: float
    d_star: float
    s_star: float
    s_out: float
    s_distribution: float
    score_quantile: float
    coverage: float
    coverage_ci: tuple[float, float]
    risk: float
    risk_ci: tuple[float, float]
    risk_target: float
    n_calibration: int
    n_validation: int

    def to_dict(self) -> dict[str, object]:
        """Serialisable model-card record; every field is a measured output."""
        return {
            "alpha": self.alpha,
            "w_star": self.w_star,
            "d_star": self.d_star,
            "s_star": self.s_star,
            "s_out": self.s_out,
            "s_distribution": self.s_distribution,
            "score_quantile": self.score_quantile,
            "coverage": self.coverage,
            "coverage_ci_low": self.coverage_ci[0],
            "coverage_ci_high": self.coverage_ci[1],
            "risk": self.risk,
            "risk_ci_low": self.risk_ci[0],
            "risk_ci_high": self.risk_ci[1],
            "risk_target": self.risk_target,
            "n_calibration": self.n_calibration,
            "n_validation": self.n_validation,
        }


def _array(values: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array")
    return x


def _risk_at_coverage(labels: np.ndarray, probabilities: np.ndarray, weights: np.ndarray, coverage: float) -> float:
    coverages, risks = risk_coverage_curve(labels, probabilities, n_points=100, weights=weights)
    idx = min(int(np.searchsorted(coverages, coverage, side="left")), len(coverages) - 1)
    return float(risks[idx])


def calibrate_thresholds(
    *,
    calibration: CalibrationSet,
    validation: ValidationSet,
    task: str,
    risk_target: float,
    alpha_candidates: np.ndarray | None = None,
    coverage_tolerance: float = 0.01,
    n_bootstrap: int = 1_000,
    seed: int = 42,
) -> CalibrationThresholds:
    """Choose thresholds on validation data to satisfy coverage and risk constraints.

    Invariant: ``alpha`` is the smallest candidate meeting both constraints, so the job
    prefers retaining predictions over needless abstention. Weights are applied to
    coverage, to risk-coverage and to every threshold quantile. The finite-sample
    tolerance is a numerical allowance for discretisation, not a scientific cutoff; it
    is reported through the achieved coverage in the returned record.

    Parameters
    ----------
    task : ``"classification"`` or ``"regression"``.
    risk_target : maximum accepted-set risk, supplied by the caller (model card policy).
    alpha_candidates : search grid; defaults to 0.05..0.30 in steps of 0.01. This is a
        search space, never the emitted threshold.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task must be 'classification' or 'regression'")
    target_risk = float(risk_target)
    if not np.isfinite(target_risk) or target_risk < 0.0:
        raise ValueError("risk_target must be finite and non-negative")
    tol = float(coverage_tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("coverage_tolerance must be finite and non-negative")

    cal_scores = _array(calibration.scores, "calibration.scores")
    cal_weights = _array(calibration.weights, "calibration.weights")
    if len(cal_scores) != len(cal_weights):
        raise ValueError("calibration scores and weights differ in length")

    val_scores = _array(validation.scores, "validation.scores")
    w = _array(validation.weights, "validation.weights")
    half_widths = _array(validation.half_widths, "validation.half_widths")
    disagreements = _array(validation.disagreements, "validation.disagreements")
    nearest = _array(validation.nearest_similarities, "validation.nearest_similarities")
    mean_sim = _array(validation.mean_similarities, "validation.mean_similarities")
    labels = _array(validation.labels, "validation.labels")
    n = len(val_scores)
    if not all(len(a) == n for a in (w, half_widths, disagreements, nearest, mean_sim, labels)):
        raise ValueError("all validation arrays must have the same length")
    if np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("validation weights must be finite, non-negative and not all zero")

    probs: np.ndarray | None = None
    errors: np.ndarray | None = None
    if task == "classification":
        if validation.probabilities is None:
            raise ValueError("classification calibration needs validation probabilities")
        probs = _array(validation.probabilities, "validation.probabilities")
        if len(probs) != n:
            raise ValueError("validation probabilities differ in length")
    else:
        if validation.errors is None:
            raise ValueError("regression calibration needs validation errors")
        errors = _array(validation.errors, "validation.errors")
        if len(errors) != n:
            raise ValueError("validation errors differ in length")

    candidates = (
        np.linspace(0.05, 0.30, 26)
        if alpha_candidates is None
        else np.asarray(alpha_candidates, dtype=float)
    )
    if candidates.ndim != 1 or candidates.size == 0 or not np.all(np.isfinite(candidates)):
        raise ValueError("alpha_candidates must be a non-empty finite 1-D array")
    if np.any(candidates <= 0.0) or np.any(candidates >= 1.0):
        raise ValueError("alpha candidates must lie in (0, 1)")

    n_gates = 4  # predictor, nearest similarity, training density, disagreement
    for alpha in sorted(candidates):
        a = float(alpha)
        gate_alpha = a / n_gates
        q = weighted_quantile(cal_scores, cal_weights, 1.0 - gate_alpha, finite_sample_correction=True)
        w_star = weighted_quantile(half_widths, w, 1.0 - gate_alpha, finite_sample_correction=True)
        d_star = weighted_quantile(disagreements, w, 1.0 - gate_alpha, finite_sample_correction=True)
        s_star = weighted_quantile(nearest, w, a, finite_sample_correction=True)
        s_out = weighted_quantile(nearest, w, gate_alpha, finite_sample_correction=True)
        s_dist = weighted_quantile(mean_sim, w, gate_alpha, finite_sample_correction=True)

        predictor_ok = val_scores <= q if task == "classification" else half_widths <= w_star
        accepted = (
            predictor_ok
            & (nearest >= s_out)
            & (mean_sim >= s_dist)
            & (disagreements <= d_star)
        )
        weight_total = float(w.sum())
        coverage = float(np.sum(w[accepted]) / weight_total)
        if task == "classification":
            assert probs is not None
            risk = _risk_at_coverage(labels, probs, w, coverage)
        else:
            assert errors is not None
            accepted_weight = float(w[accepted].sum())
            risk = float(np.sum(w[accepted] * errors[accepted]) / accepted_weight) if accepted_weight else float("inf")

        if coverage + tol < 1.0 - a or risk > target_risk:
            continue

        cov_contrib = w * accepted / weight_total
        _, cov_lo, cov_hi = bootstrap_ci(
            cov_contrib, n_bootstrap=n_bootstrap, seed=seed
        )
        accepted_weight = float(w[accepted].sum())
        # Regression risk uses absolute errors supplied by the caller; classification
        # risk-at-coverage is curve-derived and bootstrapped from its 0/1 errors.
        if task == "classification":
            preds = (probs >= 0.5).astype(float)  # type: ignore[union-attr]
            err = np.abs(preds - labels)
        else:
            err = np.abs(errors)  # type: ignore[arg-type]
        risk_contrib = w * accepted * err / accepted_weight if accepted_weight else np.zeros(n)
        _, risk_lo, risk_hi = bootstrap_ci(risk_contrib, n_bootstrap=n_bootstrap, seed=seed)

        return CalibrationThresholds(
            alpha=a,
            w_star=float(w_star),
            d_star=float(d_star),
            s_star=float(s_star),
            s_out=float(s_out),
            s_distribution=float(s_dist),
            score_quantile=float(q),
            coverage=coverage,
            coverage_ci=(float(cov_lo), float(cov_hi)),
            risk=float(risk),
            risk_ci=(float(risk_lo), float(risk_hi)),
            risk_target=target_risk,
            n_calibration=len(cal_scores),
            n_validation=n,
        )

    raise ValueError(
        f"no alpha in the supplied grid satisfies coverage >= 1-alpha and risk <= {target_risk}"
    )
