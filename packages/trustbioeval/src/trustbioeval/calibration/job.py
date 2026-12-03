"""Calibration job: emit ``alpha, w*, d*, s*`` from validation data (spec §4.4, §9).

Invariant: every threshold is a measured output of this job on a held-out validation
set. No scientific cutoff is a source constant. The job selects the smallest candidate
alpha whose accepted-set, shift-weighted empirical coverage reaches ``1-alpha`` and
whose risk-at-coverage is at or below the caller's target. Infeasible inputs raise;
the job never silently reports a threshold that fails the constraints.

Risk is measured **on the accepted set itself**: the weighted error of the compounds
the gates admit. It is not read off a confidence-ranked risk-coverage curve at a
matching scalar coverage — a curve indexed by confidence answers a different question
(greedy confidence ordering) than the abstention gate (nonconformity + AD +
disagreement), and equality of the two coverage numbers does not imply equality of the
two error sets. The accepted mask is exactly the public abstention decision:
``not abstain`` under :func:`trustbioeval.abstention.classification_decision` /
:func:`trustbioeval.abstention.regression_decision` with these thresholds, where the
domain ``out`` status comes from :class:`trustbioeval.applicability.DomainThresholds`
built from ``s_star, s_out, s_distribution``.

Alpha is allocated across the independent acceptance gates (predictor, nearest-neighbour
AD, training-density AD, disagreement) so their intersection still targets ``1-alpha``.
A single shared ``1-alpha`` quantile at each gate would multiply failure probabilities
and silently under-cover — the same class of error this phase exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trustbioeval.abstention import classification_decision, regression_decision
from trustbioeval.applicability import DomainThresholds
from trustbioeval.conformal._quantile import weighted_quantile
from trustbioeval.metrics._validation import validate_labels, validate_probabilities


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
    coverage_tolerance: float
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
            "coverage_tolerance": self.coverage_tolerance,
            "n_calibration": self.n_calibration,
            "n_validation": self.n_validation,
        }


def _array(values: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array")
    return x


def _weights(values: np.ndarray, name: str) -> np.ndarray:
    """Importance weights: finite, non-negative, with positive total mass.

    Invariant: a silent fallback to uniform weights would invalidate every coverage
    claim downstream, so a bad weight vector is a loud error here.
    """
    w = _array(values, name)
    if np.any(w < 0.0):
        raise ValueError(f"{name} must be non-negative (negative importance weight has no meaning)")
    if float(w.sum()) <= 0.0:
        raise ValueError(f"{name} must have positive total mass")
    return w


def _nonnegative(values: np.ndarray, name: str) -> np.ndarray:
    """Magnitude arrays (half-widths, disagreements, absolute errors)."""
    x = _array(values, name)
    if np.any(x < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return x


def _unit_interval(values: np.ndarray, name: str) -> np.ndarray:
    """Similarities, which by the Tanimoto contract lie in [0, 1]."""
    x = _array(values, name)
    if np.any(x < 0.0) or np.any(x > 1.0):
        raise ValueError(f"{name} must lie in [0, 1] (Tanimoto similarity contract)")
    return x


def _weighted_ratio_ci(
    numerator_values: np.ndarray,
    denominator_weights: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    """Bootstrap a paired weighted ratio without changing its denominator semantics."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    rng = np.random.default_rng(seed)
    n = len(numerator_values)
    estimates = np.empty(n_bootstrap, dtype=float)
    for draw in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        denominator = float(denominator_weights[indices].sum())
        if denominator <= 0.0:
            raise ValueError(
                "bootstrap draw has zero denominator weight; confidence interval is undefined"
            )
        estimates[draw] = float(numerator_values[indices].sum()) / denominator
    return (
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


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
    coverage, to risk and to every threshold quantile. The finite-sample tolerance is a
    numerical allowance for discretisation of the weighted-quantile step, not a
    scientific cutoff; it is reported alongside the achieved coverage in the returned
    record.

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
    if not np.isfinite(tol) or not 0.0 <= tol < 1.0:
        raise ValueError("coverage_tolerance must be finite and lie in [0, 1)")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    cal_scores = _array(calibration.scores, "calibration.scores")
    cal_weights = _weights(calibration.weights, "calibration.weights")
    if len(cal_scores) != len(cal_weights):
        raise ValueError("calibration scores and weights differ in length")

    val_scores = _array(validation.scores, "validation.scores")
    w = _weights(validation.weights, "validation.weights")
    half_widths = _nonnegative(validation.half_widths, "validation.half_widths")
    disagreements = _nonnegative(validation.disagreements, "validation.disagreements")
    nearest = _unit_interval(validation.nearest_similarities, "validation.nearest_similarities")
    mean_sim = _unit_interval(validation.mean_similarities, "validation.mean_similarities")
    labels = _array(validation.labels, "validation.labels")
    n = len(val_scores)
    if not all(len(a) == n for a in (w, half_widths, disagreements, nearest, mean_sim, labels)):
        raise ValueError("all validation arrays must have the same length")

    probs: np.ndarray | None = None
    errors: np.ndarray | None = None
    if task == "classification":
        if validation.probabilities is None:
            raise ValueError("classification calibration needs validation probabilities")
        probs = validate_probabilities(np.asarray(validation.probabilities))
        if len(probs) != n:
            raise ValueError("validation probabilities differ in length")
        labels = validate_labels(labels)
        if np.any(val_scores < 0.0) or np.any(val_scores > 1.0):
            raise ValueError("classification nonconformity scores must lie in [0, 1]")
        if np.any(cal_scores < 0.0) or np.any(cal_scores > 1.0):
            raise ValueError("classification calibration scores must lie in [0, 1]")
    else:
        if validation.errors is None:
            raise ValueError("regression calibration needs validation errors")
        errors = _nonnegative(validation.errors, "validation.errors")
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

    # Point-prediction error of every accepted compound; task-specific, alpha-independent.
    if task == "classification":
        assert probs is not None
        err = np.abs((probs >= 0.5).astype(float) - labels)
    else:
        assert errors is not None
        err = np.abs(errors)

    n_gates = 4  # predictor, nearest similarity, training density, disagreement
    weight_total = float(w.sum())
    for alpha in sorted(candidates):
        a = float(alpha)
        gate_alpha = a / n_gates
        q = weighted_quantile(cal_scores, cal_weights, 1.0 - gate_alpha, finite_sample_correction=True)
        w_star = weighted_quantile(half_widths, w, 1.0 - gate_alpha, finite_sample_correction=True)
        d_star = weighted_quantile(disagreements, w, 1.0 - gate_alpha, finite_sample_correction=True)
        s_star = weighted_quantile(nearest, w, a, finite_sample_correction=True)
        s_out = weighted_quantile(nearest, w, gate_alpha, finite_sample_correction=True)
        s_dist = weighted_quantile(mean_sim, w, gate_alpha, finite_sample_correction=True)

        domain_thresholds = DomainThresholds(
            s_in=float(s_star),
            s_out=float(s_out),
            s_distribution=float(s_dist),
        )
        domain_status = np.where(
            (nearest < domain_thresholds.s_out)
            | (mean_sim < domain_thresholds.s_distribution),
            "out",
            np.where(nearest >= domain_thresholds.s_in, "in", "moderate"),
        )
        if task == "classification":
            accepted = np.array(
                [
                    classification_decision(
                        score=float(score),
                        quantile=float(q),
                        domain_status=str(status),
                        disagreement=float(disagreement),
                        d_star=float(d_star),
                    ).verdict
                    != "abstain"
                    for score, status, disagreement in zip(
                        val_scores, domain_status, disagreements
                    )
                ],
                dtype=bool,
            )
        else:
            accepted = np.array(
                [
                    regression_decision(
                        half_width=float(width),
                        w_star=float(w_star),
                        domain_status=str(status),
                        disagreement=float(disagreement),
                        d_star=float(d_star),
                    ).verdict
                    != "abstain"
                    for width, status, disagreement in zip(
                        half_widths, domain_status, disagreements
                    )
                ],
                dtype=bool,
            )
        coverage = float(np.sum(w[accepted]) / weight_total)
        accepted_weight = float(w[accepted].sum())
        # Risk of the accepted compounds themselves, never a curve at equal coverage.
        risk = float(np.sum(w[accepted] * err[accepted]) / accepted_weight) if accepted_weight else float("inf")

        if coverage + tol < 1.0 - a or risk > target_risk:
            continue

        coverage_low, coverage_high = _weighted_ratio_ci(
            w * accepted,
            w,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        risk_low, risk_high = _weighted_ratio_ci(
            w * accepted * err,
            w * accepted,
            n_bootstrap=n_bootstrap,
            seed=seed + 1,
        )

        return CalibrationThresholds(
            alpha=a,
            w_star=float(w_star),
            d_star=float(d_star),
            s_star=float(s_star),
            s_out=float(s_out),
            s_distribution=float(s_dist),
            score_quantile=float(q),
            coverage=coverage,
            coverage_ci=(coverage_low, coverage_high),
            risk=float(risk),
            risk_ci=(risk_low, risk_high),
            risk_target=target_risk,
            coverage_tolerance=tol,
            n_calibration=len(cal_scores),
            n_validation=n,
        )

    raise ValueError(
        f"no alpha in the supplied grid satisfies coverage >= 1-alpha and risk <= {target_risk}"
    )