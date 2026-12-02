"""Falsification experiment for the project's central claim (plan.md Phase 5 gate).

The scenario is fixed and seeded. Ground truth is a single conditional model in both
calibration and test regions; only the feature distribution moves. That is covariate
shift by construction, not label relabelling. The test prints the measured numbers so
the report cannot substitute a figure from the research brief.

Tolerance: ``COVERAGE_TOLERANCE = 0.01``. A finite-sample conformal quantile is a step
function; with n=2000 the Monte-Carlo error on coverage is around 0.007 and the
weighted rank correction is discrete. One percentage point is a noise allowance, not a
scientific cutoff; the achieved coverages are printed alongside it.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from trustbioeval.conformal import (
    WeightedConformal,
    classification_sets,
    kmm_weights,
    regression_intervals,
    weighted_quantile,
)

ALPHA = 0.10
NOMINAL = 1.0 - ALPHA
COVERAGE_TOLERANCE = 0.01


def test_weighted_quantile_matches_hand_computed_value() -> None:
    """Tiny example: scores [1,2,3,4], weights [1,2,1,0], level 0.75.

    Cumulative mass: 1 -> 0.25, 2 -> 0.75, 3 -> 1.00, 4 -> 1.00 (weight zero).
    The smallest score reaching 0.75 is 2. Unweighted linear interpolation would give
    3.25 and multiplying scores by weights would give a different answer entirely.
    """
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.array([1.0, 2.0, 1.0, 0.0])
    expected = 2.0
    computed = weighted_quantile(scores, weights, 0.75)
    print(f"\nWEIGHTED QUANTILE hand={expected:.4f} computed={computed:.4f}")
    print(f"WEIGHTED QUANTILE unweighted_np_quantile={np.quantile(scores, 0.75):.4f}")
    assert computed == expected
    assert computed != np.quantile(scores, 0.75)


def _regression_fixture() -> dict[str, object]:
    rng = np.random.default_rng(20261126)

    def draw_x(n: int, mean: float) -> np.ndarray:
        return rng.normal(mean, 1.0, size=n)

    def draw_y(x: np.ndarray) -> np.ndarray:
        sigma = 0.35 * np.exp(0.6 * x)
        return 1.0 + 0.7 * x + sigma * rng.normal(size=len(x))

    x_train = draw_x(800, 0.0)
    y_train = draw_y(x_train)
    model = LinearRegression().fit(x_train.reshape(-1, 1), y_train)

    x_cal = draw_x(2000, 0.0)
    y_cal = draw_y(x_cal)
    x_shift = draw_x(2000, 1.0)
    y_shift = draw_y(x_shift)

    cal_scores = np.abs(y_cal - model.predict(x_cal.reshape(-1, 1)))
    shift_pred = model.predict(x_shift.reshape(-1, 1))

    # Exchangeable arm, drawn after the shifted arm from the same RNG stream.
    x_ex = draw_x(2000, 0.0)
    y_ex = draw_y(x_ex)
    ex_pred = model.predict(x_ex.reshape(-1, 1))

    return {
        "model": model,
        "x_cal": x_cal,
        "y_cal": y_cal,
        "cal_scores": cal_scores,
        "x_shift": x_shift,
        "shift_pred": shift_pred,
        "y_shift": y_shift,
        "x_ex": x_ex,
        "ex_pred": ex_pred,
        "y_ex": y_ex,
    }


def test_regression_shift_falsification() -> None:
    """Baseline under-covers under shift; weighted conformal restores nominal coverage."""
    fx = _regression_fixture()
    cal_scores: np.ndarray = fx["cal_scores"]  # type: ignore[assignment]
    shift_pred: np.ndarray = fx["shift_pred"]  # type: ignore[assignment]
    y_shift: np.ndarray = fx["y_shift"]  # type: ignore[assignment]
    ex_pred: np.ndarray = fx["ex_pred"]  # type: ignore[assignment]
    y_ex: np.ndarray = fx["y_ex"]  # type: ignore[assignment]
    x_cal: np.ndarray = fx["x_cal"]  # type: ignore[assignment]

    # Density ratio uses FEATURES only: no test labels or predictions enter it.
    x_shift: np.ndarray = fx["x_shift"]  # type: ignore[assignment]
    x_ex: np.ndarray = fx["x_ex"]  # type: ignore[assignment]
    w_shift = kmm_weights(x_cal.reshape(-1, 1), x_shift.reshape(-1, 1))
    plain = regression_intervals(cal_scores, shift_pred, ALPHA)
    weighted = WeightedConformal(w_shift).regression_intervals(cal_scores, shift_pred, ALPHA)

    cov_plain_shift = float(np.mean(np.abs(y_shift - shift_pred) <= plain.half_width))
    cov_weighted_shift = float(np.mean(np.abs(y_shift - shift_pred) <= weighted.half_width))

    # Shift-weighted coverage on calibration-like validation data, reweighted to test.
    model: LinearRegression = fx["model"]  # type: ignore[assignment]
    cal_pred = model.predict(x_cal.reshape(-1, 1))
    val_interval = WeightedConformal(w_shift).regression_intervals(cal_scores, cal_pred, ALPHA)
    cov_weighted_val = float(np.sum(w_shift * (cal_scores <= val_interval.half_width)) / w_shift.sum())

    w_ex = kmm_weights(x_cal.reshape(-1, 1), x_ex.reshape(-1, 1))
    plain_ex = regression_intervals(cal_scores, ex_pred, ALPHA)
    weighted_ex = WeightedConformal(w_ex).regression_intervals(cal_scores, ex_pred, ALPHA)
    cov_plain_ex = float(np.mean(np.abs(y_ex - ex_pred) <= plain_ex.half_width))
    cov_weighted_ex = float(np.mean(np.abs(y_ex - ex_pred) <= weighted_ex.half_width))

    print("\nREGRESSION coverage under shift: "
          f"plain={cov_plain_shift:.4f} weighted={cov_weighted_shift:.4f} nominal={NOMINAL:.4f}")
    print(f"REGRESSION shift-weighted validation coverage: {cov_weighted_val:.4f}")
    print("REGRESSION coverage with no shift: "
          f"plain={cov_plain_ex:.4f} weighted={cov_weighted_ex:.4f}")
    print("REGRESSION mean interval width under shift: "
          f"plain={plain.mean_width:.4f} weighted={weighted.mean_width:.4f}")
    print("REGRESSION mean interval width with no shift: "
          f"plain={plain_ex.mean_width:.4f} weighted={weighted_ex.mean_width:.4f}")

    # Gate 1: baseline is materially mis-calibrated under shift (failing arm).
    assert cov_plain_shift <= 0.85
    # Gate 2: weighted arm reaches nominal, both on the shifted test set and on the
    # shift-weighted validation set.
    assert cov_weighted_shift >= NOMINAL - COVERAGE_TOLERANCE
    assert cov_weighted_val >= NOMINAL - COVERAGE_TOLERANCE
    # Gate 3: no shift => weighting must not harm coverage or inflate intervals.
    assert cov_plain_ex >= NOMINAL - COVERAGE_TOLERANCE
    assert cov_weighted_ex >= cov_plain_ex - COVERAGE_TOLERANCE
    assert weighted_ex.mean_width <= plain_ex.mean_width * 1.15
    # Gate 4: width trade-off is visible, not hidden behind the coverage number.
    assert weighted.mean_width > plain.mean_width


def _classification_fixture() -> dict[str, object]:
    rng = np.random.default_rng(731)

    def draw_x(n: int, mean: float) -> np.ndarray:
        return rng.normal(mean, 0.6, size=n)

    def draw_y(x: np.ndarray) -> np.ndarray:
        return rng.binomial(1, 1.0 / (1.0 + np.exp(-2.5 * x)))

    x_train = draw_x(1200, 1.2)
    y_train = draw_y(x_train)
    model = LogisticRegression().fit(x_train.reshape(-1, 1), y_train)

    x_cal = draw_x(2000, 1.2)
    y_cal = draw_y(x_cal)
    x_shift = draw_x(2000, 0.2)
    y_shift = draw_y(x_shift)
    p_cal = model.predict_proba(x_cal.reshape(-1, 1))
    p_shift = model.predict_proba(x_shift.reshape(-1, 1))

    x_ex = draw_x(2000, 1.2)
    y_ex = draw_y(x_ex)
    p_ex = model.predict_proba(x_ex.reshape(-1, 1))

    return {
        "x_cal": x_cal,
        "y_cal": y_cal,
        "p_cal": p_cal,
        "x_shift": x_shift,
        "y_shift": y_shift,
        "p_shift": p_shift,
        "x_ex": x_ex,
        "y_ex": y_ex,
        "p_ex": p_ex,
    }


def _set_coverage(sets: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(sets[np.arange(len(labels)), labels]))


def test_classification_shift_falsification() -> None:
    """Same control, classification sets: baseline under-covers, weighted arm does not."""
    fx = _classification_fixture()
    x_cal: np.ndarray = fx["x_cal"]  # type: ignore[assignment]
    y_cal: np.ndarray = fx["y_cal"]  # type: ignore[assignment]
    p_cal: np.ndarray = fx["p_cal"]  # type: ignore[assignment]
    x_shift: np.ndarray = fx["x_shift"]  # type: ignore[assignment]
    y_shift: np.ndarray = fx["y_shift"]  # type: ignore[assignment]
    p_shift: np.ndarray = fx["p_shift"]  # type: ignore[assignment]
    y_ex: np.ndarray = fx["y_ex"]  # type: ignore[assignment]
    p_ex: np.ndarray = fx["p_ex"]  # type: ignore[assignment]

    w_shift = kmm_weights(x_cal.reshape(-1, 1), x_shift.reshape(-1, 1))
    plain = classification_sets(y_cal, p_cal, p_shift, (0, 1), ALPHA)
    weighted = WeightedConformal(w_shift).classification_sets(y_cal, p_cal, p_shift, (0, 1), ALPHA)
    cov_plain_shift = _set_coverage(plain, y_shift)
    cov_weighted_shift = _set_coverage(weighted, y_shift)
    val_sets = WeightedConformal(w_shift).classification_sets(y_cal, p_cal, p_cal, (0, 1), ALPHA)
    cov_weighted_val = float(np.sum(w_shift * val_sets[np.arange(len(y_cal)), y_cal]) / w_shift.sum())

    x_ex: np.ndarray = fx["x_ex"]  # type: ignore[assignment]
    w_ex = kmm_weights(x_cal.reshape(-1, 1), x_ex.reshape(-1, 1))
    plain_ex = classification_sets(y_cal, p_cal, p_ex, (0, 1), ALPHA)
    weighted_ex = WeightedConformal(w_ex).classification_sets(y_cal, p_cal, p_ex, (0, 1), ALPHA)
    cov_plain_ex = _set_coverage(plain_ex, y_ex)
    cov_weighted_ex = _set_coverage(weighted_ex, y_ex)

    plain_width = float(plain.mean())
    weighted_width = float(weighted.mean())
    plain_ex_width = float(plain_ex.mean())
    weighted_ex_width = float(weighted_ex.mean())

    print("\nCLASSIFICATION coverage under shift: "
          f"plain={cov_plain_shift:.4f} weighted={cov_weighted_shift:.4f} nominal={NOMINAL:.4f}")
    print(f"CLASSIFICATION shift-weighted validation coverage: {cov_weighted_val:.4f}")
    print("CLASSIFICATION coverage with no shift: "
          f"plain={cov_plain_ex:.4f} weighted={cov_weighted_ex:.4f}")
    print("CLASSIFICATION mean set size (2 = both labels) under shift: "
          f"plain={plain_width:.4f} weighted={weighted_width:.4f}")
    print("CLASSIFICATION mean set size with no shift: "
          f"plain={plain_ex_width:.4f} weighted={weighted_ex_width:.4f}")

    assert cov_plain_shift <= 0.85
    assert cov_weighted_shift >= NOMINAL - COVERAGE_TOLERANCE
    assert cov_weighted_val >= NOMINAL - COVERAGE_TOLERANCE
    assert cov_plain_ex >= NOMINAL - COVERAGE_TOLERANCE
    assert cov_weighted_ex >= cov_plain_ex - COVERAGE_TOLERANCE
    assert weighted_ex_width <= plain_ex_width * 1.15
    # Under shift the weighted set must grow; a method that keeps the tiny baseline
    # set while claiming coverage is not credible.
    assert weighted_width > plain_width
