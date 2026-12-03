from __future__ import annotations

import numpy as np
import pytest

from trustbioeval.abstention import classification_decision, regression_decision
from trustbioeval.applicability import DomainThresholds
from trustbioeval.applicability import tanimoto_similarity
from trustbioeval.calibration import (
    CalibrationSet,
    ValidationSet,
    calibrate_thresholds,
    fit_temperature,
)
from trustbioeval.uncertainty import (
    Abstention,
    ApplicabilityDomain,
    PredictionResponse,
    Uncertainty,
)


def _classification_inputs() -> tuple[CalibrationSet, ValidationSet]:
    n = 40
    labels = np.tile([0, 1], n // 2)
    probabilities = np.where(labels == 1, 0.8, 0.2).astype(float)
    scores = 1.0 - np.where(labels == 1, probabilities, 1.0 - probabilities)
    weights = np.linspace(0.5, 1.5, n)
    validation = ValidationSet(
        scores=scores,
        weights=weights,
        labels=labels,
        half_widths=np.full(n, 0.1),
        disagreements=np.linspace(0.01, 0.2, n),
        nearest_similarities=np.linspace(0.4, 0.95, n),
        mean_similarities=np.linspace(0.3, 0.8, n),
        probabilities=probabilities,
    )
    calibration = CalibrationSet(
        scores=np.linspace(0.05, 0.4, n),
        weights=np.ones(n),
    )
    return calibration, validation


def _regression_inputs() -> tuple[CalibrationSet, ValidationSet]:
    n = 40
    errors = np.linspace(0.05, 1.0, n)
    weights = np.linspace(0.5, 1.5, n)
    validation = ValidationSet(
        scores=errors,
        weights=weights,
        labels=np.zeros(n),
        half_widths=errors,
        disagreements=np.linspace(0.01, 0.2, n),
        nearest_similarities=np.linspace(0.4, 0.95, n),
        mean_similarities=np.linspace(0.3, 0.8, n),
        errors=errors,
    )
    calibration = CalibrationSet(
        scores=np.linspace(0.05, 1.0, n),
        weights=np.ones(n),
    )
    return calibration, validation


def test_temperature_scale_is_fitted_and_preserves_probability_order():
    probabilities = np.array([0.1, 0.3, 0.7, 0.9])
    labels = np.array([0, 0, 1, 1])
    scale = fit_temperature(probabilities, labels)
    transformed = scale(probabilities)
    assert np.isfinite(scale.temperature)
    assert scale.temperature > 0.0
    assert np.all(np.diff(transformed) > 0.0)
    assert np.all((transformed >= 0.0) & (transformed <= 1.0))


@pytest.mark.parametrize(
    ("task", "input_builder", "risk_target"),
    [
        ("classification", _classification_inputs, 1.0),
        ("regression", _regression_inputs, 2.0),
    ],
)
def test_calibration_risk_and_coverage_use_the_actual_accepted_set(
    task, input_builder, risk_target
):
    calibration, validation = input_builder()
    thresholds = calibrate_thresholds(
        calibration=calibration,
        validation=validation,
        task=task,
        risk_target=risk_target,
        alpha_candidates=np.array([0.2]),
        coverage_tolerance=0.0,
        n_bootstrap=100,
    )
    domain = DomainThresholds(
        s_in=thresholds.s_star,
        s_out=thresholds.s_out,
        s_distribution=thresholds.s_distribution,
    )
    domain_out = (
        (validation.nearest_similarities < domain.s_out)
        | (validation.mean_similarities < domain.s_distribution)
    )
    domain_status = np.where(
        domain_out,
        "out",
        np.where(validation.nearest_similarities >= domain.s_in, "in", "moderate"),
    )
    if task == "classification":
        decisions = [
            classification_decision(
                score=score,
                quantile=thresholds.score_quantile,
                domain_status=status,
                disagreement=disagreement,
                d_star=thresholds.d_star,
            )
            for score, status, disagreement in zip(
                validation.scores, domain_status, validation.disagreements
            )
        ]
        errors = np.abs(
            (validation.probabilities >= 0.5).astype(float) - validation.labels
        )
    else:
        decisions = [
            regression_decision(
                half_width=width,
                w_star=thresholds.w_star,
                domain_status=status,
                disagreement=disagreement,
                d_star=thresholds.d_star,
            )
            for width, status, disagreement in zip(
                validation.half_widths, domain_status, validation.disagreements
            )
        ]
        errors = validation.errors
    accepted = np.array([decision.verdict != "abstain" for decision in decisions])
    weights = validation.weights
    expected_coverage = float(np.sum(weights[accepted]) / weights.sum())
    expected_risk = float(
        np.sum(weights[accepted] * errors[accepted]) / weights[accepted].sum()
    )
    assert thresholds.coverage == pytest.approx(expected_coverage)
    assert thresholds.risk == pytest.approx(expected_risk)
    assert thresholds.coverage >= 1.0 - thresholds.alpha
    assert thresholds.coverage + thresholds.coverage_tolerance >= 1.0 - thresholds.alpha
    assert thresholds.risk <= risk_target
    assert 0.0 <= thresholds.coverage_ci[0] <= thresholds.coverage_ci[1] <= 1.0
    assert 0.0 <= thresholds.risk_ci[0] <= thresholds.risk_ci[1] <= 1.0


def test_calibration_rejects_bad_weights_alignment_and_bootstrap_count():
    calibration, validation = _classification_inputs()
    with pytest.raises(ValueError, match="non-negative"):
        calibrate_thresholds(
            calibration=CalibrationSet(calibration.scores, -calibration.weights),
            validation=validation,
            task="classification",
            risk_target=1.0,
            alpha_candidates=np.array([0.2]),
        )
    mismatched = ValidationSet(
        scores=validation.scores[:-1],
        weights=validation.weights,
        labels=validation.labels,
        half_widths=validation.half_widths,
        disagreements=validation.disagreements,
        nearest_similarities=validation.nearest_similarities,
        mean_similarities=validation.mean_similarities,
        probabilities=validation.probabilities,
    )
    with pytest.raises(ValueError, match="same length"):
        calibrate_thresholds(
            calibration=calibration,
            validation=mismatched,
            task="classification",
            risk_target=1.0,
        )
    with pytest.raises(ValueError, match="n_bootstrap must be positive"):
        calibrate_thresholds(
            calibration=calibration,
            validation=validation,
            task="classification",
            risk_target=1.0,
            n_bootstrap=0,
        )


def test_calibration_rejects_infeasible_risk_constraint():
    calibration, validation = _regression_inputs()
    impossible = ValidationSet(
        scores=validation.scores,
        weights=validation.weights,
        labels=validation.labels,
        half_widths=np.zeros_like(validation.half_widths),
        disagreements=validation.disagreements,
        nearest_similarities=validation.nearest_similarities,
        mean_similarities=validation.mean_similarities,
        errors=np.ones_like(validation.errors),
    )
    with pytest.raises(ValueError, match="no alpha"):
        calibrate_thresholds(
            calibration=calibration,
            validation=impossible,
            task="regression",
            risk_target=0.0,
            alpha_candidates=np.array([0.2]),
        )


def test_abstention_uses_domain_and_disagreement_gates():
    domain = "out"
    assert classification_decision(
        score=0.1,
        quantile=0.5,
        domain_status=domain,
        disagreement=0.0,
        d_star=0.1,
    ).verdict == "abstain"
    assert regression_decision(
        half_width=0.1,
        w_star=0.5,
        domain_status="in",
        disagreement=0.2,
        d_star=0.1,
    ).verdict == "abstain"
    assert classification_decision(
        score=0.1,
        quantile=0.5,
        domain_status="moderate",
        disagreement=0.0,
        d_star=0.1,
    ).verdict == "caution"


def test_tanimoto_similarity_handles_different_query_and_reference_counts():
    query = np.array([[1, 0, 1]], dtype=np.int8)
    reference = np.array([[1, 0, 0], [1, 1, 1]], dtype=np.int8)
    assert tanimoto_similarity(query, reference).tolist() == [[0.5, 2.0 / 3.0]]


def test_prediction_response_requires_uncertainty_and_abstention():
    required = {
        "compound_id": "cmp-1",
        "endpoint": "egfr_pic50",
        "prediction": 7.0,
        "applicability_domain": ApplicabilityDomain("in", 0.8),
        "model_version": "m1",
        "dataset_version": "d1",
    }
    with pytest.raises(TypeError):
        PredictionResponse(**required)
    response = PredictionResponse(
        **required,
        uncertainty=Uncertainty("weighted_conformal", (6.0, 8.0), 0.9),
        abstention=Abstention("predict", ()),
    )
    payload = response.to_dict()
    assert payload["uncertainty"]["coverage"] == 0.9
    assert payload["abstention"]["verdict"] == "predict"
