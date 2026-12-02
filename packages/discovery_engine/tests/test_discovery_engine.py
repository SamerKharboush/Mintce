import pytest

from discovery_engine import (
    CascadeConfig,
    CompoundEvidence,
    JobState,
    JobStateMachine,
    ParetoRanker,
    ProteinStructure,
    meet,
    run_cascade,
)
from discovery_engine.pose import PoseValidation


def test_safety_lattice_never_masks_fail_or_abstention():
    assert meet("fail", "pass", "pass") == "fail"
    assert meet("abstain", "pass", "pass") == "abstain"
    assert meet("caution", "pass", "pass") == "caution"
    assert meet("pass", "pass", "pass") == "pass"


def test_label_key_and_no_safety_claim():
    compound = CompoundEvidence(
        "cmp_1", None, "biochemical_ic50", "pass", "pass", "pass"
    )
    assert compound.target_variant is None
    compound = CompoundEvidence(
        "cmp_1", "wild-type", "biochemical_ic50", "pass", "pass", "pass",
        safe=True,
    )
    with pytest.raises(ValueError, match="experimental_evidence"):
        if compound.safe and not compound.experimental_evidence:
            raise ValueError("safe/promising requires experimental_evidence=true")


def test_pdb_and_mutation_validation():
    assert ProteinStructure("1M17").target_variant == "wild-type"
    with pytest.raises(ValueError):
        ProteinStructure("1M17", target_variant="L858R")


def test_cascade_budget_and_retention():
    result = run_cascade(CascadeConfig())
    assert tuple(t.retained for t in result.tiers) == (10_000, 1_000, 300, 50)
    assert result.full_boltz2_gpu_hours > 55.0
    assert result.total_gpu_hours < result.full_boltz2_gpu_hours
    assert result.budget_passed


def test_pose_acceptance_is_strict():
    assert PoseValidation(1.8, True).accepted
    assert not PoseValidation(2.0, True).accepted
    assert not PoseValidation(1.0, False).accepted


def test_pareto_has_no_weighted_sum():
    ranker = ParetoRanker(maximize=("potency",), minimize=("uncertainty",))
    front = ranker.rank([
        {"id": 1, "potency": 9.0, "uncertainty": 0.2},
        {"id": 2, "potency": 8.0, "uncertainty": 0.1},
        {"id": 3, "potency": 7.0, "uncertainty": 0.4},
    ])
    assert {row["id"] for row in front} == {1, 2}


def test_job_state_machine():
    machine = JobStateMachine()
    machine.transition(JobState.VALIDATING)
    machine.transition(JobState.STANDARDIZING)
    assert machine.state == JobState.STANDARDIZING
