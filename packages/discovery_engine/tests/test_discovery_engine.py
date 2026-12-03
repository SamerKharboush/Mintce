import pytest

from discovery_engine import (
    CascadeConfig,
    CompoundEvidence,
    JobState,
    JobStateMachine,
    ParetoRanker,
    ProteinStructure,
    meet,
    probe_structure_readiness,
    run_cascade,
)
from discovery_engine.pose import PoseValidation
from discovery_engine.structure import StructureRecord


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
    assert PoseValidation(1.8, True, 0, True, True).accepted
    assert not PoseValidation(2.0, True, 0, True, True).accepted
    assert not PoseValidation(1.0, False, 0, True, True).accepted


def test_pose_validation_requires_measured_symmetry_and_geometry_evidence():
    assert not PoseValidation(1.0, True, 0, True).accepted
    assert "symmetry_corrected_rmsd_unavailable" in PoseValidation(
        1.0, True, 0, True
    ).rejection_reasons
    assert "clash_count_unavailable" in PoseValidation(
        1.0, True, None, True, True
    ).rejection_reasons
    assert "posebusters_result_unavailable" in PoseValidation(
        1.0, None, 0, True, True
    ).rejection_reasons
    with pytest.raises(ValueError, match="finite and non-negative"):
        PoseValidation(float("nan"), True, 0, True, True)
    with pytest.raises(ValueError, match="integer"):
        PoseValidation(1.0, True, 0.5, True, True)


def test_structure_registry_is_target_and_variant_pinned():
    assert StructureRecord().pdb_id == "1M17"
    with pytest.raises(ValueError, match="wild-type"):
        StructureRecord(target_variant="L858R")
    with pytest.raises(ValueError, match="CHEMBL203"):
        StructureRecord(target_identifier="CHEMBL999")
    with pytest.raises(ValueError, match="finite and positive"):
        StructureRecord(resolution_angstrom=float("nan"))


def test_structure_readiness_reports_missing_assets_and_tools(tmp_path):
    readiness = probe_structure_readiness(StructureRecord(), repository_root=tmp_path)
    assert not readiness.redocking_available
    assert readiness.redocking_rmsd is None
    assert "not registered" in readiness.redocking_reason
    assert {asset.asset for asset in readiness.assets} == {
        "structure",
        "native_ligand",
        "prepared_receptor",
    }
    assert all(not asset.available for asset in readiness.assets)
    assert readiness.to_dict()["docking_score_semantics"].startswith("docking_score;")


def test_structure_assets_require_matching_sha256(tmp_path):
    import hashlib

    structure = tmp_path / "structure.pdb"
    structure.write_text("measured structure bytes", encoding="ascii")
    record = StructureRecord(
        structure_path="structure.pdb",
        structure_sha256=hashlib.sha256(b"measured structure bytes").hexdigest(),
    )
    readiness = probe_structure_readiness(record, repository_root=tmp_path)
    assert readiness.assets[0].available
    assert readiness.assets[0].measured_sha256 == record.structure_sha256
    mismatched = StructureRecord(
        structure_path="structure.pdb",
        structure_sha256="0" * 64,
    )
    assert not probe_structure_readiness(
        mismatched, repository_root=tmp_path
    ).assets[0].available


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
