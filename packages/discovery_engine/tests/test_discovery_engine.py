import pytest

from discovery_engine import (
    CascadeConfig,
    CascadeTierTelemetry,
    CompoundEvidence,
    JobState,
    JobStateMachine,
    ParetoRanker,
    ProteinStructure,
    evaluate_compound_evidence,
    meet,
    no_safety_claim,
    probe_structure_readiness,
    run_cascade,
    summarize_cascade_telemetry,
    validate_label_key,
)
from discovery_engine.pose import PoseValidation
from discovery_engine.structure import StructureRecord


def test_safety_lattice_never_masks_fail_or_abstention():
    assert meet("fail", "pass", "pass") == "fail"
    assert meet("abstain", "pass", "pass") == "abstain"
    assert meet("caution", "pass", "pass") == "caution"
    assert meet("pass", "pass", "pass") == "pass"
    with pytest.raises(ValueError, match="axis verdicts"):
        meet("invalid", "pass", "pass")


def test_label_key_and_no_safety_claim():
    compound = CompoundEvidence("cmp_1", None, "biochemical_ic50", "pass", "pass", "pass")
    assert not validate_label_key(compound)
    with pytest.raises(ValueError, match="target_variant and assay_type"):
        evaluate_compound_evidence(compound)
    compound = CompoundEvidence("cmp_1", "wild-type", "biochemical_ic50", "fail", "pass", "pass")
    assert validate_label_key(compound)
    assert evaluate_compound_evidence(compound) == "fail"
    ambiguous_key = CompoundEvidence("cmp_5", "WT", "IC50", "pass", "pass", "pass")
    assert not validate_label_key(ambiguous_key)
    with pytest.raises(ValueError, match="target_variant and assay_type"):
        evaluate_compound_evidence(ambiguous_key)
    abstaining = CompoundEvidence(
        "cmp_2", "wild-type", "biochemical_ic50", "abstain", "pass", "pass"
    )
    assert evaluate_compound_evidence(abstaining) == "abstain"
    with pytest.raises(ValueError, match="experimental_evidence"):
        CompoundEvidence(
            "cmp_3",
            "wild-type",
            "biochemical_ic50",
            "pass",
            "pass",
            "pass",
            docking_score=-8.0,
            safe=True,
        )
    experimentally_supported = CompoundEvidence(
        "cmp_4",
        "wild-type",
        "biochemical_ic50",
        "pass",
        "pass",
        "pass",
        experimental_evidence=True,
        promising=True,
    )
    assert no_safety_claim(experimentally_supported)


def test_pdb_and_mutation_validation():
    assert ProteinStructure("1M17").target_variant == "wild-type"
    with pytest.raises(ValueError):
        ProteinStructure("1M17", target_variant="L858R")


def test_cascade_budget_and_retention():
    result = run_cascade(CascadeConfig())
    assert tuple(t.retained for t in result.tiers) == (10_000, 1_000, 300, 50)
    assert result.full_boltz2_gpu_hours > 55.0
    assert result.known_gpu_hour_estimate < result.full_boltz2_gpu_hours
    assert result.total_gpu_hours is None
    assert result.budget_passed is None
    assert result.budget_status == "estimate_incomplete"
    assert result.tiers[1].gpu_hours is None
    assert result.tiers[1].cost_status == "unavailable"
    assert all(t.cost_status != "measured" for t in result.tiers)


def test_cascade_estimate_becomes_complete_only_with_configured_gnina_cost():
    result = run_cascade(CascadeConfig(gnina_gpu_hours_per_compound=0.0001))
    assert result.total_gpu_hours is not None
    assert result.budget_passed is False
    assert result.tiers[1].cost_status == "derived_estimate"
    assert result.to_dict()["gpu_hour_values_are_measured"] is False


def test_cascade_telemetry_requires_every_tier_and_real_measurements():
    config = CascadeConfig()
    incomplete = (
        CascadeTierTelemetry("vina", 10_000, 10_000, "completed", 0.0, 30.0),
        CascadeTierTelemetry("gnina", 10_000, 0, "unavailable", reason="GNINA runtime absent"),
        CascadeTierTelemetry("boltzina", 0, 0, "skipped", reason="upstream unavailable"),
        CascadeTierTelemetry("boltz2", 0, 0, "skipped", reason="upstream unavailable"),
    )
    summary = summarize_cascade_telemetry(config, incomplete)
    assert summary["complete"] is False
    assert summary["total_gpu_hours"] is None
    assert summary["budget_passed"] is None
    with pytest.raises(ValueError, match="configured tiers"):
        summarize_cascade_telemetry(config, incomplete[:-1])
    with pytest.raises(ValueError, match="requires measured"):
        summarize_cascade_telemetry(
            config,
            (
                CascadeTierTelemetry("vina", 10_000, 10_000, "completed", 0.0, 30.0),
                CascadeTierTelemetry("gnina", 10_000, 1_000, "completed", 0.5, 120.0),
                CascadeTierTelemetry("boltzina", 1_000, 300, "completed", 0.5, None),
                CascadeTierTelemetry("boltz2", 300, 50, "skipped", reason="upstream unavailable"),
            ),
        )


def test_cascade_telemetry_follows_actual_retained_counts_and_blocks_skips():
    config = CascadeConfig()
    records = (
        CascadeTierTelemetry("vina", 10_000, 8_000, "completed", 0.0, 30.0),
        CascadeTierTelemetry("gnina", 8_000, 800, "completed", 0.5, 120.0),
        CascadeTierTelemetry("boltzina", 800, 200, "completed", 0.4, 60.0),
        CascadeTierTelemetry("boltz2", 200, 40, "completed", 1.0, 120.0),
    )
    assert summarize_cascade_telemetry(config, records)["complete"] is True
    mismatched = records[:2] + (
        CascadeTierTelemetry("boltzina", 1_000, 200, "completed", 0.4, 60.0),
        records[3],
    )
    with pytest.raises(ValueError, match="entered count"):
        summarize_cascade_telemetry(config, mismatched)


def test_cascade_telemetry_reports_budget_only_from_complete_observations():
    config = CascadeConfig(gpu_hour_budget=3.0)
    records = (
        CascadeTierTelemetry("vina", 10_000, 10_000, "completed", 0.0, 30.0),
        CascadeTierTelemetry("gnina", 10_000, 1_000, "completed", 0.5, 120.0),
        CascadeTierTelemetry("boltzina", 1_000, 300, "completed", 0.4, 60.0),
        CascadeTierTelemetry("boltz2", 300, 50, "completed", 1.0, 120.0),
    )
    summary = summarize_cascade_telemetry(config, records)
    assert summary["complete"] is True
    assert summary["total_gpu_hours"] == pytest.approx(1.9)
    assert summary["budget_passed"] is True


def test_pose_acceptance_is_strict():
    assert PoseValidation(1.8, True, 0, True, True).accepted
    assert not PoseValidation(2.0, True, 0, True, True).accepted
    assert not PoseValidation(1.0, False, 0, True, True).accepted


def test_pose_validation_requires_measured_symmetry_and_geometry_evidence():
    assert not PoseValidation(1.0, True, 0, True).accepted
    assert (
        "symmetry_corrected_rmsd_unavailable"
        in PoseValidation(1.0, True, 0, True).rejection_reasons
    )
    assert (
        "clash_count_unavailable" in PoseValidation(1.0, True, None, True, True).rejection_reasons
    )
    assert (
        "posebusters_result_unavailable"
        in PoseValidation(1.0, None, 0, True, True).rejection_reasons
    )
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
    assert not probe_structure_readiness(mismatched, repository_root=tmp_path).assets[0].available


def test_pareto_has_no_weighted_sum():
    ranker = ParetoRanker(maximize=("potency",), minimize=("uncertainty",))
    front = ranker.rank(
        [
            {"id": 1, "potency": 9.0, "uncertainty": 0.2},
            {"id": 2, "potency": 8.0, "uncertainty": 0.1},
            {"id": 3, "potency": 7.0, "uncertainty": 0.4},
        ]
    )
    assert {row["id"] for row in front} == {1, 2}


def test_job_state_machine():
    machine = JobStateMachine()
    machine.transition(JobState.VALIDATING)
    machine.transition(JobState.STANDARDIZING)
    assert machine.state == JobState.STANDARDIZING
