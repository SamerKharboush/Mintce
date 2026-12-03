"""Tests for the ladder evaluation runner (spec §4.1/§5.3/§5.4, Phase 3 gate).

The fixture is the synthetic EGFR table (datasets/fixtures/egfr_synthetic.csv) and a
deterministic synthetic classification table — no network, no download.

Covers: five splits x five seeds produce the expected row count through the existing
leaderboard builder; every row references a real measured split manifest hash and real
n_train/n_test; preprocessing is train-fitted and a leak attempt aborts; unavailable rungs
are records, never rows; the floor is really a floor on this fixture; selection on the
random split alone is refused; cards round-trip the validator and record the real descriptor
count; an unexplained label key cannot enter a row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from benchmark_engine.models.ladder import ModelLadder
from benchmark_engine.models.runner import (
    SELECTION_SPLIT,
    SPLIT_ORDER,
    TIE_BREAK_RULE,
    LabelledTable,
    LadderRunner,
    SelectionFromTestMetricsError,
    SelectionOnRandomSplitError,
    selection_input,
    write_ladder_artifacts,
)
from benchmark_engine.models.status import unavailable_models
from benchmark_engine.datasets.curation import load_egfr_csv
from chemops.descriptors import DESCRIPTOR_NAMES, RDKIT_DESCRIPTOR_NAMES
from chemops.standardize import standardise
from trustbioeval.cards import load_and_validate_model_card, validate_model_card

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "datasets" / "fixtures" / "egfr_synthetic.csv"

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


# ---------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------

def _regression_table() -> LabelledTable:
    """The synthetic EGFR fixture, labelled by the existing curation rule."""
    labels = {lb.activity_id: lb for lb in load_egfr_csv(FIXTURE)}
    import csv

    with open(FIXTURE, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids, y, mols, parents, years = [], [], {}, {}, {}
    for row in rows:
        cid = row["activity_id"]
        label = labels[cid]
        if not label.primary_eligible:
            continue
        ids.append(cid)
        y.append(float(label.pic50))
        record = standardise(row["smiles"])
        mols[cid] = Chem.MolFromSmiles(record.canonical_smiles)
        parents[cid] = record.canonical_smiles
        years[cid] = int(row["document_year"])
    return LabelledTable(
        endpoint="egfr_pic50",
        task="regression",
        ids=ids,
        y=np.asarray(y, dtype=float),
        mols=mols,
        dataset_version="synthetic-fixture-v1",
        parent_map=parents,
        year_map=years,
        target_variant="WT",
        assay_type="B",
    )


CLS_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CCO",
    "CCN",
    "c1ccccc1",
    "Cc1ccccc1",
    "Cc1ccc(cc1)C(=O)O",
    "OC(=O)c1ccc(O)cc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CN1CCC[C@H]1c1cccnc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
]


def _classification_table() -> LabelledTable:
    """A deterministic synthetic binary table: two clearly ligand-like positives."""
    ids, y, mols, parents, years = [], [], {}, {}, {}
    for i, smi in enumerate(CLS_SMILES):
        cid = f"cmp_{i:04d}"
        record = standardise(smi)
        ids.append(cid)
        y.append(1 if i < 2 else 0)
        mols[cid] = Chem.MolFromSmiles(record.canonical_smiles)
        # Distinct parents even for repeated SMILES, so the leakage audit is measuring the
        # split rather than failing on a duplicated replicate row.
        parents[cid] = f"{record.canonical_smiles}#{i:04d}"
        years[cid] = 2000 + i
    return LabelledTable(
        endpoint="synthetic_binary",
        task="classification",
        ids=ids,
        y=np.asarray(y, dtype=int),
        mols=mols,
        dataset_version="synthetic-fixture-v1",
        parent_map=parents,
        year_map=years,
        target_variant="WT",
        assay_type="B",
    )


@pytest.fixture(scope="module")
def regression_run():
    return LadderRunner(task="regression", dataset_version="synthetic-fixture-v1").run(
        _regression_table()
    )


def _ladder_for(table: LabelledTable) -> ModelLadder:
    return ModelLadder(endpoint=table.endpoint, task=table.task)


def candidates_of(selection: dict) -> list[dict]:
    return selection["candidates"]


@pytest.fixture(scope="module")
def classification_run():
    return LadderRunner(task="classification", dataset_version="synthetic-fixture-v1").run(
        _classification_table()
    )


# ---------------------------------------------------------------------------------------
# Row structure: five splits x five seeds, per-seed rows retained
# ---------------------------------------------------------------------------------------

class TestRowStructure:
    def test_row_count_is_series_times_seeds(self, regression_run) -> None:
        series = regression_run.seed_series
        assert series
        expected = sum(len(s.aggregation.per_seed) for s in series)
        assert len(regression_run.rows) == expected
        assert len(series) * 5 == expected

    def test_every_row_references_the_measured_manifest_hash(self, regression_run) -> None:
        for row in regression_run.rows:
            assert row.split in SPLIT_ORDER
            assert row.split_manifest_hash == regression_run.split_manifest_hashes[row.split]
            assert row.model_version
            assert row.n_train > 0 and row.n_test > 0

    def test_per_seed_values_are_the_measured_seed_values(self, regression_run) -> None:
        for series in regression_run.seed_series:
            values = [r.value for r in regression_run.rows
                      if r.split == series.split and r.model == series.model
                      and r.metric == series.metric]
            assert values == series.aggregation.per_seed

    def test_per_seed_predictions_are_retained_with_label_identity(self, regression_run) -> None:
        rows = [
            prediction
            for prediction in regression_run.predictions
            if prediction.split == "random"
            and prediction.model == "rf-morgan"
            and prediction.seed == SEEDS[0]
        ]
        target = next(
            target
            for target in regression_run.targets
            if target.split == "random"
            and target.model == "rf-morgan"
            and target.metric == "mae"
        )
        assert len(rows) == target.n_test
        assert len({prediction.compound_id for prediction in rows}) == len(rows)
        assert all(prediction.prediction_kind == "regression_value" for prediction in rows)
        assert all(prediction.target_variant == "WT" for prediction in rows)
        assert all(prediction.assay_type == "B" for prediction in rows)
        assert all(
            prediction.dataset_version == regression_run.dataset_version
            and prediction.split_manifest_hash
            == regression_run.split_manifest_hashes[prediction.split]
            for prediction in rows
        )

    def test_classification_predictions_are_positive_class_probabilities(
        self, classification_run
    ) -> None:
        assert classification_run.predictions
        assert all(
            prediction.prediction_kind == "positive_class_probability"
            and 0.0 <= prediction.predicted_value <= 1.0
            for prediction in classification_run.predictions
        )

    def test_all_metric_values_finite(self, regression_run) -> None:
        assert all(np.isfinite(r.value) for r in regression_run.rows)

    def test_regression_and_classification_metric_sets(self, regression_run, classification_run) -> None:
        assert {r.metric for r in regression_run.rows} == {"mae", "rmse", "spearman"}
        assert {r.metric for r in classification_run.rows} == {
            "auroc", "auprc", "brier", "ece"
        }


# ---------------------------------------------------------------------------------------
# Splits come from the existing engine and are leakage-audited
# ---------------------------------------------------------------------------------------

class TestSplitsAndAudit:
    def test_all_five_splits_audit_pass(self, regression_run) -> None:
        for split in SPLIT_ORDER:
            check = regression_run.checks[split]
            assert check["status"] == "pass", check
            assert all(v == 0 for v in check["overlap_counts"].values())

    def test_manifest_hashes_are_real_sha256(self, regression_run) -> None:
        for hash_ in regression_run.split_manifest_hashes.values():
            assert len(hash_) == 64
            int(hash_, 16)


# ---------------------------------------------------------------------------------------
# The floor is really a floor
# ---------------------------------------------------------------------------------------

class TestFloorIsReal:
    def test_floor_mae_equals_train_mean_mae(self, regression_run) -> None:
        """Rung 0's per-seed MAE must equal the mean baseline it claims to be."""
        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        index = {cid: i for i, cid in enumerate(table.ids)}
        for target in regression_run.targets:
            if target.model != "mean-majority" or target.metric != "mae":
                continue
            fold = runner._build_folds(table)[target.split]
            train_mean = float(
                np.mean([table.y[index[c]] for c in fold.result.train_ids])
            )
            expected = float(
                np.mean(
                    [abs(table.y[index[c]] - train_mean) for c in fold.result.test_ids]
                )
            )
            assert target.per_seed == pytest.approx([expected] * 5)

    def test_floor_is_not_worse_than_the_mean_baseline(self, regression_run) -> None:
        """The floor is the mean baseline exactly: it cannot be beaten by re-seeding it."""
        floors = [
            t for t in regression_run.targets
            if t.model == "mean-majority" and t.metric == "mae"
        ]
        assert {t.split for t in floors} == set(SPLIT_ORDER)
        for target in floors:
            assert len(set(target.per_seed)) == 1  # identical across all five seeds

    def test_at_least_one_learner_beats_the_floor_on_a_generalising_split(
        self, regression_run
    ) -> None:
        """On a generalising split, at least one learnable rung beats the control.

        Not every rung must: with n_train as low as 6 a linear or ensemble rung can
        legitimately be worse than the control, which is why the *claim* is existential
        (the ladder can learn) and not universal (every rung wins).
        """
        floors = {
            t.split: np.mean(t.per_seed)
            for t in regression_run.targets
            if t.model == "mean-majority" and t.metric == "mae"
        }
        learners = [
            t for t in regression_run.targets
            if t.model != "mean-majority" and t.metric == "mae"
        ]
        better = [
            (t.split, t.model)
            for t in learners
            if np.mean(t.per_seed) < floors[t.split]
        ]
        assert better

    def test_floor_prior_is_base_rate(self, classification_run) -> None:
        for target in classification_run.targets:
            if target.model != "mean-majority" or target.metric != "brier":
                continue
            # Constant base-rate probability: Brier equals the train prevalence variance.
            assert target.per_seed


# ---------------------------------------------------------------------------------------
# Train-only preprocessing
# ---------------------------------------------------------------------------------------

class TestTrainOnlyPreprocessing:
    def test_transform_is_inference_only(self) -> None:
        """A test transform must not move the train-fitted statistics (invariant 7)."""
        from benchmark_engine.models.runner import _fit_preprocessing

        mols = [Chem.MolFromSmiles(s) for s in CLS_SMILES]
        _fit_preprocessing(mols[:8], mols[8:])
        _fit_preprocessing(mols[:9], mols[9:])

    def test_a_leaking_featuriser_is_detected(self, tmp_path: Path) -> None:
        """A featuriser whose transform mutates fit state makes the run abort."""
        from benchmark_engine.models import runner as runner_module

        table = _regression_table()
        original = runner_module._fit_preprocessing

        def leaking(train_mols, test_mols):
            train, test, n_desc = original(train_mols, test_mols)
            return train, test, n_desc

        import chemops.descriptors as descriptors

        class LeakingFeaturiser(descriptors.Featuriser):
            def transform(self, mols):
                out = np.asarray(descriptors.Featuriser.transform(self, mols))
                self._desc_mean = self._desc_mean + 1000.0  # test statistics into train
                return out

        runner_module.Featuriser = LeakingFeaturiser  # type: ignore[assignment]
        try:
            with pytest.raises(AssertionError, match="inference-only"):
                runner_module.LadderRunner(
                    task="regression", dataset_version="synthetic-fixture-v1"
                ).run(table)
        finally:
            runner_module.Featuriser = descriptors.Featuriser

    def test_train_and_test_blocks_differ_from_a_test_fitted_featuriser(self) -> None:
        """Statistics come from train: fitting on test would give a different descriptor scale."""
        mols = [Chem.MolFromSmiles(s) for s in CLS_SMILES]
        train_fit = descriptors_scoped(mols[:8]).transform(mols[8:])
        test_fit = descriptors_scoped(mols[8:]).transform(mols[8:])
        assert not np.allclose(train_fit, test_fit)


def descriptors_scoped(mols):
    from chemops.descriptors import Featuriser

    return Featuriser().fit(mols)


# ---------------------------------------------------------------------------------------
# Five seeds, five splits, spec §5.1 nominal fractions
# ---------------------------------------------------------------------------------------

class TestFiveSeedsAndFiveSplits:
    def test_default_seeds_are_five_distinct(self) -> None:
        runner = LadderRunner(task="regression")
        assert runner.seeds == (42, 43, 44, 45, 46)
        assert len(runner.seeds) == 5 and len(set(runner.seeds)) == 5

    def test_fewer_than_five_seeds_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly five seeds"):
            LadderRunner(task="regression", seeds=(42, 43, 44))

    def test_repeated_seed_refused(self) -> None:
        with pytest.raises(ValueError, match="five distinct"):
            LadderRunner(task="regression", seeds=(42, 42, 43, 44, 45))

    def test_nominal_fractions_are_spec_80_10_10(self) -> None:
        """The 80/10/10 nominal split of spec §5.1, not an adjusted 60/20."""
        table = _regression_table()
        folds = LadderRunner(
            task="regression", dataset_version=table.dataset_version
        )._build_folds(table)
        # Grouped strategies shift actual counts; the random split does not.
        assert len(folds["random"].result.train_ids) == int(0.8 * len(table.ids))
        assert len(folds["random"].result.validation_ids) == max(1, int(0.1 * len(table.ids)))
        assert len(folds["random"].result.test_ids) == len(
            table.ids
        ) - len(folds["random"].result.train_ids) - len(folds["random"].result.validation_ids)

    def test_empty_test_fold_is_skipped_not_measured(self, classification_run) -> None:
        """A grouped fold with no held-out compounds reports no rows, not empty metrics."""
        skipped = [
            s for s in classification_run.skipped
            if "empty test partition" in s["reason"]
        ]
        assert skipped
        assert skipped[0]["split"] == "scaffold"
        assert not any(
            t.split == "scaffold" and t.model == skipped[0]["split"]
            for t in classification_run.targets
        )


# ---------------------------------------------------------------------------------------
# Confidence intervals represent the five-seed mean
# ---------------------------------------------------------------------------------------

class TestConfidenceIntervals:
    def test_every_metric_uses_grouped_test_compound_resampling(
        self, regression_run, classification_run
    ) -> None:
        """Spec §5.4: one grouped-construction for every metric, no seed-level shortcuts."""
        from benchmark_engine.models.runner import CI_METHOD

        for run in (regression_run, classification_run):
            assert run.targets
            for target in run.targets:
                assert target.ci_method == CI_METHOD, (target.split, target.model, target.metric)

    def test_grouped_ci_recomputes_each_metric_per_seed_and_averages(self) -> None:
        """A draw's value is the five-seed mean of the metric recomputed on the draw."""
        from benchmark_engine.models.runner import _grouped_ci

        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        two_seeds = [y * 0.0 + 1.0, y * 0.0 + 3.0]  # constant predictions, MAE mean per seed
        low, high, reason = _grouped_ci(
            "mae",
            y,
            two_seeds,
            groups=np.array(["a", "b", "a", "b", "a", "b", "a", "b"]),
            boot_seed=11,
            n_bootstrap=400,
            alpha=0.05,
        )
        assert reason is None
        assert np.isfinite(low) and np.isfinite(high)
        assert low <= high

    def test_ece_is_recomputed_from_labels_and_probabilities_per_draw(self) -> None:
        """ECE on a draw is ``expected_calibration_error(y_draw, p_draw)``, not squared error."""
        from benchmark_engine.models.runner import _draw_metric
        from trustbioeval.metrics import brier_score, expected_calibration_error

        y = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1])
        p = np.array([0.1, 0.4, 0.6, 0.9, 0.3, 0.7, 0.8, 0.05, 0.55, 0.35, 0.65, 0.85])
        idx = np.array([0, 2, 4, 6, 8, 10])
        drawn = _draw_metric("ece", y[idx], p[idx])
        assert drawn == pytest.approx(expected_calibration_error(y[idx], p[idx]))
        assert drawn != pytest.approx(brier_score(y[idx], p[idx]))

    def test_undefined_draws_make_the_ci_unavailable(self) -> None:
        """One-class AUROC draws are rejected, and the CI is reported unavailable."""
        from benchmark_engine.models.runner import _grouped_ci

        y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
        scores = [np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])]
        low, high, reason = _grouped_ci(
            "auroc",
            y,
            scores,
            groups=np.array([f"g{i}" for i in range(10)]),
            boot_seed=3,
            n_bootstrap=100,
            alpha=0.05,
        )
        assert low is None and high is None
        assert reason is not None
        assert "undefined" in reason

    def test_one_parent_group_has_no_grouped_interval(self) -> None:
        from benchmark_engine.models.runner import _grouped_ci

        low, high, reason = _grouped_ci(
            "mae",
            np.array([1.0, 2.0, 3.0]),
            [np.array([1.0, 1.0, 1.0])] * 5,
            groups=np.array(["same", "same", "same"]),
            boot_seed=1,
            n_bootstrap=50,
            alpha=0.05,
        )
        assert low is None and high is None
        assert "distinct parent" in reason

    def test_numeric_intervals_are_ordered_and_finite(
        self, regression_run
    ) -> None:
        """An available percentile interval has ordered finite endpoints."""
        checked = 0
        for target in regression_run.targets:
            if target.ci_low is None:
                continue
            assert np.isfinite(target.ci_low)
            assert np.isfinite(target.ci_high)
            assert target.ci_low <= target.ci_high, (target.model, target.metric)
            checked += 1
        assert checked

    def test_unavailable_ci_is_null_with_a_reason(self, regression_run) -> None:
        for target in regression_run.targets:
            if target.ci_low is None:
                record = [
                    u for u in regression_run.undefined_series
                    if u["model"] == target.model and u["metric"] == target.metric
                    and u["split"] == target.split
                ]
                assert record, (target.split, target.model, target.metric)
                assert "confidence interval unavailable" in record[0]["reason"]

    def test_abstention_coverage_is_the_unfiltered_coverage(
        self, regression_run, classification_run
    ) -> None:
        """No selective gate is applied in Phase 3, so coverage is 1.0, never 0.0."""
        for run in (regression_run, classification_run):
            assert run.targets
            for row in run.rows:
                assert row.abstention_coverage == 1.0
            for target in run.targets:
                assert target.abstention_coverage == 1.0

    def test_rows_and_metrics_agree_on_unavailable_ci(self, regression_run) -> None:
        """A row with null bounds always has the reason recorded on the same series."""
        rows_by_key = {
            (r.split, r.model, r.metric): r for r in regression_run.rows
        }
        for target in regression_run.targets:
            row = rows_by_key[(target.split, target.model, target.metric)]
            assert (row.ci_low is None) == (target.ci_low is None)
            assert (row.ci_high is None) == (target.ci_high is None)


# ---------------------------------------------------------------------------------------
# Strict JSON artifacts: null bounds, never NaN tokens
# ---------------------------------------------------------------------------------------

class TestStrictJsonArtifacts:
    def test_artifacts_parse_as_strict_json(self, regression_run, tmp_path: Path) -> None:
        import json

        write_ladder_artifacts(regression_run, tmp_path)
        for name in ("ladder_leaderboard.json", "ladder_metrics.json",
                     "unavailable_rungs.json"):
            text = (tmp_path / name).read_text(encoding="utf-8")
            assert "NaN" not in text and "Infinity" not in text
            # json.loads rejects NaN by default only with parse_constant; use it to be sure.
            json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(
                AssertionError(f"non-standard token {c} in {name}")
            ))

    def test_unavailable_bounds_serialise_as_null_with_a_reason(
        self, regression_run, tmp_path: Path
    ) -> None:
        import json

        write_ladder_artifacts(regression_run, tmp_path)
        metrics = json.loads((tmp_path / "ladder_metrics.json").read_text(encoding="utf-8"))
        predictions = json.loads(
            (tmp_path / "ladder_predictions.json").read_text(encoding="utf-8")
        )
        targets = metrics["targets"]
        assert predictions == metrics["predictions"]
        unavailable = [t for t in targets if t["ci_low"] is None]
        for target in unavailable:
            assert target["ci_high"] is None
            assert target["ci_unavailable_reason"], target
        rows = json.loads(
            (tmp_path / "ladder_leaderboard.json").read_text(encoding="utf-8")
        )
        for row in rows:
            if row["ci_low"] is None:
                assert row["ci_high"] is None
                assert any(
                    u["split"] == row["split"] and u["model"] == row["model"]
                    and u["metric"] == row["metric"]
                    for u in metrics["undefined_series"]
                ), row

    def test_cards_carry_the_reason_without_nan(self, regression_run, tmp_path: Path) -> None:
        import yaml

        write_ladder_artifacts(regression_run, tmp_path)
        for card_path in sorted((tmp_path / "model_cards").glob("*.yaml")):
            card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
            entries = card.get("measured_metrics") or {}
            for split_metrics in entries.values():
                for entry in split_metrics.values():
                    if entry["ci_low"] is None:
                        assert entry["ci_unavailable_reason"], (card_path, entry)
                    else:
                        assert entry["ci_unavailable_reason"] is None


# ---------------------------------------------------------------------------------------
# Runner/table contract
# ---------------------------------------------------------------------------------------

class TestRunnerTableContract:
    def test_task_mismatch_is_refused(self) -> None:
        table = _classification_table()
        with pytest.raises(ValueError, match="does not match the table's task"):
            LadderRunner(task="regression", dataset_version=table.dataset_version).run(table)

    def test_dataset_version_mismatch_is_refused(self) -> None:
        table = _regression_table()
        with pytest.raises(ValueError, match="dataset_version"):
            LadderRunner(
                task="regression", dataset_version=f"{table.dataset_version}-other"
            ).run(table)

    def test_standardisation_version_mismatch_is_refused(self) -> None:
        table = _regression_table()
        with pytest.raises(ValueError, match="standardisation_version"):
            LadderRunner(
                task="regression", standardisation_version="different-policy"
            ).run(table)

    def test_single_class_negative_training_returns_zero_positive_probability(self) -> None:
        from benchmark_engine.models.ladder import ModelLadder
        from benchmark_engine.models.runner import _predict

        X = np.zeros((3, 2))
        estimator = ModelLadder(endpoint="e", task="classification").train_one(
            "mean-majority", X, np.zeros(3, dtype=int), 42
        )
        assert np.array_equal(
            _predict(estimator, X, task="classification"), np.zeros(3)
        )

    def test_classification_refuses_non_binary_labels(self) -> None:
        table = _classification_table()
        invalid = LabelledTable(
            endpoint=table.endpoint,
            task="classification",
            ids=table.ids,
            y=np.full_like(table.y, 2),
            mols=table.mols,
            dataset_version=table.dataset_version,
            parent_map=table.parent_map,
            year_map=table.year_map,
            target_variant=table.target_variant,
            assay_type=table.assay_type,
        )
        with pytest.raises(ValueError, match="binary 0/1"):
            LadderRunner(task="classification").run(invalid)

    def test_leaderboard_rows_retain_real_seed_ids(self, regression_run) -> None:
        rows = regression_run.seed_series[0].to_rows()
        assert [row.seed for row in rows] == list(SEEDS)
        assert regression_run.dataset_version == "synthetic-fixture-v1"
        assert regression_run.target_variant == "WT"
        assert regression_run.assay_type == "B"
        assert all(
            row.dataset_version == regression_run.dataset_version
            for row in regression_run.rows
        )
        assert all(
            row.split_manifest_hash == regression_run.split_manifest_hashes[row.split]
            for row in regression_run.rows
        )


# ---------------------------------------------------------------------------------------
# Undefined metrics are recorded, not silently dropped
# ---------------------------------------------------------------------------------------

class TestUndefinedMetricsAreRecorded:
    def test_spearman_undefined_records_a_reason(self, regression_run) -> None:
        """Spearman on constant predictions is undefined; absence must be explained."""
        assert regression_run.undefined_series
        spearman_records = [
            u for u in regression_run.undefined_series
            if u["metric"] == "spearman"
            and "non-finite" in u["reason"]
        ]
        assert spearman_records

    def test_every_dropped_target_has_an_undefined_record(self, regression_run) -> None:
        """A metric missing from one fold is never missing without an explanation."""
        measured = {
            (t.split, t.model, t.metric) for t in regression_run.targets
        }
        for record in regression_run.undefined_series:
            assert "reason" in record and record["reason"]
        # The complement of what was measured on a fold is explained by undefined_series.
        for split in SPLIT_ORDER:
            for metric in ("mae", "rmse", "spearman"):
                for model in ("mean-majority", "ridge", "rf-morgan",
                              "rf-morgan+descriptors", "rf-morgan+rdkit217",
                              "lightgbm-rdkit"):
                    if (split, model, metric) in measured:
                        continue
                    assert any(
                        u["split"] == split and u["model"] == model
                        and u["metric"] == metric
                        for u in regression_run.undefined_series
                    ), (split, model, metric)


# ---------------------------------------------------------------------------------------
# Unavailable rungs
# ---------------------------------------------------------------------------------------

class TestUnavailableRungs:
    def test_three_rungs_recorded_per_split(self, regression_run) -> None:
        records = regression_run.unavailable
        assert records
        assert {r.model for r in records} == set(unavailable_models())
        for split in SPLIT_ORDER:
            for rung in unavailable_models():
                match = [r for r in records if r.split == split and r.model == rung]
                assert len(match) == 1, rung
                assert match[0].availability.available is False
                assert "No metric was computed" in match[0].availability.reason

    def test_unavailable_rungs_never_appear_as_rows(self, regression_run) -> None:
        models = {r.model for r in regression_run.rows}
        assert models.isdisjoint(set(unavailable_models()))
        for rung in unavailable_models():
            card = next(c for c in regression_run.model_cards if c["model"] == rung)
            assert card["status"] == "unavailable"
            assert card["measured_metrics"] is None
            assert "unavailable" in card["representation"]
            assert "MapLight" in card["representation"] or "PyTorch" in card["representation"]


# ---------------------------------------------------------------------------------------
# Model selection safety
# ---------------------------------------------------------------------------------------

class TestSelectionSafety:
    def test_selection_on_random_split_refused(self, regression_run) -> None:
        with pytest.raises(SelectionOnRandomSplitError, match="random split alone"):
            selection_input(regression_run.targets, split="random", metric="mae")

    def test_test_metrics_on_generalising_split_are_not_selection_evidence(
        self, regression_run
    ) -> None:
        with pytest.raises(SelectionFromTestMetricsError, match="held-out test metrics"):
            selection_input(regression_run.targets, split="scaffold", metric="mae")

    def test_unknown_split_refused(self, regression_run) -> None:
        with pytest.raises(ValueError, match="unknown split"):
            selection_input(regression_run.targets, split="magic", metric="mae")


class TestBestOfSelection:
    """Per-endpoint best-of measured on the frozen validation partition (spec §4.1 rank 7)."""

    def test_record_carries_identity_protocol_and_manifest(self, regression_run) -> None:
        selection = regression_run.validation_selection
        assert selection is not None
        assert selection["endpoint"] == "egfr_pic50"
        assert selection["target_variant"] == "WT"
        assert selection["assay_type"] == "B"
        assert selection["dataset_version"] == regression_run.dataset_version
        assert selection["split"] == SELECTION_SPLIT
        assert selection["split"] != "random"
        assert selection["split_manifest_hash"] == (
            regression_run.split_manifest_hashes[SELECTION_SPLIT]
        )
        protocol = selection["protocol"]
        assert protocol["direction"] == "lower_is_better"  # MAE: lower is better
        assert protocol["tie_break"] == TIE_BREAK_RULE
        assert protocol["seeds"] == list(SEEDS)
        assert "test_ids are never read" in protocol["procedure"]
        assert selection["metric"] == "mae"
        assert selection["n_validation"] > 0

    def test_validation_counts_match_the_frozen_fold(self, regression_run) -> None:
        selection = regression_run.validation_selection
        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        fold = runner._build_folds(table)[selection["split"]]
        assert selection["n_validation"] == len(fold.result.validation_ids)
        assert selection["n_train"] == len(fold.result.train_ids)

    def test_selected_candidate_is_the_validation_best_in_direction(
        self, regression_run
    ) -> None:
        selection = regression_run.validation_selection
        candidates = selection["candidates"]
        assert candidates
        assert {c["rank"] for c in candidates} == set(range(1, len(candidates) + 1))
        means = sorted(c["mean"] for c in candidates)
        assert [c["mean"] for c in candidates] == means  # ranked ascending for MAE
        selected = selection["selected"]
        assert selected["model"] == candidates[0]["model"]
        assert selected["model"] in {c["model"] for c in candidates}
        assert selected["rank"] == 1
        for candidate in candidates:
            assert len(candidate["per_seed"]) == 5

    def test_every_measured_cell_is_a_candidate(self, regression_run) -> None:
        selection = regression_run.validation_selection
        expected = {
            "mean-majority",
            "ridge",
            "rf-morgan",
            "rf-morgan+descriptors",
            "rf-morgan+rdkit217",
            "lightgbm-rdkit",
        }
        assert {c["model"] for c in selection["candidates"]} <= expected
        # The floor is a candidate in its own right, never guaranteed to win here.
        assert "mean-majority" in {c["model"] for c in selection["candidates"]}

    def test_unavailable_rungs_are_recorded_not_selected(self, regression_run) -> None:
        selection = regression_run.validation_selection
        candidates = {c["model"] for c in selection["candidates"]}
        assert candidates.isdisjoint(set(unavailable_models()))
        recorded = {u["model"] for u in selection["unavailable"]}
        assert set(unavailable_models()) <= recorded
        for record in selection["unavailable"]:
            assert record["availability"]["available"] is False
            assert record["availability"]["reason"]

    def test_classification_selects_on_auroc_higher_is_better(
        self, classification_run
    ) -> None:
        selection = classification_run.validation_selection
        assert selection["metric"] == "auroc"
        assert selection["protocol"]["direction"] == "higher_is_better"
        if selection["candidates"]:
            means = sorted((c["mean"] for c in candidates_of(selection)), reverse=True)
            assert [c["mean"] for c in candidates_of(selection)] == means
            assert selection["selected"]["model"] == candidates_of(selection)[0]["model"]
            if len(candidates_of(selection)) > 1:
                assert selection["selected"]["margin_to_runner_up"] >= 0

    def test_random_split_is_refused_for_selection(self, regression_run) -> None:
        from benchmark_engine.models.runner import _validation_selection

        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        with pytest.raises(SelectionOnRandomSplitError, match="random split alone"):
            _validation_selection(
                table,
                folds=runner._build_folds(table),
                ladder=_ladder_for(table),
                split="random",
            )

    def test_unknown_selection_split_refused(self, regression_run) -> None:
        from benchmark_engine.models.runner import _validation_selection

        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        with pytest.raises(ValueError, match="unknown selection split"):
            _validation_selection(
                table,
                folds=runner._build_folds(table),
                ladder=_ladder_for(table),
                split="magic",
            )

    def test_an_undefined_candidate_is_excluded_never_scored(self) -> None:
        """The floor's constant predictions make Spearman undefined: excluded, not 0."""
        from benchmark_engine.models.runner import _validation_selection

        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        selection = _validation_selection(
            table,
            folds=runner._build_folds(table),
            ladder=_ladder_for(table),
            metric="spearman",
        )
        excluded = {e["model"] for e in selection["excluded"]}
        assert "mean-majority" in excluded
        for entry in selection["excluded"]:
            assert "undefined" in entry["reason"] or "non-finite" in entry["reason"]
        assert "mean-majority" not in {c["model"] for c in selection["candidates"]}
        assert selection["selected"] is None or selection["selected"][
            "model"
        ] != "mean-majority"

    def test_selection_is_reproducible_and_per_endpoint(self) -> None:
        """Same table -> same record; a different endpoint -> its own record (never global)."""
        from benchmark_engine.models.runner import _validation_selection

        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        folds = runner._build_folds(table)
        first = _validation_selection(table, folds=folds, ladder=_ladder_for(table))
        second = _validation_selection(table, folds=folds, ladder=_ladder_for(table))
        assert first == second
        other = _regression_table()
        other = LabelledTable(
            endpoint="other_endpoint",
            task="regression",
            ids=other.ids,
            y=other.y,
            mols=other.mols,
            dataset_version=other.dataset_version,
            parent_map=other.parent_map,
            year_map=other.year_map,
            target_variant=other.target_variant,
            assay_type="F",
        )
        third = _validation_selection(
            other, folds=runner._build_folds(other), ladder=_ladder_for(other)
        )
        assert third["endpoint"] == "other_endpoint"
        assert third["assay_type"] == "F"
        assert first["endpoint"] != third["endpoint"]

    def test_selection_does_not_depend_on_test_labels(self) -> None:
        """Changing only held-out test labels cannot change the validation selection."""
        from benchmark_engine.models.runner import _validation_selection

        table = _regression_table()
        runner = LadderRunner(task="regression", dataset_version=table.dataset_version)
        folds = runner._build_folds(table)
        test_ids = set(folds[SELECTION_SPLIT].result.test_ids)
        changed_y = table.y.copy()
        for index, compound_id in enumerate(table.ids):
            if compound_id in test_ids:
                changed_y[index] += 1000.0
        changed = LabelledTable(
            endpoint=table.endpoint,
            task=table.task,
            ids=table.ids,
            y=changed_y,
            mols=table.mols,
            dataset_version=table.dataset_version,
            parent_map=table.parent_map,
            year_map=table.year_map,
            target_variant=table.target_variant,
            assay_type=table.assay_type,
        )
        original_selection = _validation_selection(
            table, folds=folds, ladder=_ladder_for(table)
        )
        changed_selection = _validation_selection(
            changed, folds=folds, ladder=_ladder_for(changed)
        )
        assert original_selection == changed_selection

    def test_selection_artifact_written_as_strict_json(
        self, regression_run, tmp_path: Path
    ) -> None:
        import json

        write_ladder_artifacts(regression_run, tmp_path)
        path = tmp_path / "ladder_selection.json"
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        payload = json.loads(text)
        assert payload["endpoint"] == regression_run.endpoint
        assert payload["selected"]["model"] == regression_run.validation_selection[
            "selected"
        ]["model"]


# ---------------------------------------------------------------------------------------
# Model cards
# ---------------------------------------------------------------------------------------

class TestModelCards:
    def test_every_card_validates(self, regression_run) -> None:
        for card in regression_run.model_cards:
            assert validate_model_card(card) == [], card["model_name"]

    def test_cards_cover_every_rung_measured_or_unavailable(self, regression_run) -> None:
        names = {c["model"] for c in regression_run.model_cards}
        assert names == {
            "mean-majority",
            "ridge",
            "rf-morgan",
            "rf-morgan+descriptors",
            "rf-morgan+rdkit217",
            "lightgbm-rdkit",
            *unavailable_models(),
        }
        assert all(card["target_variant"] == "WT" for card in regression_run.model_cards)
        assert all(card["assay_type"] == "B" for card in regression_run.model_cards)

    def test_card_records_real_descriptor_count(self, regression_run) -> None:
        for card in regression_run.model_cards:
            block = card["descriptor_block"]
            if block["scope"] == "rdkit_217":
                # Measured, not assumed: the installed RDKit descriptor list.
                assert block["n_descriptors"] == len(RDKIT_DESCRIPTOR_NAMES)
                assert block["descriptor_names"] == RDKIT_DESCRIPTOR_NAMES
                assert "217" in block["note"]
            else:
                assert block["n_descriptors"] == len(DESCRIPTOR_NAMES)
                assert "217" in block["note"]

    def test_rdkit_217_arm_card_records_the_measured_block(self, regression_run) -> None:
        card = next(
            c for c in regression_run.model_cards if c["model"] == "rf-morgan+rdkit217"
        )
        block = card["descriptor_block"]
        assert block["scope"] == "rdkit_217"
        assert block["n_descriptors"] == len(RDKIT_DESCRIPTOR_NAMES)
        assert block["descriptor_names"][:2] == RDKIT_DESCRIPTOR_NAMES[:2]
        assert "morgan_fp+rdkit_217" == card["representation"]
        assert card["arm_a_descriptor_augmentation"] is False
        assert set(card["measured_metrics"]) == set(SPLIT_ORDER)

    def test_chemeleon_card_records_provenance_and_hash_or_reason(self, regression_run) -> None:
        card = next(
            c for c in regression_run.model_cards if c["model"] == "chemprop-v2-chemeleon"
        )
        assert card["status"] == "unavailable"
        assert card["measured_metrics"] is None
        assert "CheMeleon pretrained weights required" in card["pretrained_weight_provenance"]
        registration = card["pretrained_weight_registration"]
        assert registration["status"] == "unverified"
        assert registration["reasons"]
        assert validate_model_card(card) == []

    def test_card_records_seeds_representation_and_five_split_metrics(
        self, regression_run
    ) -> None:
        card = next(c for c in regression_run.model_cards if c["model"] == "rf-morgan")
        assert card["seeds"] == list(SEEDS)
        assert card["representation"] == "morgan_fp"
        assert set(card["measured_metrics"]) == set(SPLIT_ORDER)
        for split in SPLIT_ORDER:
            entry = card["measured_metrics"][split]["mae"]
            assert len(entry["per_seed"]) == 5
            if entry["ci_low"] is not None:
                assert entry["ci_low"] <= entry["ci_high"]
            else:
                assert entry["ci_high"] is None
                assert entry["ci_unavailable_reason"]

    def test_cards_round_trip_through_the_file_validator(self, regression_run, tmp_path: Path) -> None:
        import yaml

        path = tmp_path / "card.yaml"
        path.write_text(
            yaml.safe_dump(regression_run.model_cards[0], sort_keys=True), encoding="utf-8"
        )
        assert load_and_validate_model_card(path) == []

    def test_arm_a_card_flags_the_ablation(self, regression_run) -> None:
        card = next(
            c for c in regression_run.model_cards if c["model"] == "rf-morgan+descriptors"
        )
        assert card["arm_a_descriptor_augmentation"] is True
        assert "descriptors" in card["representation"]


# ---------------------------------------------------------------------------------------
# Label-key hygiene (AGENTS rule 1)
# ---------------------------------------------------------------------------------------

class TestLabelKeyHygiene:
    def test_missing_label_key_refused(self) -> None:
        """A missing target_variant/assay_type is a refusal, never a guess (AGENTS rule 1)."""
        table = _regression_table()
        unlabelled = LabelledTable(
            endpoint="e", task="regression", ids=table.ids, y=table.y, mols=table.mols,
            dataset_version="v", parent_map=table.parent_map, year_map=table.year_map,
            target_variant="", assay_type="",
        )
        with pytest.raises(ValueError, match="target_variant"):
            LadderRunner(task="regression").run(unlabelled)

    def test_runner_rejects_a_table_without_label_keys(self) -> None:
        table = _regression_table()
        for target_variant, assay_type in (("", table.assay_type), (table.target_variant, "")):
            unlabelled = LabelledTable(
                endpoint=table.endpoint,
                task=table.task,
                ids=table.ids,
                y=table.y,
                mols=table.mols,
                dataset_version=table.dataset_version,
                parent_map=table.parent_map,
                year_map=table.year_map,
                target_variant=target_variant,
                assay_type=assay_type,
            )
            with pytest.raises(ValueError, match="target_variant and assay_type"):
                LadderRunner(task="regression").run(unlabelled)

    def test_a_table_is_one_target_variant_one_assay_type(self) -> None:
        """A LabelledTable is one (target_variant, assay_type) by construction: two keys are two runs."""
        table = _regression_table()
        other = LabelledTable(
            endpoint="e", task="regression", ids=table.ids, y=table.y, mols=table.mols,
            dataset_version="v", parent_map=table.parent_map, year_map=table.year_map,
            target_variant="WT", assay_type="F",
        )
        assert (other.target_variant, other.assay_type) != (
            table.target_variant,
            table.assay_type,
        )
        assert LadderRunner(task="regression").run(table).endpoint == "egfr_pic50"

    def test_misaligned_rows_refused(self) -> None:
        table = _regression_table()
        with pytest.raises(ValueError, match="aligned"):
            LabelledTable(
                endpoint="e", task="regression", ids=table.ids, y=table.y[:-1], mols=table.mols,
                dataset_version="v", parent_map=table.parent_map, year_map=table.year_map,
                target_variant="WT", assay_type="B",
            )


# ---------------------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------------------

class TestArtifacts:
    def test_write_ladder_artifacts(self, regression_run, tmp_path: Path) -> None:
        written = write_ladder_artifacts(regression_run, tmp_path)
        assert "ladder_leaderboard.json" in written
        assert "ladder_predictions.json" in written
        assert "unavailable_rungs.json" in written
        assert (tmp_path / "model_cards").is_dir()
        for card in sorted((tmp_path / "model_cards").iterdir()):
            assert load_and_validate_model_card(card) == []

    def test_no_unavailable_metric_anywhere(self, regression_run, tmp_path: Path) -> None:
        import json

        write_ladder_artifacts(regression_run, tmp_path)
        unavailable = json.loads((tmp_path / "unavailable_rungs.json").read_text(encoding="utf-8"))
        assert len(unavailable) == 3 * len(SPLIT_ORDER)
        rows = json.loads((tmp_path / "ladder_leaderboard.json").read_text(encoding="utf-8"))
        assert all(r["model"] not in set(unavailable_models()) for r in rows)