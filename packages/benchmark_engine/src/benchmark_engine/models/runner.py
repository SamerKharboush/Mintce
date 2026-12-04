"""Ladder evaluation runner: one endpoint, five splits, five seeds (spec §4.1/§5.3/§5.4).

Design commitments, each enforced in code:

* Splits come from the existing :mod:`benchmark_engine.splits` engine. The runner never
  reallocates a partition and writes no row for a fold it did not measure.
* Featurisation (imputer + scaler + featuriser) is fitted on the **train** ids only; the
  recorded train statistics are compared after the test transform and a change aborts the
  run (spec §3.7 invariant 7).
* Every overlap count is measured by the existing leakage audit on every split; a split that
  fails the audit aborts the run instead of producing rows on a leaky fold.
* Metrics and confidence-interval draws use ``trustbioeval.metrics``; each grouped bootstrap
  recomputes those metrics per seed and averages them. Five-seed aggregation uses
  ``trustbioeval.statistics.aggregate_seeds``.
* Rungs whose artifact or runtime is absent appear as :class:`UnavailableRung` records with
  the required artifact/runtime names and the measured reason. They never appear as
  leaderboard rows and never produce a value of any kind.
* Per-seed rows are retained (spec §5.4) through the leaderboard's own ``SeedSeries``.
* A rung that does not apply to the endpoint's task (ridge on a classification endpoint) is
  recorded as *skipped*, never silently swapped for a substitute.

Descriptor width: two descriptor arms are measured here. Arm A appends the ``chemops``
curated block (``Featuriser`` descriptor scope ``curated`` — the spec §4.2 named set), and the
spec §4.1 row-A "+217 RDKit descriptor" arm appends every descriptor function the installed
RDKit release exposes (scope ``rdkit_217``). Each block's measured column count and names
travel in every result and card; the ladder never claims 217 when the installed set differs,
and never lets either arm stand in for a rung's spec representation.

Public integration API: :func:`fit_preprocessing` (train-only fit, inference-only transform)
and :func:`select_columns` (representation -> measured column block). Both are re-exported
from :mod:`benchmark_engine.models`; the underscore-prefixed names remain as aliases for
existing callers only.

Selection (spec §4.1 rank 7): the best-of rule is per endpoint and reads the fold's existing
``validation_ids`` only — never the test partition, never the random split alone — with the
protocol, metric direction and tie-break recorded in ``ladder_selection.json``.

Outputs of a run over the synthetic fixture are a harness demonstration of the protocol, not
a scientific benchmark: that is stated in every card and in the evaluation record, and no
favourable score is ever presented as a safety or promise claim.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from chemops.descriptors import (
    DESCRIPTOR_NAMES,
    DESCRIPTOR_SCOPE_CURATED,
    DESCRIPTOR_SCOPE_RDKIT_217,
    RDKIT_DESCRIPTOR_NAMES,
    Featuriser,
)
from chemops.fingerprints import MORGAN_BITS, fingerprint_matrix
from chemops.standardize import STANDARDISATION_VERSION
from rdkit import Chem
from trustbioeval.cards import NEEDS_VERIFICATION, validate_model_card
from trustbioeval.metrics import (
    auprc,
    auroc,
    brier_score,
    expected_calibration_error,
    mae,
    rmse,
    spearman,
)
from trustbioeval.statistics import aggregate_seeds

from benchmark_engine.leaderboard.schema import SeedSeries, aggregate_series, build_leaderboard
from benchmark_engine.leakage.audit import LeakageAudit, audit_split
from benchmark_engine.models.ladder import (
    ARM_A,
    ARM_FEATURE,
    ARM_LABEL,
    ARM_RDKIT_217,
    ARM_SUFFIX,
    FEATURE_DESCRIPTORS,
    FEATURE_MORGAN_FP,
    FEATURE_RDKIT_217,
    MODEL_LADDER,
    NO_REPRESENTATION,
    RUNGS,
    ModelLadder,
    RungSpec,
)
from benchmark_engine.models.status import (
    MODEL_VERSION,
    Availability,
    availability_for,
    chemeleon_weight_registration,
)
from benchmark_engine.splits import (
    cluster_split,
    frontier_split,
    random_split,
    scaffold_split,
    temporal_split,
)
from benchmark_engine.splits.base import SplitResult

#: Split names in spec §5.1 order.
SPLIT_ORDER: tuple[str, ...] = ("random", "scaffold", "cluster", "temporal", "structural_frontier")

REGRESSION_METRICS: tuple[str, ...] = ("mae", "rmse", "spearman")
CLASSIFICATION_METRICS: tuple[str, ...] = ("auroc", "auprc", "brier", "ece")

METRIC_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "mae": mae,
    "rmse": rmse,
    "spearman": spearman,
    "auroc": auroc,
    "auprc": auprc,
    "brier": brier_score,
    "ece": expected_calibration_error,
}

#: CI construction for every metric: grouped resampling over the test compounds, clustered
#: by standardised parent, with the metric recomputed per seed on each drawn test set and
#: averaged over the five seeds (spec §5.4). Recorded per row so a reader knows the interval
#: describes the compounds, not the seeds.
CI_METHOD = "compound_grouped_parent_five_seed_mean"


#: Ladder cells trained here. Ridge is the spec §4.1 rank-1 *regression* baseline; on a
#: classification endpoint the cell is recorded as skipped rather than substituted.
#: ``descriptor_arm`` is one of ``DESCRIPTOR_ARMS`` (spec §4.1 row A) or ``None``: the curated
#: arm and the +217 RDKit descriptor arm are separate, real feature arms on the rung the spec
#: marks augmentable, never a substitution for another rung's representation.
@dataclass(frozen=True)
class _Cell:
    model: str
    descriptor_arm: str | None


CELLS_REGRESSION: tuple[_Cell, ...] = (
    _Cell("mean-majority", None),
    _Cell("ridge", None),
    _Cell("rf-morgan", None),
    _Cell("rf-morgan", ARM_A),
    _Cell("rf-morgan", ARM_RDKIT_217),
    _Cell("lightgbm-rdkit", None),
)
CELLS_CLASSIFICATION: tuple[_Cell, ...] = (
    _Cell("mean-majority", None),
    _Cell("rf-morgan", None),
    _Cell("rf-morgan", ARM_A),
    _Cell("rf-morgan", ARM_RDKIT_217),
    _Cell("lightgbm-rdkit", None),
)

#: Descriptor scope each arm draws on. ``arm_a`` is the curated spec §4.2 set; ``rdkit217``
#: is every descriptor function the installed RDKit release exposes (spec §4.1 row A).
ARM_SCOPE: dict[str, str] = {
    ARM_A: DESCRIPTOR_SCOPE_CURATED,
    ARM_RDKIT_217: DESCRIPTOR_SCOPE_RDKIT_217,
}
ARM_DESCRIPTOR_NAMES: dict[str, list[str]] = {
    ARM_A: list(DESCRIPTOR_NAMES),
    ARM_RDKIT_217: list(RDKIT_DESCRIPTOR_NAMES),
}

#: (model, reason) recorded when a rung is not applicable to the endpoint's task.
SKIPPED_BY_TASK: dict[str, tuple[tuple[str, str], ...]] = {
    "regression": (),
    "classification": (
        (
            "ridge",
            (
                "ridge is the spec §4.1 rank-1 regression baseline; no logistic substitute was "
                "invented for it (honest absence, not a fabricated linear classifier)"
            ),
        ),
    ),
}

#: Descriptor columns chemops actually ships (measured, never assumed to be 217).
FEATURISER_DESCRIPTOR_COUNT: int = len(DESCRIPTOR_NAMES)

#: The +217 RDKit descriptor arm's measured width and names (spec §4.1 row A). The count is
#: read from the installed descriptor list, so a release that ships a different set reports
#: the real number instead of claiming 217.
RDKIT_217_DESCRIPTOR_COUNT: int = len(RDKIT_DESCRIPTOR_NAMES)

# ---------------------------------------------------------------------------------------
# Selection protocol (spec §4.1 rank 7: per-endpoint best-of)
# ---------------------------------------------------------------------------------------

#: Fold the best-of rule selects on. The random split measures interpolation (spec §5.1), so
#: a winner chosen on it is not a generalisation result and selecting on it is refused.
SELECTION_SPLIT = "scaffold"

#: The validation protocol, stated explicitly so a reader can reproduce the selection.
VALIDATION_PROTOCOL = (
    "fit on the fold's train_ids with train-only preprocessing; evaluate on the same "
    "fold's frozen validation_ids; five seeds; metric aggregated with "
    "trustbioeval.statistics.aggregate_seeds (five-seed mean); test_ids are never read"
)

#: Metric each endpoint task selects on, with its direction. A regression endpoint selects on
#: MAE (lower is better) and a classification endpoint on AUROC (higher is better): the
#: direction travels with the metric, so no caller has to remember which way a score points.
SELECTION_METRIC: dict[str, str] = {"regression": "mae", "classification": "auroc"}
METRIC_DIRECTION: dict[str, dict[str, str]] = {
    "regression": {
        "mae": "lower_is_better",
        "rmse": "lower_is_better",
        "spearman": "higher_is_better",
    },
    "classification": {
        "auroc": "higher_is_better",
        "auprc": "higher_is_better",
        "brier": "lower_is_better",
        "ece": "lower_is_better",
    },
}

#: The selection tie-break, applied after the metric value so the winner is reproducible.
TIE_BREAK_RULE = "metric value, then ladder rank in MODEL_LADDER order, then model name"


@dataclass(frozen=True)
class LabelledTable:
    """One labelled endpoint table: one target variant, one assay type (AGENTS rule 1)."""

    endpoint: str
    task: str
    ids: list[str]
    y: np.ndarray
    mols: dict[str, Chem.Mol]
    dataset_version: str
    parent_map: dict[str, str]
    year_map: dict[str, int]
    target_variant: str
    assay_type: str
    source_release: str = NEEDS_VERIFICATION
    curation_version: str = "unknown"
    standardisation_version: str = STANDARDISATION_VERSION

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.y):
            raise ValueError("LabelledTable ids and labels must be aligned")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("LabelledTable ids must be unique")
        for label, mapping in (("molecule", self.mols), ("parent", self.parent_map)):
            missing = sorted(cid for cid in self.ids if cid not in mapping)
            if missing:
                raise ValueError(f"LabelledTable is missing {label}s for ids {missing[:5]}")


@dataclass(frozen=True)
class LadderMetricTarget:
    """One metric for one (endpoint, split, model) with its per-seed values and CI."""

    endpoint: str
    split: str
    model: str
    model_version: str
    metric: str
    per_seed: list[float]
    n_train: int
    n_test: int
    applicability_domain_summary: str
    abstention_coverage: float
    dataset_version: str
    split_manifest_hash: str
    representation: str
    ci_low: float | None
    ci_high: float | None
    ci_method: str
    ci_unavailable_reason: str | None
    arm_a: bool


@dataclass(frozen=True)
class LadderPrediction:
    """One retained held-out prediction for one model, split, and seed."""

    endpoint: str
    target_variant: str
    assay_type: str
    dataset_version: str
    standardisation_version: str
    split: str
    split_manifest_hash: str
    model: str
    model_version: str
    seed: int
    compound_id: str
    observed_label: float
    predicted_value: float
    prediction_kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "target_variant": self.target_variant,
            "assay_type": self.assay_type,
            "dataset_version": self.dataset_version,
            "standardisation_version": self.standardisation_version,
            "split": self.split,
            "split_manifest_hash": self.split_manifest_hash,
            "model": self.model,
            "model_version": self.model_version,
            "seed": self.seed,
            "compound_id": self.compound_id,
            "observed_label": self.observed_label,
            "predicted_value": self.predicted_value,
            "prediction_kind": self.prediction_kind,
        }


@dataclass
class UnavailableRung:
    """A rung that could not be measured. Never a row, never a value."""

    endpoint: str
    target_variant: str
    assay_type: str
    dataset_version: str
    standardisation_version: str
    split: str
    split_manifest_hash: str
    model: str
    model_version: str
    availability: Availability

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "target_variant": self.target_variant,
            "assay_type": self.assay_type,
            "dataset_version": self.dataset_version,
            "standardisation_version": self.standardisation_version,
            "split": self.split,
            "split_manifest_hash": self.split_manifest_hash,
            "model": self.model,
            "model_version": self.model_version,
            "availability": self.availability.to_dict(),
            "reason": self.availability.reason,
        }


@dataclass
class LadderEvaluation:
    """Everything a ladder run measured, plus what it could not measure."""

    endpoint: str
    task: str
    target_variant: str
    assay_type: str
    dataset_version: str
    standardisation_version: str
    seeds: list[int]
    splits: list[str]
    rows: list[Any]
    seed_series: list[SeedSeries]
    targets: list[LadderMetricTarget]
    predictions: list[LadderPrediction]
    unavailable: list[UnavailableRung]
    skipped: list[dict[str, Any]]
    undefined_series: list[dict[str, Any]]
    model_cards: list[dict[str, Any]]
    descriptor_count: int
    descriptor_names: list[str]
    descriptor_arms: list[dict[str, Any]]
    validation_selection: dict[str, Any] | None
    split_manifest_hashes: dict[str, str]
    checks: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "task": self.task,
            "target_variant": self.target_variant,
            "assay_type": self.assay_type,
            "dataset_version": self.dataset_version,
            "standardisation_version": self.standardisation_version,
            "seeds": self.seeds,
            "splits": self.splits,
            "rows": [r.to_dict() for r in self.rows],
            "targets": [
                {
                    "split": t.split,
                    "model": t.model,
                    "model_version": t.model_version,
                    "metric": t.metric,
                    "representation": t.representation,
                    "arm_a": t.arm_a,
                    "n_train": t.n_train,
                    "n_test": t.n_test,
                    "per_seed": t.per_seed,
                    "mean": aggregate_seeds(list(t.per_seed)).mean,
                    "std": aggregate_seeds(list(t.per_seed)).std,
                    "ci_low": t.ci_low,
                    "ci_high": t.ci_high,
                    "ci_method": t.ci_method,
                    "ci_unavailable_reason": t.ci_unavailable_reason,
                    "split_manifest_hash": t.split_manifest_hash,
                }
                for t in self.targets
            ],
            "predictions": [p.to_dict() for p in self.predictions],
            "unavailable": [u.to_dict() for u in self.unavailable],
            "skipped": self.skipped,
            "undefined_series": self.undefined_series,
            "descriptor_count": self.descriptor_count,
            "descriptor_names": self.descriptor_names,
            "descriptor_arms": self.descriptor_arms,
            "validation_selection": self.validation_selection,
            "split_manifest_hashes": self.split_manifest_hashes,
            "checks": self.checks,
        }


# ---------------------------------------------------------------------------------------
# Selection input
# ---------------------------------------------------------------------------------------


class SelectionOnRandomSplitError(ValueError):
    """Raised when selection is attempted on the random split alone."""


class SelectionFromTestMetricsError(ValueError):
    """Raised when leaderboard test metrics are passed as model-selection evidence."""


def selection_input(
    targets: Sequence[LadderMetricTarget], *, split: str, metric: str
) -> dict[str, dict[str, Any]]:
    """Reject test-set leaderboard metrics as selection evidence.

    ``LadderMetricTarget`` contains held-out *test* metrics. Model selection must instead use
    the frozen validation partition via :func:`_validation_selection`; retaining this guard
    prevents callers from accidentally treating any split's test metrics as validation.
    """
    del targets, metric
    if split not in SPLIT_ORDER:
        raise ValueError(f"unknown split {split!r}; expected one of {list(SPLIT_ORDER)}")
    if split == "random":
        raise SelectionOnRandomSplitError(
            "model selection on the random split alone is refused: the random split measures "
            "interpolation within the training distribution (spec §5.1); test metrics are "
            "never selection evidence. Use the frozen validation-selection record instead."
        )
    raise SelectionFromTestMetricsError(
        "leaderboard targets contain held-out test metrics and cannot be used for model "
        "selection; use the run's validation_selection record, which evaluates only the "
        "frozen validation_ids"
    )


# ---------------------------------------------------------------------------------------
# Per-endpoint best-of (spec §4.1 rank 7), measured on the frozen validation partition
# ---------------------------------------------------------------------------------------


def _validation_selection(
    table: LabelledTable,
    *,
    folds: dict[str, Any],
    ladder: ModelLadder,
    split: str = SELECTION_SPLIT,
    metric: str | None = None,
) -> dict[str, Any]:
    """Best-of across families for ONE endpoint, from validation evidence only.

    The rule: fit on the fold's train_ids (train-only preprocessing), evaluate on that fold's
    existing ``validation_ids``, five seeds, aggregate with ``aggregate_seeds``, then take the
    best candidate in the metric's direction with the recorded tie-break.

    Refusals and honest absences, all measured:
    * the random split is refused (it measures interpolation, spec §5.1);
    * the test partition is never read, so test metrics can never be selection evidence;
    * a candidate whose metric is undefined on this fold is *excluded* with a reason, never
      scored 0 and never chosen;
    * a candidate that is an unavailable rung is recorded with its availability probe, never
      given a value;
    * an empty validation partition produces no selection, with that reason recorded;
    * nothing here chooses a winner across endpoints: the record is per LabelledTable, which
      is one target variant and one assay type (AGENTS rule 1).
    """
    if split == "random":
        raise SelectionOnRandomSplitError(
            "model selection on the random split alone is refused: the random split measures "
            "interpolation within the training distribution (spec §5.1). The best-of rule "
            "selects on a generalising fold's validation partition instead."
        )
    if split not in SPLIT_ORDER:
        raise ValueError(f"unknown selection split {split!r}; expected one of {list(SPLIT_ORDER)}")
    task_metrics = _metrics_for(table.task)
    chosen_metric = metric or SELECTION_METRIC[table.task]
    if chosen_metric not in task_metrics:
        raise ValueError(
            f"metric {chosen_metric!r} is not a {table.task} endpoint metric "
            f"({list(task_metrics)}); selection would mix two directions"
        )
    direction = METRIC_DIRECTION[table.task][chosen_metric]
    fold = folds[split]
    record: dict[str, Any] = {
        "endpoint": table.endpoint,
        "task": table.task,
        "target_variant": table.target_variant,
        "assay_type": table.assay_type,
        "dataset_version": table.dataset_version,
        "standardisation_version": table.standardisation_version,
        "selection_rule": "per-endpoint best-of across families (spec §4.1 rank 7)",
        "protocol": {
            "selection_fold": split,
            "metric": chosen_metric,
            "direction": direction,
            "aggregate": "five_seed_mean",
            "seeds": [int(s) for s in ladder.seeds],
            "procedure": VALIDATION_PROTOCOL,
            "evidence_partition": "validation_ids of the selection fold, reused as the "
            "frozen validation partition",
            "tie_break": TIE_BREAK_RULE,
        },
        "split": split,
        "split_manifest_hash": fold.manifest_hash,
        "n_train": len(fold.result.train_ids),
        "n_validation": len(fold.result.validation_ids),
        "metric": chosen_metric,
        "direction": direction,
        "candidates": [],
        "selected": None,
        "excluded": [],
        "unavailable": [],
        "reason": None,
    }

    for rung in MODEL_LADDER:
        availability = availability_for(
            rung,
            endpoint=table.endpoint,
            split=split,
            model_version=MODEL_VERSION,
        )
        if not availability.available:
            record["unavailable"].append(
                {
                    "model": rung,
                    "model_version": MODEL_VERSION,
                    "availability": availability.to_dict(),
                }
            )

    validation_ids = list(fold.result.validation_ids)
    if not validation_ids:
        record["reason"] = (
            f"the {split!r} fold's grouping produced an empty validation partition at the "
            "spec §5.1 80/10/10 nominal fractions; there is no frozen validation evidence to "
            "select on, so no candidate is selected and no score is invented"
        )
        return record

    train_ids = list(fold.result.train_ids)
    y_train = table.y[[table.ids.index(c) for c in train_ids]]
    y_validation = table.y[[table.ids.index(c) for c in validation_ids]]
    validation_mols = [table.mols[c] for c in validation_ids]
    # The validation featurisation is fitted on the fold's TRAIN molecules only; the
    # validation block is a transform of the frozen validation partition, and the invariant-7
    # check inside ``_fit_preprocessing`` guards the train statistics.
    fold_blocks: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}

    def _validation_blocks(arm: str | None) -> tuple[np.ndarray, np.ndarray, int]:
        scope = ARM_SCOPE.get(arm, DESCRIPTOR_SCOPE_CURATED)
        if scope not in fold_blocks:
            fold_blocks[scope] = _fit_preprocessing(fold.train_mols, validation_mols, scope)
        return fold_blocks[scope]

    candidates: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for cell in _cells_for(table.task):
        spec = _spec_for(cell.model)
        arm = cell.descriptor_arm
        representation = _representation_for(spec, arm)
        train_block, val_block, n_desc = _validation_blocks(arm)
        train_X, val_X = _select_columns(train_block, val_block, representation, n_desc=n_desc)
        per_seed: list[float] = []
        undefined_reason: str | None = None
        for seed in ladder.seeds:
            estimator = ladder.train_one(cell.model, train_X, y_train, seed, descriptor_arm=arm)
            score = _predict(estimator, val_X, task=table.task)
            if score.shape != y_validation.shape:
                raise ValueError(
                    f"{cell.model!r} returned {score.shape[0]} validation predictions for "
                    f"{len(y_validation)} validation labels on {split!r}"
                )
            if not np.isfinite(score).all():
                raise ValueError(
                    f"{cell.model!r} returned non-finite validation predictions on {split!r}"
                )
            try:
                per_seed.append(float(_metric_value(chosen_metric, y_validation, score)))
            except ValueError as exc:
                undefined_reason = f"metric undefined on this fold: {exc}"
        if undefined_reason is not None or any(not math.isfinite(v) for v in per_seed):
            reason = undefined_reason or (
                "metric returned a non-finite value on this validation partition (e.g. "
                "Spearman on constant predictions or a single-class validation partition)"
            )
            excluded.append(
                {
                    "model": _model_name(cell.model, arm),
                    "model_version": _model_version(arm),
                    "representation": representation,
                    "reason": reason,
                }
            )
            continue
        agg = aggregate_seeds(per_seed)
        candidates.append(
            {
                "model": _model_name(cell.model, arm),
                "model_version": _model_version(arm),
                "representation": representation,
                "metric": chosen_metric,
                "per_seed": [float(v) for v in per_seed],
                "mean": agg.mean,
                "std": agg.std,
                "n_seeds": agg.n_seeds,
                "n_train": len(train_ids),
                "n_validation": len(validation_ids),
                "ladder_rank": MODEL_LADDER.index(cell.model),
                "rank": None,
            }
        )

    record["candidates"] = candidates
    record["excluded"] = excluded
    if candidates:
        candidates.sort(
            key=lambda c: (
                c["mean"] if direction == "lower_is_better" else -c["mean"],
                c["ladder_rank"],
                c["model"],
            )
        )
        for position, candidate in enumerate(candidates, start=1):
            candidate["rank"] = position
        winner = candidates[0]
        record["selected"] = {
            "model": winner["model"],
            "model_version": winner["model_version"],
            "representation": winner["representation"],
            "metric": chosen_metric,
            "mean": winner["mean"],
            "std": winner["std"],
            "n_validation": winner["n_validation"],
            "rank": 1,
            "margin_to_runner_up": (
                (
                    candidates[1]["mean"] - winner["mean"]
                    if direction == "lower_is_better"
                    else winner["mean"] - candidates[1]["mean"]
                )
                if len(candidates) > 1
                else None
            ),
        }
    else:
        record["reason"] = (
            f"no candidate has a defined {chosen_metric!r} value on this fold's validation "
            "partition; no winner is selected and no score is invented"
        )
    return record


# ---------------------------------------------------------------------------------------
# Featurisation
# ---------------------------------------------------------------------------------------


def fit_preprocessing(
    train_mols: Sequence[Chem.Mol],
    test_mols: Sequence[Chem.Mol],
    descriptor_scope: str = DESCRIPTOR_SCOPE_CURATED,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit the featuriser on TRAIN molecules only; transform both inference-only.

    Returns ``(train_block, test_block, n_descriptors)``. ``descriptor_scope`` picks the
    descriptor block (curated spec §4.2 set, or the installed RDKit list for the +217 arm);
    either way the statistics come from the training molecules only. The featuriser's recorded
    train statistics are checked after the test transform and a change raises, so a leak cannot
    silently pass through (spec §3.7 invariant 7).
    """
    featuriser = Featuriser(
        with_descriptors=True,
        imputer_fill=0.0,
        descriptor_scope=descriptor_scope,
    ).fit(list(train_mols))
    train_block = np.asarray(featuriser.transform(list(train_mols)), dtype=float)
    n_desc = int(featuriser.column_spec()["n_descriptors"])
    snapshot = (
        np.asarray(featuriser._desc_mean, dtype=float).copy(),
        np.asarray(featuriser._desc_scale, dtype=float).copy(),
    )
    test_block = np.asarray(featuriser.transform(list(test_mols)), dtype=float)
    after = (
        np.asarray(featuriser._desc_mean, dtype=float),
        np.asarray(featuriser._desc_scale, dtype=float),
    )
    if not (np.array_equal(after[0], snapshot[0]) and np.array_equal(after[1], snapshot[1])):
        raise AssertionError(
            "the featuriser's train statistics moved while transforming the test set: the "
            "transform is not inference-only (spec §3.7 invariant 7)"
        )
    return train_block, test_block, n_desc


#: Backwards-compatible private name; new callers use the public ``fit_preprocessing``.
_fit_preprocessing = fit_preprocessing


def select_columns(
    train_block: np.ndarray, test_block: np.ndarray, representation: str, *, n_desc: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the featuriser's columns the rung's spec representation calls for.

    Invariant: the selection is derived from the rung's spec representation alone, so a rung
    cannot be fed a block it does not declare — and an absent MapLight/GIN representation
    raises instead of falling back to another block.
    """
    if representation == NO_REPRESENTATION:
        return np.empty((train_block.shape[0], 0)), np.empty((test_block.shape[0], 0))
    if "MapLight" in representation or "molecular graph" in representation:
        raise ValueError(
            f"representation {representation!r} needs artifacts absent from this "
            "environment; no substitute block may be used"
        )
    fp_train = train_block[:, :-n_desc] if n_desc else train_block
    fp_test = test_block[:, :-n_desc] if n_desc else test_block
    desc_train = train_block[:, -n_desc:] if n_desc else None
    desc_test = test_block[:, -n_desc:] if n_desc else None
    if representation == FEATURE_MORGAN_FP:
        return fp_train, fp_test
    if representation == FEATURE_DESCRIPTORS:
        if desc_train is None or desc_test is None:
            raise ValueError("no descriptor block was produced")
        return desc_train, desc_test
    if representation in (
        f"{FEATURE_DESCRIPTORS}+{FEATURE_MORGAN_FP}",
        f"{FEATURE_MORGAN_FP}+{FEATURE_DESCRIPTORS}",
        f"{FEATURE_MORGAN_FP}+{FEATURE_RDKIT_217}",
    ):
        # Arm A on a Morgan rung and the +217 arm: the block is already fp-then-descriptors,
        # where the descriptor half is the arm's own measured scope.
        return train_block, test_block
    raise ValueError(f"no feature selection for representation {representation!r}")


#: Backwards-compatible private name; new callers use the public ``select_columns``.
_select_columns = select_columns


def _grouped_ci(
    metric: str,
    y_test: np.ndarray,
    scores_per_seed: Sequence[np.ndarray],
    *,
    groups: np.ndarray,
    boot_seed: int,
    n_bootstrap: int,
    alpha: float,
) -> tuple[float | None, float | None, str | None]:
    """Grouped-forest confidence interval for one (split, model, metric) series.

    Every metric uses the same construction (spec §5.4): whole standardised-parent groups
    are resampled with replacement, and on each draw the metric is **recomputed from the
    drawn labels and probabilities for every seed** and then averaged over the five seeds, so
    the interval describes the reported five-seed mean and the correlation between replicate
    measurements of one compound, never a single seed's interval.

    The resampling is done here rather than through
    :func:`trustbioeval.statistics.bootstrap_ci` because that helper hands a statistic one
    1-D sample, which cannot express "recompute per seed, then average over seeds"; the
    percentile convention (``100 * alpha / 2`` / ``100 * (1 - alpha / 2)``) is identical.

    A draw that cannot be evaluated (a one-class resample makes AUROC/AUPRC undefined, a
    degenerate resample makes Spearman non-finite) is skipped. If *any* draw fails, or
    fewer than two distinct parent groups exist, no interval is reported: the returned
    bounds are ``None`` and the returned reason records why. An interval that quietly
    discarded undefined draws would overstate the evidence.
    """
    unique = np.unique(groups)
    if len(unique) < 2:
        return (
            None,
            None,
            (
                "grouped compound resampling needs at least two distinct parent groups; "
                f"fold has {len(unique)}"
            ),
        )
    group_indices = [np.where(groups == g)[0] for g in unique]
    rng = np.random.RandomState(boot_seed)
    drawn: list[float] = []
    undefined_draws = 0
    for _ in range(n_bootstrap):
        idx = np.concatenate(
            [group_indices[i] for i in rng.randint(0, len(unique), size=len(unique))]
        )
        try:
            value = float(
                np.mean(
                    [_draw_metric(metric, y_test[idx], scores[idx]) for scores in scores_per_seed]
                )
            )
        except ValueError:
            # Reject the draw: it is not measurable on this resample (e.g. one-class AUROC).
            undefined_draws += 1
            continue
        if not math.isfinite(value):
            # A metric that returns a non-finite value on this resample (e.g. Spearman on
            # a constant resample) is undefined, not a number to be averaged in.
            undefined_draws += 1
            continue
        drawn.append(value)
    if undefined_draws or not drawn:
        return (
            None,
            None,
            (
                f"{undefined_draws} of {n_bootstrap} bootstrap draws are undefined for this "
                "metric on this fold (e.g. a one-class resample for AUROC/AUPRC or a "
                "degenerate resample for Spearman); no interval is reported"
            ),
        )
    arr = np.asarray(drawn, dtype=float)
    return (
        float(np.percentile(arr, 100 * alpha / 2)),
        float(np.percentile(arr, 100 * (1 - alpha / 2))),
        None,
    )


def _draw_metric(metric: str, y_true: np.ndarray, y_score: np.ndarray) -> float:
    """One metric on one bootstrap draw, recomputed from that draw's data.

    ECE is recomputed from the drawn labels and the positive-class probabilities by
    ``trustbioeval.metrics.expected_calibration_error`` — never from a squared-error term,
    which is Brier, not ECE.
    """
    return _metric_value(metric, y_true, y_score)


# ---------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fold:
    result: SplitResult
    train_mols: list[Chem.Mol]
    test_mols: list[Chem.Mol]
    audit: LeakageAudit
    manifest_hash: str


class LadderRunner:
    """Evaluate the ladder for one endpoint across the five splits and five seeds."""

    def __init__(
        self,
        *,
        task: str,
        dataset_version: str | None = None,
        standardisation_version: str | None = None,
        split_seed: int = 42,
        bootstrap_seed: int = 42,
        bootstrap_resamples: int = 200,
        ci_alpha: float = 0.05,
        cluster_cutoff: float = 0.6,
        seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    ) -> None:
        """Configure one evaluation.

        ``dataset_version`` defaults to the evaluated table's own version, so a caller who
        does not know it cannot emit rows claiming the wrong one; a version passed here that
        disagrees with the table is refused in :meth:`_check_table`. ``standardisation_version``
        likewise defaults to the table's own value.
        """
        self.task = task
        self.dataset_version = dataset_version
        self.standardisation_version = standardisation_version
        self.split_seed = split_seed
        self.bootstrap_seed = bootstrap_seed
        self.bootstrap_resamples = bootstrap_resamples
        self.ci_alpha = ci_alpha
        self.cluster_cutoff = cluster_cutoff
        _seeds_are_five_distinct(seeds)
        self.seeds = tuple(seeds)

    # -- public -----------------------------------------------------------------------

    def run(self, table: LabelledTable) -> LadderEvaluation:
        self._check_table(table)
        folds = self._build_folds(table)
        ladder = ModelLadder(endpoint=table.endpoint, task=table.task)
        index = {cid: i for i, cid in enumerate(table.ids)}

        unavailable: list[UnavailableRung] = []
        skipped: list[dict[str, Any]] = []
        targets: list[LadderMetricTarget] = []
        predictions: list[LadderPrediction] = []
        undefined: list[dict[str, Any]] = []

        for split in SPLIT_ORDER:
            fold = folds[split]
            for rung in MODEL_LADDER:
                availability = availability_for(
                    rung,
                    endpoint=table.endpoint,
                    split=split,
                    model_version=MODEL_VERSION,
                )
                if not availability.available:
                    unavailable.append(
                        UnavailableRung(
                            endpoint=table.endpoint,
                            target_variant=table.target_variant,
                            assay_type=table.assay_type,
                            dataset_version=table.dataset_version,
                            standardisation_version=table.standardisation_version,
                            split=split,
                            split_manifest_hash=fold.manifest_hash,
                            model=rung,
                            model_version=MODEL_VERSION,
                            availability=availability,
                        )
                    )
            for rung, reason in SKIPPED_BY_TASK.get(table.task, ()):
                skipped.append(
                    {
                        "endpoint": table.endpoint,
                        "target_variant": table.target_variant,
                        "assay_type": table.assay_type,
                        "split": split,
                        "model": rung,
                        "model_version": MODEL_VERSION,
                        "reason": reason,
                    }
                )
            if not fold.result.test_ids:
                # Grouping put every group into train/validation at the spec 80/10/10
                # nominal fractions: there is no held-out fold to measure, so nothing is
                # invented for it.
                skipped.append(
                    {
                        "endpoint": table.endpoint,
                        "target_variant": table.target_variant,
                        "assay_type": table.assay_type,
                        "split": split,
                        "model": "(whole fold)",
                        "model_version": MODEL_VERSION,
                        "reason": (
                            "this split's grouping produced an empty test partition at the "
                            "spec §5.1 80/10/10 nominal fractions; no test compounds were "
                            "held out, so no metric row exists for this fold"
                        ),
                    }
                )
                continue

            train_ids, test_ids = fold.result.train_ids, fold.result.test_ids
            # One featurisation per descriptor scope actually used by this fold's cells, each
            # fitted on the fold's TRAIN molecules only.
            fold_blocks: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
            groups = np.asarray([table.parent_map[c] for c in test_ids], dtype=object)
            cells = _cells_for(table.task)

            for cell in cells:
                spec = _spec_for(cell.model)
                arm = cell.descriptor_arm
                representation = _representation_for(spec, arm)
                train_block, test_block, n_desc = _fold_blocks(fold, arm, fold_blocks)
                y_train = table.y[[index[c] for c in train_ids]]
                y_test = table.y[[index[c] for c in test_ids]]
                per_seed: dict[str, list[float]] = {m: [] for m in _metrics_for(table.task)}
                # One row of test-set scores per seed, so a bootstrap draw can recompute
                # every metric on the same drawn compounds for every seed (spec §5.4).
                scores_per_seed: list[np.ndarray] = []
                for seed in self.seeds:
                    train_X, test_X = _select_columns(
                        train_block, test_block, representation, n_desc=n_desc
                    )
                    estimator = ladder.train_one(
                        cell.model, train_X, y_train, seed, descriptor_arm=arm
                    )
                    score = _predict(estimator, test_X, task=table.task)
                    if score.shape != y_test.shape:
                        raise ValueError(
                            f"{cell.model!r} returned {score.shape[0]} predictions for "
                            f"{len(y_test)} test labels on {split!r}"
                        )
                    if not np.isfinite(score).all():
                        raise ValueError(
                            f"{cell.model!r} returned non-finite predictions on {split!r}; "
                            "no metric or prediction artifact is emitted"
                        )
                    scores_per_seed.append(np.asarray(score, dtype=float))
                    prediction_kind = (
                        "positive_class_probability"
                        if table.task == "classification"
                        else "regression_value"
                    )
                    predictions.extend(
                        LadderPrediction(
                            endpoint=table.endpoint,
                            target_variant=table.target_variant,
                            assay_type=table.assay_type,
                            dataset_version=table.dataset_version,
                            standardisation_version=table.standardisation_version,
                            split=split,
                            split_manifest_hash=fold.manifest_hash,
                            model=_model_name(cell.model, arm),
                            model_version=_model_version(arm),
                            seed=seed,
                            compound_id=compound_id,
                            observed_label=float(label),
                            predicted_value=float(value),
                            prediction_kind=prediction_kind,
                        )
                        for compound_id, label, value in zip(test_ids, y_test, score)
                    )
                    for metric in _metrics_for(table.task):
                        try:
                            value = _metric_value(metric, y_test, score)
                            undefined_reason = None
                        except ValueError as exc:
                            value = float("nan")
                            undefined_reason = f"undefined on this fold: {exc}"
                        if not math.isfinite(value):
                            if undefined_reason is None:
                                undefined_reason = (
                                    "undefined on this fold: the metric returned a "
                                    "non-finite value (e.g. Spearman on constant "
                                    "predictions or a single-compound test fold)"
                                )
                            undefined.append(
                                _undefined(
                                    table,
                                    split,
                                    cell.model,
                                    arm,
                                    metric,
                                    undefined_reason,
                                )
                            )
                        per_seed[metric].append(float(value))
                for metric, values in per_seed.items():
                    if not all(math.isfinite(v) for v in values):
                        # Undefined on at least one seed: recorded as absent, never as 0.
                        continue
                    ci_low, ci_high, ci_reason = _grouped_ci(
                        metric,
                        y_test,
                        scores_per_seed,
                        groups=groups,
                        boot_seed=self.bootstrap_seed + _metric_offset(metric, cell.model),
                        n_bootstrap=self.bootstrap_resamples,
                        alpha=self.ci_alpha,
                    )
                    if ci_reason is not None:
                        undefined.append(
                            _undefined(
                                table,
                                split,
                                cell.model,
                                arm,
                                metric,
                                f"confidence interval unavailable: {ci_reason}",
                            )
                        )
                    targets.append(
                        LadderMetricTarget(
                            endpoint=table.endpoint,
                            split=split,
                            model=_model_name(cell.model, arm),
                            model_version=_model_version(arm),
                            metric=metric,
                            per_seed=values,
                            n_train=len(train_ids),
                            n_test=len(test_ids),
                            applicability_domain_summary="not_measured_in_phase_3",
                            abstention_coverage=1.0,
                            dataset_version=table.dataset_version,
                            split_manifest_hash=fold.manifest_hash,
                            representation=representation,
                            ci_low=ci_low,
                            ci_high=ci_high,
                            ci_method=CI_METHOD,
                            ci_unavailable_reason=ci_reason,
                            arm_a=arm == ARM_A,
                        )
                    )

        series = [_to_seed_series(t, seed_ids=list(self.seeds)) for t in targets]
        return LadderEvaluation(
            endpoint=table.endpoint,
            task=table.task,
            target_variant=table.target_variant,
            assay_type=table.assay_type,
            dataset_version=table.dataset_version,
            standardisation_version=table.standardisation_version,
            seeds=list(self.seeds),
            splits=list(SPLIT_ORDER),
            rows=build_leaderboard(series),
            seed_series=series,
            targets=targets,
            predictions=predictions,
            unavailable=unavailable,
            skipped=skipped,
            undefined_series=undefined,
            model_cards=_cards(table, targets, unavailable, seeds=list(self.seeds)),
            descriptor_count=FEATURISER_DESCRIPTOR_COUNT,
            descriptor_names=list(DESCRIPTOR_NAMES),
            descriptor_arms=_descriptor_arms(table.task),
            validation_selection=_validation_selection(
                table, folds=folds, ladder=ladder, split=SELECTION_SPLIT
            ),
            split_manifest_hashes={name: folds[name].manifest_hash for name in SPLIT_ORDER},
            checks={name: _audit_detail(folds[name].audit) for name in SPLIT_ORDER},
        )

    # -- internals --------------------------------------------------------------------

    def _check_table(self, table: LabelledTable) -> None:
        if table.task not in ("regression", "classification"):
            raise ValueError(f"unknown task {table.task!r}")
        if self.task != table.task:
            raise ValueError(
                f"runner task {self.task!r} does not match the table's task "
                f"{table.task!r}; a table is evaluated with the runner configured for its "
                "own task"
            )
        if self.dataset_version is not None and self.dataset_version != table.dataset_version:
            raise ValueError(
                f"runner dataset_version {self.dataset_version!r} does not match the "
                f"table's {table.dataset_version!r}; a row cannot claim a dataset version "
                "other than the one its labels came from"
            )
        if (
            self.standardisation_version is not None
            and self.standardisation_version != table.standardisation_version
        ):
            raise ValueError(
                f"runner standardisation_version {self.standardisation_version!r} does "
                f"not match the table's {table.standardisation_version!r}"
            )
        if table.task == "classification" and not set(np.unique(table.y)).issubset({0, 1}):
            raise ValueError("classification labels must be encoded as binary 0/1 values")
        if table.task == "regression":
            try:
                finite_labels = np.isfinite(np.asarray(table.y, dtype=float)).all()
            except (TypeError, ValueError) as exc:
                raise ValueError("regression labels must be finite numeric values") from exc
            if not finite_labels:
                raise ValueError("regression labels must be finite numeric values")
        if not table.target_variant or not table.assay_type:
            raise ValueError(
                "target_variant and assay_type are required: AGENTS rule 1 forbids an "
                "unexplained label"
            )

    def _build_folds(self, table: LabelledTable) -> dict[str, _Fold]:
        #: Nominal fractions from spec §5.1: 80/10/10. Grouped strategies shift the actual
        #: counts (a scaffold group never spans two partitions), which is documented per row
        #: through ``n_train``/``n_test``.
        common = {
            "train_frac": 0.8,
            "val_frac": 0.1,
            "dataset_version": table.dataset_version,
            "source_release": table.source_release,
            "curation_version": table.curation_version,
            "standardisation_version": table.standardisation_version,
        }
        out: dict[str, _Fold] = {}
        for name in SPLIT_ORDER:
            seed = self.split_seed
            if name == "random":
                result = random_split(table.ids, table.parent_map, seed=seed, **common)
            elif name == "scaffold":
                result = scaffold_split(table.ids, table.mols, seed=seed, **common)
            elif name == "cluster":
                result = cluster_split(
                    table.ids, table.mols, seed=seed, cutoff=self.cluster_cutoff, **common
                )
            elif name == "temporal":
                result = temporal_split(table.ids, table.year_map, seed=seed, **common)
            else:
                result = frontier_split(table.ids, table.mols, seed=seed, **common)
            audit = audit_split(
                result,
                parent_map=table.parent_map,
                mol_map=table.mols,
                fp_map={cid: fingerprint_matrix([mol])[0] for cid, mol in table.mols.items()},
                year_map=table.year_map,
                selection_ids=list(result.validation_ids),
            )
            if audit.status != "pass":
                raise ValueError(
                    f"split {name!r} failed the leakage audit: "
                    f"{[c.name for c in audit.failed_checks]}; no rows are emitted"
                )
            out[name] = _Fold(
                result=result,
                train_mols=[table.mols[c] for c in result.train_ids],
                test_mols=[table.mols[c] for c in result.test_ids],
                audit=audit,
                manifest_hash=result.manifest.manifest_hash(),
            )
        return out


def _fold_blocks(
    fold: _Fold,
    arm: str | None,
    cache: dict[str, tuple[np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Featurised fold for one cell's descriptor arm, cached per descriptor scope.

    Every scope is fitted on the fold's TRAIN molecules only; caching per scope means the
    +217 block is built once per fold, never once per model.
    """
    scope = ARM_SCOPE.get(arm, DESCRIPTOR_SCOPE_CURATED)
    if scope not in cache:
        cache[scope] = _fold_preprocessing(fold, descriptor_scope=scope)
    return cache[scope]


def _fold_preprocessing(
    fold: _Fold, descriptor_scope: str = DESCRIPTOR_SCOPE_CURATED
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit preprocessing on the fold's TRAIN molecules only; transform test inference-only."""
    return _fit_preprocessing(fold.train_mols, fold.test_mols, descriptor_scope)


def _representation_for(spec: RungSpec, arm: str | None) -> str:
    """Representation a cell actually uses: the rung's spec representation plus its arm's block.

    Invariant: the representation is derived from the spec row and the arm name, never from
    the data, so a cell cannot be reported with features it did not declare.
    """
    if arm is None:
        return spec.representation
    return f"{spec.representation}+{ARM_FEATURE[arm]}"


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


def _seeds_are_five_distinct(seeds: tuple[int, ...]) -> None:
    """Phase 3 runs exactly five distinct seeds (42-46 by default), everywhere.

    A shorter tuple would make "the five-seed mean" a claim the data does not support, and
    a repeated seed would silently double-weight one fit; both are refused here.
    """
    if len(seeds) != 5:
        raise ValueError(f"Phase 3 requires exactly five seeds; got {len(seeds)}: {list(seeds)}")
    if len(set(seeds)) != 5:
        raise ValueError(f"seeds must be five distinct values; got {list(seeds)}")


def _undefined(
    table: LabelledTable, split: str, model: str, arm: str | None, metric: str, reason: str
) -> dict[str, Any]:
    """An explicit "this was not measured" record, never a number."""
    return {
        "endpoint": table.endpoint,
        "target_variant": table.target_variant,
        "assay_type": table.assay_type,
        "split": split,
        "model": _model_name(model, arm),
        "metric": metric,
        "reason": reason,
    }


def _cells_for(task: str) -> tuple[_Cell, ...]:
    if task == "classification":
        return CELLS_CLASSIFICATION
    return CELLS_REGRESSION


def _spec_for(model: str) -> RungSpec:
    for spec in RUNGS:
        if spec.model == model:
            return spec
    raise ValueError(f"model '{model}' is not a rung of MODEL_LADDER")


def _model_name(model: str, arm: str | None = None) -> str:
    return model if arm is None else f"{model}+{ARM_SUFFIX[arm]}"


def _model_version(arm: str | None = None) -> str:
    suffix = "" if arm is None else f"-{ARM_LABEL[arm].replace(' ', '')}"
    return MODEL_VERSION + suffix


def _metrics_for(task: str) -> tuple[str, ...]:
    return REGRESSION_METRICS if task == "regression" else CLASSIFICATION_METRICS


def _metric_offset(metric: str, model: str) -> int:
    return len(metric) * 7 + len(model) * 3 + 1


def _predict(estimator: Any, X: np.ndarray, *, task: str) -> np.ndarray:
    """Return the score the metrics consume, one value per row of ``X``.

    For regression it is the point prediction. For classification it is the positive-class
    probability, which is what AUROC/AUPRC/Brier/ECE rank on and what the grouped bootstrap
    recomputes ECE from on every draw.
    """
    if task == "classification":
        proba = np.asarray(estimator.predict_proba(X), dtype=float)
        classes = list(np.asarray(estimator.classes_, dtype=object))
        if 1 not in classes:
            return np.zeros(proba.shape[0], dtype=float)
        idx = classes.index(1)
        return proba[:, idx]
    return np.asarray(estimator.predict(X), dtype=float)


def _metric_value(metric: str, y_true: np.ndarray, score: np.ndarray) -> float:
    """Compute one metric from labels and the estimator's score (probability if classification).

    ECE is recomputed from labels and positive-class probabilities by
    ``trustbioeval.metrics.expected_calibration_error``; it is never substituted by a
    per-compound squared-error term (which is Brier, not ECE).
    """
    value = METRIC_FUNCTIONS[metric](y_true, np.asarray(score, dtype=float))
    value = float(value)
    return value if math.isfinite(value) else float("nan")


def _to_seed_series(target: LadderMetricTarget, *, seed_ids: list[int]) -> SeedSeries:
    return aggregate_series(
        endpoint=target.endpoint,
        split=target.split,
        model=target.model,
        model_version=target.model_version,
        metric=target.metric,
        n_train=target.n_train,
        n_test=target.n_test,
        applicability_domain_summary=target.applicability_domain_summary,
        abstention_coverage=target.abstention_coverage,
        dataset_version=target.dataset_version,
        split_manifest_hash=target.split_manifest_hash,
        per_seed=[float(v) for v in target.per_seed],
        ci_low=target.ci_low,
        ci_high=target.ci_high,
        seed_ids=seed_ids,
    )


def _audit_detail(audit: LeakageAudit) -> dict[str, Any]:
    return {
        "status": audit.status,
        "overlap_counts": audit.overlap_counts,
        "failed_checks": [c.name for c in audit.failed_checks],
    }


def _cards(
    table: LabelledTable,
    targets: Sequence[LadderMetricTarget],
    unavailable: Sequence[UnavailableRung],
    *,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """One card per (endpoint, model) — available and unavailable rungs alike.

    An unavailable rung's card carries the recorded reason and NO metric values, so the card
    set is an honest inventory of the ladder rather than a list of the rungs that ran.
    """
    cards: list[dict[str, Any]] = []
    by_model: dict[str, list[LadderMetricTarget]] = {}
    for target in targets:
        by_model.setdefault(target.model, []).append(target)

    for model_name, model_targets in sorted(by_model.items()):
        metrics: dict[str, dict[str, dict[str, Any]]] = {}
        for target in model_targets:
            agg = aggregate_seeds(list(target.per_seed))
            metrics.setdefault(target.split, {})[target.metric] = {
                "mean": agg.mean,
                "std": agg.std,
                "ci_low": target.ci_low,
                "ci_high": target.ci_high,
                "ci_method": target.ci_method,
                "ci_unavailable_reason": target.ci_unavailable_reason,
                "n_train": target.n_train,
                "n_test": target.n_test,
                "per_seed": [float(v) for v in target.per_seed],
            }
        cards.append(
            _card(
                table=table,
                model=model_name,
                model_version=model_targets[0].model_version,
                representation=model_targets[0].representation,
                arm_a=model_targets[0].arm_a,
                metrics=metrics,
                seeds=seeds,
                status="measured",
            )
        )

    for record in unavailable:
        if any(card["status"] == "unavailable" and card["model"] == record.model for card in cards):
            continue
        cards.append(
            _card(
                table=table,
                model=record.model,
                model_version=record.model_version,
                representation=f"unavailable ({record.availability.kind}): "
                f"{', '.join(c.detail for c in record.availability.required)}",
                arm_a=False,
                metrics=None,
                seeds=seeds,
                status="unavailable",
                reason=record.availability.reason,
            )
        )

    for card in cards:
        errors = validate_model_card(card)
        if errors:
            raise ValueError(f"model card failed validation: {errors}")
    return cards


def _card(
    *,
    table: LabelledTable,
    model: str,
    model_version: str,
    representation: str,
    arm_a: bool,
    metrics: dict[str, dict[str, dict[str, Any]]] | None,
    seeds: list[int],
    status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    """Build one card. Keys beyond the frozen schema are extras it does not constrain."""
    card: dict[str, Any] = {
        "model_name": f"{table.endpoint}--{model}",
        "model": model,
        "intended_use": (
            "Baseline ladder rung for generalisation measurement; not for safety or "
            "promising claims (AGENTS rule 2) and not a production predictor."
        ),
        "endpoint": table.endpoint,
        "target_variant": table.target_variant,
        "assay_type": table.assay_type,
        "dataset_version": table.dataset_version,
        "splits": list(SPLIT_ORDER),
        "calibration_report": (
            "not run: calibration and abstention are Phase 5 deliverables "
            "(spec §4.3-4.4), so no selective coverage or threshold is reported here"
        ),
        "applicability_domain_limitations": (
            "Valid only inside the training chemical space of this run; compounds outside "
            "it must abstain rather than be scored (spec §4.4, Phase 5)"
        ),
        "known_failure_modes": (
            "Measured on the synthetic fixture through this harness only; the folds are tiny "
            "(n_test as low as 1) so per-split values demonstrate the protocol, not a "
            "scientific result. Activity cliffs, scaffold extrapolation and small-n "
            "uncertainty are unresolved."
        ),
        "versions": {
            "model_version": model_version,
            "standardisation_version": table.standardisation_version,
            "featurisation_version": "1.0.0",
        },
        "licence": NEEDS_VERIFICATION,
        "task": table.task,
        "representation": representation,
        "seeds": [int(s) for s in seeds],
        "arm_a_descriptor_augmentation": arm_a,
        "descriptor_block": _descriptor_block_for(representation),
        "morgan_bits": MORGAN_BITS,
        "status": status,
    }
    if status == "measured":
        card["measured_metrics"] = metrics
        card["demonstration_only"] = True
    else:
        card["unavailable_reason"] = reason
        card["measured_metrics"] = None
    if model == "chemprop-v2-chemeleon":
        card["pretrained_weight_provenance"] = _provenance_string()
        card["pretrained_weight_registration"] = chemeleon_weight_registration()
    return card


def _descriptor_block_for(representation: str) -> dict[str, Any]:
    """Descriptor block the representation actually used, with the measured count and names.

    The +217 arm (spec §4.1 row A) records the installed RDKit descriptor list; every other
    representation records the curated spec §4.2 set. In both cases the count is measured, so
    nothing claims 217 unless the installed set really is 217 wide.
    """
    if FEATURE_RDKIT_217 in representation:
        return {
            "scope": DESCRIPTOR_SCOPE_RDKIT_217,
            "n_descriptors": RDKIT_217_DESCRIPTOR_COUNT,
            "descriptor_names": list(RDKIT_DESCRIPTOR_NAMES),
            "note": (
                "the +217 RDKit descriptor arm (spec §4.1 row A) uses every descriptor "
                "function the installed RDKit release exposes; the measured count is recorded "
                "above and is never asserted to be 217 when the installed set differs"
            ),
        }
    return {
        "scope": DESCRIPTOR_SCOPE_CURATED,
        "n_descriptors": FEATURISER_DESCRIPTOR_COUNT,
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "note": (
            "spec §4.1 row A also defines a +217 RDKit descriptor arm; that arm is a separate "
            "cell (rf-morgan+rdkit217) over the installed RDKit descriptor list, while this "
            "card's representation uses the curated spec §4.2 set, so the real curated count "
            "is recorded rather than claimed"
        ),
    }


def _provenance_string() -> str:
    """One-line provenance statement for the ladder-top card (spec §8 A1)."""
    registration = chemeleon_weight_registration()
    recorded = registration["recorded_sha256"]
    return (
        f"CheMeleon pretrained weights required for the ladder top: artifact "
        f"{registration['artifact_name']} at {registration['artifact_path']}, recorded sha256 "
        f"{recorded if recorded else 'not recorded'}, source {registration['source']}, card "
        f"reference {registration['card_reference']}; registration status "
        f"{registration['status']} (measured), so this rung runs only with a real artifact, a "
        "verified SHA-256 content hash, a source and a card reference. No metric, weight or "
        "substitute is produced while it is unverified."
    )


def _descriptor_arms(task: str) -> list[dict[str, Any]]:
    """Measured descriptor arms this task's cells train, recorded with their real names."""
    arms: list[dict[str, Any]] = []
    for arm in dict.fromkeys(cell.descriptor_arm for cell in _cells_for(task)):
        if arm is None:
            continue
        arms.append(
            {
                "arm": arm,
                "label": ARM_LABEL[arm],
                "feature_block": ARM_FEATURE[arm],
                "descriptor_scope": ARM_SCOPE[arm],
                "n_descriptors": len(ARM_DESCRIPTOR_NAMES[arm]),
                "descriptor_names": list(ARM_DESCRIPTOR_NAMES[arm]),
            }
        )
    return arms


# ---------------------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------------------


def write_ladder_artifacts(evaluation: LadderEvaluation, out_dir: str | Path) -> list[str]:
    """Write the ladder run's artifacts: leaderboard rows, cards, unavailability records.

    Follows the existing artifact convention: JSON for machine-readable outputs, YAML for
    cards, and an explicit record for anything that is not a measured number.
    """
    out = Path(out_dir)
    (out / "model_cards").mkdir(parents=True, exist_ok=True)
    _write_json(out / "ladder_leaderboard.json", [r.to_dict() for r in evaluation.rows])
    _write_json(out / "ladder_metrics.json", evaluation.to_dict())
    _write_json(out / "ladder_predictions.json", [p.to_dict() for p in evaluation.predictions])
    _write_json(out / "unavailable_rungs.json", [u.to_dict() for u in evaluation.unavailable])
    if evaluation.validation_selection is not None:
        _write_json(out / "ladder_selection.json", evaluation.validation_selection)
    for card in evaluation.model_cards:
        (out / "model_cards" / f"{card['model_name']}.yaml").write_text(
            yaml.safe_dump(card, sort_keys=True), encoding="utf-8", newline="\n"
        )
    return [
        "ladder_leaderboard.json",
        "ladder_metrics.json",
        "ladder_predictions.json",
        "unavailable_rungs.json",
        *([] if evaluation.validation_selection is None else ["ladder_selection.json"]),
        *sorted(p.name for p in (out / "model_cards").iterdir()),
    ]


def _write_json(path: Path, obj: Any) -> None:
    """Write strict JSON (``allow_nan=False``).

    An unavailable interval is represented as ``null`` and its reason is carried in the
    neighbouring ``ci_unavailable_reason`` / ``undefined_series`` records; ``json``'s
    non-standard ``NaN`` token never reaches a file.
    """
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )
