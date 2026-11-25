"""Trivial-lookup contamination probe (ticket 08, spec §5.2, brief §4).

Adversarial by design. A nearest-neighbour lookup fitted on train predicts test. If that
trivial predictor *matches* the model under evaluation, the benchmark is broken -- not the
model being good. The probe's job is to make that failure loud.

The comparison rule
-------------------
"Matches" is not a number, so it is named, configurable and defaulted:

``LookupMatchRule``
    Compares the model's error to the lookup's error on the same fold.

    - ``ratio`` (default): flag when ``model_error >= lookup_error * (1 - tolerance)``,
      i.e. the model is not better than the lookup by more than ``tolerance`` (relative).
    - ``absolute``: flag when ``model_error >= lookup_error - tolerance`` (absolute gap).

``DEFAULT_LOOKUP_MATCH_TOLERANCE = 0.05``
    Default relative tolerance for the ``ratio`` rule: a model must beat the lookup by more
    than 5% of the lookup's error to avoid the flag. The spec leaves the number open, so it
    is a documented config parameter, not a hidden constant.

Reference check (ticket 08 box 4)
---------------------------------
The TDC Lipophilicity trivial-lookup MAE figure (brief §4) is another group's published
result on a dataset this run does not have and cannot download. It is **not** hardcoded
here and no fixture pretends to reproduce it. The probe works on any dataset handed to it;
synthetic fixtures in the tests construct a trivially-solvable fold and a genuinely hard
fold and assert the two behaviours. The TDC reference check is deferred until the dataset
exists -- see ``TDC_REFERENCE_STATUS``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from benchmark_engine.splits.base import SplitResult

#: Default relative tolerance for the ``ratio`` match rule (see module docstring).
DEFAULT_LOOKUP_MATCH_TOLERANCE: float = 0.05

#: Honest status of ticket 08's TDC reference box. Not satisfiable in this run.
TDC_REFERENCE_STATUS: str = (
    "deferred: the TDC Lipophilicity dataset is not present and cannot be downloaded in "
    "this run; no fixture reproduces the published MAE and none is hardcoded"
)


class LookupMatchRule(str, Enum):
    """Named comparison rules for "the lookup matches the model"."""

    RATIO = "ratio"
    ABSOLUTE = "absolute"


@dataclass
class FoldProbeResult:
    """Lookup vs model error on one endpoint x split fold.

    Invariants:
    - ``lookup_error`` and ``model_error`` are measured on the same test ids.
    - ``contamination_flagged`` is derived from ``match_rule`` and ``tolerance`` only.
    """

    endpoint: str
    split: str
    n_train: int
    n_test: int
    lookup_error: float
    model_error: float
    match_rule: str
    tolerance: float
    contamination_flagged: bool
    metric: str = "mae"
    per_test_lookup_prediction: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "split": self.split,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "lookup_error": self.lookup_error,
            "model_error": self.model_error,
            "metric": self.metric,
            "match_rule": self.match_rule,
            "tolerance": self.tolerance,
            "contamination_flagged": self.contamination_flagged,
        }


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _class_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of misclassified test points (error rate)."""
    return float(np.mean(y_true != y_pred))


def _matches(model_error: float, lookup_error: float, rule: LookupMatchRule, tol: float) -> bool:
    """The explicit comparison rule. Named, defaulted, documented (module docstring).

    Flag (return True) when the model is NO BETTER than the lookup by more than the
    tolerance -- i.e. the trivial lookup matches the model, so the benchmark is broken.

    - ``ratio``: flag when ``model_error >= lookup_error * (1 - tol)`` (model not better
      than the lookup by more than ``tol`` relative).
    - ``absolute``: flag when ``model_error >= lookup_error - tol`` (model not better by
      more than ``tol`` absolute).
    """
    if rule is LookupMatchRule.RATIO:
        return model_error >= lookup_error * (1.0 - tol)
    return model_error >= lookup_error - tol


@dataclass
class TrivialLookupProbe:
    """Nearest-neighbour lookup baseline fitted on train, predicting test.

    Invariant: the lookup is fitted on train ids only and predicts test ids only. The
    contamination flag compares the lookup's error against the model's error on that same
    fold using a named rule; a flag means the benchmark is broken, not the model good.
    """

    match_rule: LookupMatchRule = LookupMatchRule.RATIO
    tolerance: float = DEFAULT_LOOKUP_MATCH_TOLERANCE

    def _lookup_predict(
        self,
        train_ids: list[str],
        test_ids: list[str],
        train_labels: dict[str, float],
        fp_map: dict[str, np.ndarray],
    ) -> np.ndarray:
        """1-NN prediction for each test id from the single most similar train id."""
        preds = np.empty(len(test_ids), dtype=float)
        train_fps = [fp_map[c] for c in train_ids]
        train_y = np.array([train_labels[c] for c in train_ids], dtype=float)
        for i, tid in enumerate(test_ids):
            tfp = fp_map[tid]
            best_sim, best_j = -1.0, 0
            for j, jfp in enumerate(train_fps):
                union = np.logical_or(tfp, jfp).sum()
                sim = 0.0 if union == 0 else float(np.logical_and(tfp, jfp).sum()) / float(union)
                if sim > best_sim:
                    best_sim, best_j = sim, j
            preds[i] = train_y[best_j]
        return preds

    def probe_fold(
        self,
        *,
        endpoint: str,
        result: SplitResult,
        labels: dict[str, float],
        model_predictions: dict[str, float],
        fp_map: dict[str, np.ndarray],
        classification: bool = False,
    ) -> FoldProbeResult:
        """Run the lookup on one fold and compare it to the model's predictions.

        Invariant: ``contamination_flagged`` is True iff the lookup matches the model under
        ``match_rule``/``tolerance`` -- an adversarial signal about the benchmark, not praise.
        """
        lookup_pred = self._lookup_predict(
            result.train_ids, result.test_ids, labels, fp_map
        )
        y_true = np.array([labels[c] for c in result.test_ids], dtype=float)
        model_pred = np.array([model_predictions[c] for c in result.test_ids], dtype=float)

        if classification:
            lookup_error = _class_error(y_true, (lookup_pred >= 0.5).astype(float))
            model_error = _class_error(y_true, (model_pred >= 0.5).astype(float))
            metric = "error_rate"
        else:
            lookup_error = _mae(y_true, lookup_pred)
            model_error = _mae(y_true, model_pred)
            metric = "mae"

        flagged = _matches(model_error, lookup_error, self.match_rule, self.tolerance)
        return FoldProbeResult(
            endpoint=endpoint,
            split=result.manifest.split_strategy,
            n_train=len(result.train_ids),
            n_test=len(result.test_ids),
            lookup_error=lookup_error,
            model_error=model_error,
            match_rule=self.match_rule.value,
            tolerance=self.tolerance,
            contamination_flagged=flagged,
            metric=metric,
            per_test_lookup_prediction=[float(v) for v in lookup_pred],
        )

    def run(
        self,
        *,
        endpoint: str,
        result: SplitResult,
        labels: dict[str, float],
        model_predictions: dict[str, float],
        fp_map: dict[str, np.ndarray],
        classification: bool = False,
    ) -> dict[str, Any]:
        """Probe result plus the reference-check status, ready to embed in a report."""
        fold = self.probe_fold(
            endpoint=endpoint,
            result=result,
            labels=labels,
            model_predictions=model_predictions,
            fp_map=fp_map,
            classification=classification,
        )
        return {
            "tdc_reference_check": TDC_REFERENCE_STATUS,
            "fold": fold.to_dict(),
        }

    @staticmethod
    def matches(
        model_error: float, lookup_error: float, rule: LookupMatchRule, tol: float
    ) -> bool:
        """The explicit comparison rule (module docstring). Exposed for testing."""
        return _matches(model_error, lookup_error, rule, tol)


def run_contamination_probe(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper around :meth:`TrivialLookupProbe.run`."""
    return TrivialLookupProbe().run(**kwargs)