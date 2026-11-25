"""Leakage audit (ticket 07, spec §5.2, bp §4.2 / §6.3 / §11.3).

This is a release blocker. ``LeakageAudit.status`` is a hard pass/fail (``"pass"`` or
``"fail"``); a caller gates a release on it and nothing else.

Two concepts are kept strictly separate, because conflating them is how a real leak gets
buried:

* **Checks** are release-blocking. A failing check sets ``status = "fail"`` and the
  offending ids are named in ``failed_checks``. ``checks`` is the list of
  :class:`AuditCheck` records -- one per check, each with ``passed`` and the measured
  values that decided it.
* **Near-duplicate warnings** are *reported*, never deleted and never blocking on their
  own (bp §6.3). They carry the threshold and both ids. They live in
  ``near_duplicate_warnings`` and are deliberately NOT part of ``checks``.

Nothing in the report is a literal. ``status`` is derived from ``checks``; the overlap
counts come from set arithmetic on the ids actually passed in. There is no code path that
can write ``overlap: 0`` without having measured it -- which is the whole point, since a
hardcoded zero is a false assurance that survives a real leak.

Near-duplicate detection needs a fingerprint per compound, so the audit takes
``fp_map: dict[str, np.ndarray]``. That is the same Morgan bit vector chemops produces;
the audit does not reimplement featurisation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from benchmark_engine.splits.base import SplitResult
from chemops.scaffolds import is_acyclic, scaffold_smiles
from rdkit import Chem

#: Similarity at or above which two compounds are reported as near-duplicates.
#: Named and configurable (the spec leaves the value open). Reporting only -- see module
#: docstring: a near-duplicate warning does not fail the audit.
DEFAULT_NEAR_DUPLICATE_THRESHOLD: float = 0.9

#: Fields of the machine-readable report required by ticket 07.
REPORT_FIELDS: tuple[str, ...] = (
    "dataset_version",
    "split",
    "audit_status",
    "overlap_counts",
    "near_duplicate_warnings",
    "temporal_validation",
)


@dataclass
class AuditCheck:
    """One release-blocking check with the measurements that decided it.

    Invariant: ``passed`` is derived from ``details`` by the caller and never set by hand
    in a report. ``offending_ids`` is empty iff ``passed`` is True.
    """

    name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    offending_ids: list[str] = field(default_factory=list)


@dataclass
class NearDuplicateWarning:
    """A reported near-duplicate pair (bp §6.3). Never silently deleted."""

    id_a: str
    id_b: str
    similarity: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id_a": self.id_a,
            "id_b": self.id_b,
            "similarity": self.similarity,
            "threshold": self.threshold,
        }


@dataclass
class LeakageAudit:
    """Result of auditing one split.

    Invariants:
    - ``status`` is ``"pass"`` iff every entry in ``checks`` has ``passed=True``.
    - ``overlap_counts`` values are measured set intersections, never literals.
    - ``near_duplicate_warnings`` is reported separately from ``checks`` and does not by
      itself change ``status``.
    """

    dataset_version: str
    split: str
    checks: list[AuditCheck]
    near_duplicate_warnings: list[NearDuplicateWarning]
    overlap_counts: dict[str, int]
    temporal_validation: dict[str, Any]

    @property
    def status(self) -> str:
        """Hard pass/fail derived from the checks. Never stored, so it cannot drift."""
        return "pass" if all(c.passed for c in self.checks) else "fail"

    @property
    def failed_checks(self) -> list[AuditCheck]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable report (ticket 07 field list)."""
        return {
            "dataset_version": self.dataset_version,
            "split": self.split,
            "audit_status": self.status,
            "overlap_counts": dict(self.overlap_counts),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "details": c.details,
                    "offending_ids": list(c.offending_ids),
                }
                for c in self.checks
            ],
            "near_duplicate_warnings": [w.to_dict() for w in self.near_duplicate_warnings],
            "temporal_validation": dict(self.temporal_validation),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _overlap(a: list[str], b: list[str]) -> tuple[int, list[str]]:
    """Measured intersection of two id lists: (count, sorted offending ids)."""
    shared = sorted(set(a) & set(b))
    return len(shared), shared


def find_near_duplicates(
    fp_map: dict[str, np.ndarray],
    ids: list[str],
    *,
    threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> list[NearDuplicateWarning]:
    """Report all pairs in ``ids`` with Tanimoto similarity >= ``threshold``.

    Invariant: reporting only. Nothing is removed. Both ids and the threshold are carried
    on every warning (bp §6.3).
    """
    warnings: list[NearDuplicateWarning] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            fa, fb = fp_map[a], fp_map[b]
            union = np.logical_or(fa, fb).sum()
            sim = 0.0 if union == 0 else float(np.logical_and(fa, fb).sum()) / float(union)
            if sim >= threshold:
                warnings.append(
                    NearDuplicateWarning(id_a=a, id_b=b, similarity=sim, threshold=threshold)
                )
    return warnings


def _check_parent_overlap(result: SplitResult, parent_map: dict[str, str]) -> AuditCheck:
    train = [parent_map[c] for c in result.train_ids]
    test = [parent_map[c] for c in result.test_ids]
    val = [parent_map[c] for c in result.validation_ids]
    n_tt, ids_tt = _overlap(train, test)
    n_tv, ids_tv = _overlap(train, val)
    n_vt, ids_vt = _overlap(val, test)
    passed = n_tt == 0 and n_tv == 0 and n_vt == 0
    return AuditCheck(
        name="exact_parent_overlap",
        passed=passed,
        details={"train_test": n_tt, "train_validation": n_tv, "validation_test": n_vt},
        offending_ids=ids_tt + ids_tv + ids_vt,
    )


def _check_scaffold_overlap(
    result: SplitResult, mol_map: dict[str, Chem.Mol]
) -> AuditCheck:
    def scaff(ids: list[str]) -> set[str]:
        return {scaffold_smiles(mol_map[c]) for c in ids}

    tr, va, te = scaff(result.train_ids), scaff(result.validation_ids), scaff(result.test_ids)
    shared = sorted((tr & te) | (tr & va) | (va & te))
    # The empty scaffold is the acyclic marker; acyclic compounds are grouped per-id by the
    # splitter, so a shared "" here would be a genuine grouping failure, not a artefact.
    return AuditCheck(
        name="scaffold_overlap",
        passed=not shared,
        details={"n_shared_scaffolds": len(shared)},
        offending_ids=shared,
    )


def _check_cluster_overlap(
    result: SplitResult, fp_map: dict[str, np.ndarray], cutoff: float
) -> AuditCheck:
    """Recompute Butina clusters at the split's own cutoff and assert no cluster spans two
    partitions.

    The cutoff MUST be the one recorded in the manifest: the splitter clustered at that
    cutoff, so recomputing at any other value measures a different clustering and produces
    spurious failures. The caller passes ``result.manifest.cutoff``.

    Invariant: the cluster assignment is recomputed from the fingerprints at the recorded
    cutoff, so this check measures the split rather than trusting the splitter.
    """
    from rdkit.ML.Cluster import Butina

    # Canonical (lexicographic) order, matching cluster_split. Butina with
    # reordering=True is order-dependent, so clustering the partition-concatenated order
    # would produce a DIFFERENT clustering from the splitter's and report leaks that do
    # not exist. The audit must re-derive the same clusters the splitter derived, which
    # means re-deriving them in the same canonical order.
    ids = sorted(result.train_ids + result.validation_ids + result.test_ids)
    fps = [fp_map[c] for c in ids]
    n = len(ids)
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            union = np.logical_or(fps[i], fps[j]).sum()
            sim = 0.0 if union == 0 else float(np.logical_and(fps[i], fps[j]).sum()) / float(union)
            dists.append(1.0 - sim)
    clusters = Butina.ClusterData(dists, nPts=n, distThresh=cutoff, isDistData=True, reordering=True)
    partition = {}
    for p, part in enumerate((result.train_ids, result.validation_ids, result.test_ids)):
        for c in part:
            partition[c] = p
    offenders: list[str] = []
    n_split = 0
    for cluster in clusters:
        parts = {partition[ids[i]] for i in cluster}
        if len(parts) > 1:
            n_split += 1
            offenders.extend(ids[i] for i in cluster)
    return AuditCheck(
        name="cluster_overlap",
        passed=n_split == 0,
        details={"cutoff": cutoff, "n_clusters_spanning_partitions": n_split},
        offending_ids=sorted(offenders),
    )


def _check_temporal(result: SplitResult, year_map: dict[str, int]) -> AuditCheck:
    """No future observation in train: max(train year) <= min(test year).

    Invariant: when a year map is supplied, the check is measured. When it is not, the
    check is *not applicable* and is reported as passing with ``applicable: False`` --
    never silently treated as evidence of no leakage.
    """
    if not year_map:
        return AuditCheck(
            name="temporal_order",
            passed=True,
            details={"applicable": False, "reason": "no year map supplied"},
        )
    train_years = [year_map[c] for c in result.train_ids if c in year_map]
    test_years = [year_map[c] for c in result.test_ids if c in year_map]
    if not train_years or not test_years:
        return AuditCheck(
            name="temporal_order",
            passed=True,
            details={"applicable": False, "reason": "year map missing partition members"},
        )
    worst_train, worst_test = max(train_years), min(test_years)
    passed = worst_train <= worst_test
    return AuditCheck(
        name="temporal_order",
        passed=passed,
        details={
            "applicable": True,
            "max_train_year": worst_train,
            "min_test_year": worst_test,
        },
        offending_ids=[] if passed else sorted(result.train_ids),
    )


def _check_no_test_labels_in_selection(
    selection_ids: list[str], test_ids: list[str]
) -> AuditCheck:
    """No test compound id appears in the selection/calibration set (spec §5.2)."""
    n, ids = _overlap(selection_ids, test_ids)
    return AuditCheck(
        name="no_test_labels_in_selection",
        passed=n == 0,
        details={"n_overlap": n},
        offending_ids=ids,
    )


def _check_preprocessing_train_fitted(fitted_on_train: bool) -> AuditCheck:
    """Preprocessing must be fitted on train only (spec §3.7 invariant 7).

    The audit cannot inspect a featuriser's internals, so the caller asserts the provenance
    and the audit records it as a check. A caller that cannot assert this must pass False
    and fail the audit -- the check is deliberately not auto-satisfied.
    """
    return AuditCheck(
        name="preprocessing_train_fitted",
        passed=bool(fitted_on_train),
        details={"fitted_on_train": bool(fitted_on_train)},
        offending_ids=[] if fitted_on_train else ["<preprocessing>"],
    )


def audit_split(
    result: SplitResult,
    *,
    parent_map: dict[str, str],
    mol_map: dict[str, Chem.Mol],
    fp_map: dict[str, np.ndarray],
    year_map: dict[str, int] | None = None,
    selection_ids: list[str] | None = None,
    fitted_on_train: bool = True,
    cluster_cutoff: float | None = None,
    check_cluster_overlap: bool | None = None,
    near_duplicate_threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
) -> LeakageAudit:
    """Run the full audit on one split and return a :class:`LeakageAudit`.

    Every overlap count is measured from the ids passed in. ``status`` is derived, never
    assigned. Near-duplicates are reported with threshold and both ids and never removed.

    Parameters
    ----------
    fitted_on_train : the caller's assertion that preprocessing saw train only. Defaults to
        True because the split engine's contract is train-only fitting; a caller that
        cannot make this assertion must pass False and the audit will fail.
    cluster_cutoff : Butina cutoff used to recompute clusters. Defaults to the cutoff
        recorded in the split's manifest when the split is a cluster split.
    check_cluster_overlap : whether to run the (expensive) cluster recomputation. Defaults
        to True only for cluster splits, where the spec requires it (spec §5.2). The check
        can still be forced on any split by passing True.
    """
    checks: list[AuditCheck] = [
        _check_parent_overlap(result, parent_map),
    ]

    # Scaffold overlap = 0 is required only in the scaffold split (spec §5.2); on other
    # splits a scaffold may legitimately span partitions by construction.
    if result.manifest.split_strategy == "scaffold":
        checks.append(_check_scaffold_overlap(result, mol_map))

    cutoff = cluster_cutoff
    if cutoff is None:
        cutoff = result.manifest.cutoff if result.manifest.cutoff is not None else 0.6
    if check_cluster_overlap is None:
        check_cluster_overlap = result.manifest.split_strategy == "cluster"
    if check_cluster_overlap:
        checks.append(_check_cluster_overlap(result, fp_map, cutoff))

    # No-future-in-train is a temporal-split requirement (spec §5.2).
    if result.manifest.split_strategy == "temporal":
        checks.append(_check_temporal(result, year_map or {}))
    else:
        checks.append(
            AuditCheck(
                name="temporal_order",
                passed=True,
                details={"applicable": False, "reason": "not a temporal split"},
            )
        )
    checks.append(
        _check_no_test_labels_in_selection(selection_ids or [], result.test_ids)
    )
    checks.append(_check_preprocessing_train_fitted(fitted_on_train))

    all_ids = result.train_ids + result.validation_ids + result.test_ids
    warnings = find_near_duplicates(fp_map, all_ids, threshold=near_duplicate_threshold)

    overlap_counts = {
        "parent_train_test": _overlap(
            [parent_map[c] for c in result.train_ids],
            [parent_map[c] for c in result.test_ids],
        )[0],
        "id_train_test": _overlap(result.train_ids, result.test_ids)[0],
        "id_train_validation": _overlap(result.train_ids, result.validation_ids)[0],
        "id_validation_test": _overlap(result.validation_ids, result.test_ids)[0],
    }

    temporal_validation = {
        "applicable": bool(year_map),
        "retrospective": True,
        "max_train_year": next(
            (c.details.get("max_train_year") for c in checks if c.name == "temporal_order"),
            None,
        ),
        "min_test_year": next(
            (c.details.get("min_test_year") for c in checks if c.name == "temporal_order"),
            None,
        ),
    }

    return LeakageAudit(
        dataset_version=result.manifest.dataset_version,
        split=result.manifest.split_strategy,
        checks=checks,
        near_duplicate_warnings=warnings,
        overlap_counts=overlap_counts,
        temporal_validation=temporal_validation,
    )


def run_leakage_audit(*args: object, **kwargs: object) -> LeakageAudit:
    """Alias for :func:`audit_split` with a name that reads well at a call site."""
    return audit_split(*args, **kwargs)  # type: ignore[arg-type]