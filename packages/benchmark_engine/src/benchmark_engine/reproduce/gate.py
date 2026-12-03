"""Phase 1 reproducibility gate: rebuild + verify from frozen config (ticket 11).

One command (``python -m benchmark_engine.reproduce.gate``) runs every stage and then
compares the rebuilt canonical manifest payloads and reports against the committed baseline.
DVC runs the same stage functions via ``--stage``; plain Python runs all of them.

Byte-equality detail: a split manifest carries ``created_at``, a wall-clock timestamp, so
literal equality of the whole JSON file is impossible across runs. The manifest therefore
exposes a canonical serialisation that EXCLUDES ``created_at`` (see
:meth:`SplitManifest.canonical_json`); the gate compares those canonical bytes and their
SHA-256 hashes. The timestamp remains in the full manifest, outside the compared payload.

Invariant: the gate can fail. A changed config, a changed fixture, or a changed baseline
produces a mismatch and exit code 1. Nothing is hardcoded: checksums, hashes, errors and
overlap counts are measured at run time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from chemops.fingerprints import morgan_fingerprint
from chemops.standardize import standardise
from rdkit import Chem
from trustbioeval.cards import validate_dataset_card
from trustbioeval.statistics.bootstrap import bootstrap_ci

from benchmark_engine.contamination import TrivialLookupProbe
from benchmark_engine.datasets.catalog import CATALOG_PATH, load_catalog
from benchmark_engine.datasets.curation import load_egfr_csv
from benchmark_engine.leaderboard.artifacts import (
    ArtifactInputs,
    build_artifact_set,
    environment_lock,
)
from benchmark_engine.leaderboard.schema import aggregate_series, build_leaderboard
from benchmark_engine.leakage.audit import audit_split
from benchmark_engine.splits import (
    cluster_split,
    frontier_split,
    random_split,
    scaffold_split,
    temporal_split,
)
from benchmark_engine.splits.base import SplitResult
from benchmark_engine.splits.manifest import SplitManifest

STAGES: tuple[str, ...] = (
    "curation",
    "splits",
    "audit",
    "probe",
    "leaderboard",
    "artifacts",
    "verify",
)
SPLITS: tuple[str, ...] = (
    "random",
    "scaffold",
    "cluster",
    "temporal",
    "structural_frontier",
)
DEFAULT_PARAMS = "params.yaml"
DEFAULT_RUN = "artifacts/repro/run"
DEFAULT_COMMITTED = "artifacts/repro/committed"

_REQUIRED_PARAMS = (
    "standardisation_version",
    "featurisation_version",
    "curation_version",
    "morgan_radius",
    "morgan_bits",
    "butina_cutoff",
    "tautomer_charge_policy",
    "rdkit_version",
    "split_seed",
    "n_seeds",
    "train_fraction",
    "validation_fraction",
    "dataset_version",
    "source_release",
    "dataset_fixture",
    "near_duplicate_threshold",
    "lookup_match_tolerance",
    "bootstrap_resamples",
    "bootstrap_seed",
    "ci_alpha",
)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON: no NaN/Infinity tokens in any gate artifact.
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_params(root: str | Path, params_path: str | Path = DEFAULT_PARAMS) -> dict[str, Any]:
    """Load frozen config. Missing keys are an error, never a silent default.

    Invariant: every determinism input is explicit in ``params.yaml``; the gate cannot
    invent a value for a parameter the config omits.
    """
    path = Path(root) / params_path
    with open(path, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    if not isinstance(params, dict):
        raise ValueError(f"params file is not a mapping: {path}")
    missing = [key for key in _REQUIRED_PARAMS if key not in params]
    if missing:
        raise ValueError(f"params missing determinism inputs: {missing}")
    return params


def _split_common(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "train_frac": float(params["train_fraction"]),
        "val_frac": float(params["validation_fraction"]),
        "dataset_version": str(params["dataset_version"]),
        "source_release": str(params["source_release"]),
        "curation_version": str(params["curation_version"]),
        "standardisation_version": str(params["standardisation_version"]),
    }


def _build_splits(
    records: list[dict[str, Any]], params: dict[str, Any], *, seed: int | None = None
) -> tuple[dict[str, SplitResult], dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Rebuild all five splits from curated records. Deterministic under frozen config.

    Invariant: ids are sorted before splitting, so input row order cannot change a split.
    The same records + same params + same seed always produce the same partitions and
    canonical manifest payload.
    """
    actual_seed = params["split_seed"] if seed is None else seed
    ids = sorted(r["activity_id"] for r in records if r["primary_eligible"])
    records_by_id = {r["activity_id"]: r for r in records}
    mol_map = {cid: Chem.MolFromSmiles(records_by_id[cid]["smiles"]) for cid in ids}
    if any(m is None for m in mol_map.values()):
        raise ValueError("Curated fixture contains an unparseable SMILES")
    fp_map = {cid: morgan_fingerprint(mol_map[cid]) for cid in ids}  # type: ignore[arg-type]
    parent_map = {cid: records_by_id[cid]["parent_smiles"] for cid in ids}
    year_map = {cid: int(records_by_id[cid]["year"]) for cid in ids}
    common = _split_common(params)
    results: dict[str, SplitResult] = {
        "random": random_split(ids, parent_map, seed=actual_seed, **common),
        "scaffold": scaffold_split(ids, mol_map, seed=actual_seed, **common),  # type: ignore[arg-type]
        "cluster": cluster_split(
            ids, mol_map, seed=actual_seed, cutoff=float(params["butina_cutoff"]), **common  # type: ignore[arg-type]
        ),
        "temporal": temporal_split(ids, year_map, seed=actual_seed, **common),
        "structural_frontier": frontier_split(ids, mol_map, seed=actual_seed, **common),  # type: ignore[arg-type]
    }
    folds = {
        name: {
            "train_ids": list(r.train_ids),
            "validation_ids": list(r.validation_ids),
            "test_ids": list(r.test_ids),
        }
        for name, r in results.items()
    }
    return results, folds, {"mol_map": mol_map, "fp_map": fp_map, "parent_map": parent_map, "year_map": year_map}


def _stage_curation(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 1: standardise and label the fixture; censored rows stay out of primary."""
    fixture = root / params["dataset_fixture"]
    labels = load_egfr_csv(fixture)
    with open(fixture, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != len(labels):
        raise ValueError("Fixture row count and label count disagree")
    records: list[dict[str, Any]] = []
    for row, label in zip(rows, labels):
        rec = standardise(row["smiles"])
        records.append(
            {
                "activity_id": row["activity_id"],
                "smiles": row["smiles"],
                "compound_id": rec.compound_id,
                "parent_smiles": rec.canonical_smiles,
                "year": int(row["document_year"]),
                "label": label.to_dict(),
                "primary_eligible": label.primary_eligible,
            }
        )
    curation = {
        "fixture": str(Path(params["dataset_fixture"]).as_posix()),
        "fixture_sha256": _sha256_file(fixture),
        "n_rows": len(records),
        "n_primary": sum(1 for r in records if r["primary_eligible"]),
        "n_censored": sum(1 for r in records if r["label"]["original_modifier"] != "="),
        "records": records,
    }
    _write_json(out / "curation.json", curation)


def _stage_splits(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 2: all five splits; canonical payload and hash written beside full manifest."""
    curation = _read_json(out / "curation.json")
    results, folds, _ = _build_splits(curation["records"], params)
    hashes: dict[str, str] = {}
    (out / "canonical").mkdir(parents=True, exist_ok=True)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        manifest: SplitManifest = result.manifest
        (out / "canonical" / f"{name}.json").write_text(
            manifest.canonical_json(), encoding="utf-8", newline="\n"
        )
        (out / "manifests" / f"{name}.json").write_text(
            manifest.to_json(), encoding="utf-8", newline="\n"
        )
        hashes[name] = manifest.manifest_hash()
    _write_json(out / "folds.json", folds)
    _write_json(out / "manifest_hashes.json", hashes)


def _stage_audit(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 3: leakage audit; every overlap count measured, never written as a literal."""
    curation = _read_json(out / "curation.json")
    results, _, aux = _build_splits(curation["records"], params)
    reports: dict[str, Any] = {}
    for name, result in results.items():
        audit = audit_split(
            result,
            parent_map=aux["parent_map"],
            mol_map=aux["mol_map"],
            fp_map=aux["fp_map"],
            year_map=aux["year_map"],
            selection_ids=list(result.validation_ids),
            near_duplicate_threshold=float(params["near_duplicate_threshold"]),
        )
        reports[name] = audit.to_dict()
    _write_json(out / "leakage_audit.json", {"splits": reports})


def _probe_for_split(
    result: SplitResult,
    labels: dict[str, float],
    fp_map: dict[str, np.ndarray],
    params: dict[str, Any],
    *,
    endpoint: str = "egfr_pic50",
) -> dict[str, Any]:
    """Train-mean baseline vs 1-NN lookup on one fold. All errors are measured."""
    train_mean = float(np.mean([labels[cid] for cid in result.train_ids]))
    predictions = {cid: train_mean for cid in labels}
    probe = TrivialLookupProbe(tolerance=float(params["lookup_match_tolerance"]))
    return probe.run(
        endpoint=endpoint,
        result=result,
        labels=labels,
        model_predictions=predictions,
        fp_map=fp_map,
    )


def _stage_probe(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 4: trivial-lookup probe on every fold."""
    curation = _read_json(out / "curation.json")
    results, _, aux = _build_splits(curation["records"], params)
    labels = {
        r["activity_id"]: float(r["label"]["pic50"])
        for r in curation["records"]
        if r["primary_eligible"] and r["label"]["pic50"] is not None
    }
    probes = {
        name: _probe_for_split(result, labels, aux["fp_map"], params)
        for name, result in results.items()
    }
    _write_json(out / "probe.json", probes)


def _stage_leaderboard(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 5: one measured leaderboard row set, five seeds, bootstrap CIs."""
    curation = _read_json(out / "curation.json")
    hashes = _read_json(out / "manifest_hashes.json")
    labels = {
        r["activity_id"]: float(r["label"]["pic50"])
        for r in curation["records"]
        if r["primary_eligible"] and r["label"]["pic50"] is not None
    }
    series: list[Any] = []
    for name in SPLITS:
        per_seed: list[float] = []
        for seed in range(int(params["n_seeds"])):
            results, _, aux = _build_splits(curation["records"], params, seed=seed)
            fold = _probe_for_split(results[name], labels, aux["fp_map"], params)
            per_seed.append(float(fold["fold"]["model_error"]))
        _, ci_low, ci_high = bootstrap_ci(
            np.asarray(per_seed, dtype=float),
            n_bootstrap=int(params["bootstrap_resamples"]),
            alpha=float(params["ci_alpha"]),
            seed=int(params["bootstrap_seed"]),
        )
        result = _build_splits(curation["records"], params)[0][name]
        series.append(
            aggregate_series(
                endpoint="egfr_pic50",
                split=name,
                model="train_mean_fixture_baseline",
                model_version="fixture-v1",
                metric="mae",
                n_train=len(result.train_ids),
                n_test=len(result.test_ids),
                applicability_domain_summary="not_measured_for_fixture",
                abstention_coverage=0.0,
                dataset_version=str(params["dataset_version"]),
                split_manifest_hash=hashes[name],
                per_seed=per_seed,
                ci_low=ci_low,
                ci_high=ci_high,
            )
        )
    _write_json(out / "leaderboard.json", [r.to_dict() for r in build_leaderboard(series)])


def _stage_artifacts(root: Path, params: dict[str, Any], out: Path) -> None:
    """Stage 6: twelve-file artifact set plus a root-level real environment.lock."""
    curation = _read_json(out / "curation.json")
    hashes = _read_json(out / "manifest_hashes.json")
    audits = _read_json(out / "leakage_audit.json")
    probes = _read_json(out / "probe.json")
    rows = _read_json(out / "leaderboard.json")
    entries = load_catalog(CATALOG_PATH)
    card = next(e.to_card() for e in entries if e.key == "egfr_ic50")
    card["notes"] += " Reproducibility run on a synthetic fixture; no real dataset is present."
    if validate_dataset_card(card):
        raise ValueError("Dataset card for artifact set failed validation")
    split_manifest = {
        name: {
            "canonical": json.loads((out / "canonical" / f"{name}.json").read_text(encoding="utf-8")),
            "manifest_hash": hashes[name],
            "created_at": json.loads((out / "manifests" / f"{name}.json").read_text(encoding="utf-8"))[
                "created_at"
            ],
        }
        for name in SPLITS
    }
    confidence: dict[str, Any] = {}
    for row in rows:
        confidence.setdefault(
            row["split"],
            {"endpoint": row["endpoint"], "metric": row["metric"], "ci_low": row["ci_low"], "ci_high": row["ci_high"]},
        )
    report_lines = [
        "# Phase 1 reproducibility fixture run",
        "",
        f"Fixture: {curation['fixture']} (sha256 {curation['fixture_sha256']}).",
        f"Rows: {curation['n_rows']}; primary: {curation['n_primary']}; censored: {curation['n_censored']}.",
        "All values below are measured on the synthetic fixture, not on a real dataset.",
        "",
        "## Split manifest hashes (canonical payload, excludes created_at)",
        "",
    ]
    report_lines.extend(f"- {name}: {hashes[name]}" for name in SPLITS)
    report_lines.extend(
        [
            "",
            "## Leakage status",
            "",
        ]
    )
    report_lines.extend(
        f"- {name}: {audits['splits'][name]['audit_status']}" for name in SPLITS
    )
    inputs = ArtifactInputs(
        dataset_card=card,
        model_cards=None,
        protocol={
            "params": params,
            "stages": list(STAGES[:-1]),
            "fixture_sha256": curation["fixture_sha256"],
        },
        split_manifest=split_manifest,
        metrics={"probe": probes, "leaderboard": rows},
        predictions=[{"split": name, "ids": folds_ids} for name, folds_ids in _read_json(out / "folds.json").items()],
        confidence_intervals=confidence,
        calibration_report=None,
        risk_coverage=None,
        leakage_audit=audits,
        report_md="\n".join(report_lines) + "\n",
    )
    artifact_dir = out / "artifacts"
    written = build_artifact_set(artifact_dir, inputs)
    lock = environment_lock()
    (root / "environment.lock").write_text(
        json.dumps(lock, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8", newline="\n"
    )
    _write_json(out / "artifact_files.json", {"declared": written, "actual": sorted(p.name for p in artifact_dir.iterdir())})


@dataclass(frozen=True)
class GateResult:
    """Gate outcome. ``passed`` is derived from checks, never assigned."""

    checks: tuple[tuple[str, bool, str], ...]

    @property
    def passed(self) -> bool:
        return all(passed for _, passed, _ in self.checks)

    @property
    def failures(self) -> list[str]:
        return [name for name, passed, _ in self.checks if not passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in self.checks],
        }


def verify_gate(
    root: str | Path,
    params: dict[str, Any],
    out: str | Path,
    committed: str | Path,
) -> GateResult:
    """Compare rebuilt outputs to the committed baseline. Can fail.

    Invariant: every check is measured from files on disk. No check can pass because of a
    literal in code, and a missing file is a failure with a named detail.
    """
    out_dir, base_dir = Path(out), Path(committed)
    checks: list[tuple[str, bool, str]] = []
    lock = environment_lock()
    pin_ok = lock.get("rdkit") == params["rdkit_version"]
    checks.append(
        (
            "config_rdkit_matches_environment",
            pin_ok,
            f"params={params['rdkit_version']!r}, installed={lock.get('rdkit')!r}",
        )
    )
    manifests_ok = True
    manifest_detail: list[str] = []
    for name in SPLITS:
        rebuilt = out_dir / "canonical" / f"{name}.json"
        baseline = base_dir / "canonical" / f"{name}.json"
        if not rebuilt.is_file() or not baseline.is_file():
            manifests_ok = False
            manifest_detail.append(f"{name}: missing file")
        elif rebuilt.read_bytes() != baseline.read_bytes():
            manifests_ok = False
            manifest_detail.append(f"{name}: canonical bytes differ")
    checks.append(("canonical_manifest_bytes_match", manifests_ok, "; ".join(manifest_detail) or "5/5 match"))

    if (out_dir / "manifest_hashes.json").is_file() and (base_dir / "manifest_hashes.json").is_file():
        rebuilt_hashes = _read_json(out_dir / "manifest_hashes.json")
        baseline_hashes = _read_json(base_dir / "manifest_hashes.json")
        hashes_ok = rebuilt_hashes == baseline_hashes
        hash_detail = ", ".join(f"{k}:{v[:8]}" for k, v in rebuilt_hashes.items())
    else:
        hashes_ok = False
        hash_detail = "missing manifest_hashes.json"
    checks.append(("manifest_hashes_match", hashes_ok, hash_detail))

    for label, filename in (("leakage_report_matches", "leakage_audit.json"), ("probe_matches", "probe.json")):
        rebuilt_path, base_path = out_dir / filename, base_dir / filename
        same = (
            rebuilt_path.is_file()
            and base_path.is_file()
            and rebuilt_path.read_bytes() == base_path.read_bytes()
        )
        checks.append((label, same, filename if same else f"{filename}: bytes differ or missing"))

    audits_path = out_dir / "leakage_audit.json"
    if audits_path.is_file():
        reports = _read_json(audits_path)["splits"]
        statuses_ok = all(r["audit_status"] == "pass" for r in reports.values())
        counts = {
            name: {k: v for k, v in r["overlap_counts"].items() if v != 0}
            for name, r in reports.items()
        }
        counts_ok = all(not bad for bad in counts.values())
        detail = f"statuses={[r['audit_status'] for r in reports.values()]}, nonzero={counts}"
    else:
        statuses_ok = counts_ok = False
        detail = "leakage_audit.json missing"
    checks.append(("leakage_status_pass", statuses_ok, detail))
    checks.append(("overlap_counts_zero", counts_ok, detail))

    leaderboard_path = out_dir / "leaderboard.json"
    if leaderboard_path.is_file() and (out_dir / "manifest_hashes.json").is_file():
        rows = _read_json(leaderboard_path)
        hashes = _read_json(out_dir / "manifest_hashes.json")
        refs_ok = bool(rows) and all(r["split_manifest_hash"] == hashes[r["split"]] for r in rows)
        refs_detail = f"{len(rows)} rows reference measured manifest hashes"
    else:
        refs_ok = False
        refs_detail = "leaderboard or hashes missing"
    checks.append(("leaderboard_references_manifest_hash", refs_ok, refs_detail))

    artifact_files = _read_json(out_dir / "artifact_files.json") if (out_dir / "artifact_files.json").is_file() else {}
    declared = artifact_files.get("declared", [])
    actual = artifact_files.get("actual", [])
    expected = {
        name if name.endswith((".json", ".yaml", ".csv", ".parquet", ".lock", ".md")) else f"{name}.json"
        for name in declared
    }
    artifacts_ok = bool(declared) and expected == set(actual) and (root / "environment.lock").is_file()
    checks.append(
        (
            "artifacts_complete_with_environment_lock",
            artifacts_ok,
            (
                f"declared={len(declared)}, expected={len(expected)}, actual={len(actual)}, "
                f"missing={sorted(expected - set(actual))}, lock={(root / 'environment.lock').is_file()}"
            ),
        )
    )
    return GateResult(checks=tuple(checks))


def _stage_verify(root: Path, params: dict[str, Any], out: Path, committed: Path) -> GateResult:
    result = verify_gate(root, params, out, committed)
    _write_json(out / "gate_result.json", result.to_dict())
    return result


_STAGE_FNS = {
    "curation": _stage_curation,
    "splits": _stage_splits,
    "audit": _stage_audit,
    "probe": _stage_probe,
    "leaderboard": _stage_leaderboard,
    "artifacts": _stage_artifacts,
}


def run_all_stages(root: str | Path, params: dict[str, Any], out: str | Path) -> list[str]:
    """Execute the six build stages in order. Returns the stage names executed."""
    root_path, out_path = Path(root).resolve(), Path(out)
    for name in STAGES[:-1]:
        _STAGE_FNS[name](root_path, params, out_path)
    return list(STAGES[:-1])


def _save_baseline(out: Path, committed: Path) -> None:
    """Measure-derived baseline. Explicit flag only; never called by the normal gate."""
    if committed.exists():
        shutil.rmtree(committed)
    (committed / "canonical").mkdir(parents=True)
    for name in SPLITS:
        shutil.copy2(out / "canonical" / f"{name}.json", committed / "canonical" / f"{name}.json")
    for filename in ("manifest_hashes.json", "leakage_audit.json", "probe.json"):
        shutil.copy2(out / filename, committed / filename)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Full run by default; ``--stage`` runs one DVC stage."""
    parser = argparse.ArgumentParser(description="Phase 1 reproducibility gate (ticket 11)")
    parser.add_argument("--root", default=None, help="repo root (default: cwd)")
    parser.add_argument("--params", default=DEFAULT_PARAMS)
    parser.add_argument("--out", default=DEFAULT_RUN)
    parser.add_argument("--committed", default=DEFAULT_COMMITTED)
    parser.add_argument("--stage", choices=STAGES, default=None)
    parser.add_argument("--commit-baseline", action="store_true", help="regenerate committed baseline")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path.cwd().resolve()
    params = load_params(root, args.params)
    out, committed = root / args.out, root / args.committed
    if args.commit_baseline:
        run_all_stages(root, params, out)
        _save_baseline(out, committed)
        print(f"Baseline regenerated from fixture: {committed}")
        return 0
    if args.stage == "verify":
        result = _stage_verify(root, params, out, committed)
    elif args.stage:
        _STAGE_FNS[args.stage](root, params, out)
        print(f"Stage {args.stage}: done")
        return 0
    else:
        executed = run_all_stages(root, params, out)
        print("Stages executed: " + ", ".join(executed))
        hashes = _read_json(out / "manifest_hashes.json")
        for name in SPLITS:
            print(f"manifest_hash {name}: {hashes[name]}")
        artifact_files = _read_json(out / "artifact_files.json")["actual"]
        print("Artifact files: " + ", ".join(artifact_files))
        result = _stage_verify(root, params, out, committed)
    for name, passed, detail in result.checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print(f"GATE: {'PASS' if result.passed else 'FAIL'}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
