"""Rung availability probe (spec §4.1 ranks 4-6, AGENTS rule 2 / task corollary).

An unavailable rung is a *measured* fact, recorded as one: the required artifact names and
the absent runtime are probed at call time, never assumed. Nothing here ever invents a
metric, a weight file, a substitute representation or a placeholder number.

Probes are real:
* ``module`` absence is probed with :func:`importlib.util.find_spec` — no import side effects;
* ``artifact`` absence is probed against the repository root (the directory that carries
  ``pyproject.toml``). A file that is not present is not there; a file that *is* present is
  still not loadable as a rung here (no MapLight/GIN code exists in the repo), which the
  module probe covers.
* ``registry`` (the ladder-top pretrained weights) is probed by
  :func:`chemeleon_weight_registration`: present iff the artifact exists on disk, its measured
  SHA-256 content hash matches the recorded provenance hash, and source plus card reference
  are recorded. An unverified registration is a measured absence, never a stand-in.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path

from benchmark_engine.models.ladder import PretrainedWeightRegistry

#: Explicit root for installed/container deployments; source checkout falls back to
#: the repository anchor. This avoids treating package ancestry as a data root.
REPO_ROOT = Path(
    os.environ.get(
        "AI_DISCOVERY_REPO_ROOT",
        str(Path(__file__).resolve().parents[5]),
    )
)

#: Model version recorded for the rungs that cannot run in this environment. It names the
#: frozen spec row, so a leaderboard/card reader can tell *which* rung is absent.
MODEL_VERSION = "ladder-v1"

#: Kinds of unavailability recorded for a rung. A module kind is a runtime absence, an
#: artifact kind a missing weight or fingerprint file; a registry kind a pretrained-weight
#: entry that is not a verified registration. All three are probed facts.
KIND_MODULE = "module"
KIND_ARTIFACT = "artifact"
KIND_REGISTRY = "registry"

#: Provenance declaration for the ladder-top weight artifact (spec §8 A1). Nothing here is
#: fetched or fabricated: the fields are the registration the rung needs, and ``sha256`` is
#: the slot a verified artifact fills. It is ``None`` because no artifact exists in this
#: environment, so the rung is recorded as unavailable rather than registered.
CHEMELEON_WEIGHT_PATH = "artifacts/models/chemeleon/chemeleon.pt"
CHEMELEON_PROVENANCE: dict[str, object] = {
    "model": "chemprop-v2-chemeleon",
    "artifact_name": "chemeleon.pt",
    "artifact_path": CHEMELEON_WEIGHT_PATH,
    "sha256": None,
    "source": (
        "CheMeleon pretrained D-MPNN weights (arXiv:2506.15792); peer-reviewed status "
        "[NEEDS VERIFICATION]"
    ),
    "card_reference": "model_cards/<endpoint>--chemprop-v2-chemeleon.yaml",
    "licence": "[NEEDS VERIFICATION]",
}


def chemeleon_weight_registration() -> dict[str, object]:
    """Probe the ladder-top weight registration (spec §8 A1). Returns a measured record.

    Statuses, each a measured fact rather than an assumption:
    * ``verified`` — the artifact exists and its measured SHA-256 content hash equals the
      recorded provenance hash; a :class:`~benchmark_engine.models.ladder.PretrainedWeightRegistry`
      entry is returned, so the rung's provenance and hash are reproducible.
    * ``hash_mismatch`` — the artifact exists but its content hash is not the recorded one.
    * ``unverified`` — the artifact is absent, or no provenance hash is recorded to verify the
      measured one against. The measured reasons say which.
    """
    record: dict[str, object] = {
        "model": CHEMELEON_PROVENANCE["model"],
        "artifact_name": CHEMELEON_PROVENANCE["artifact_name"],
        "artifact_path": CHEMELEON_PROVENANCE["artifact_path"],
        "source": CHEMELEON_PROVENANCE["source"],
        "card_reference": CHEMELEON_PROVENANCE["card_reference"],
        "licence": CHEMELEON_PROVENANCE["licence"],
        "recorded_sha256": CHEMELEON_PROVENANCE["sha256"],
        "artifact_present": False,
        "measured_sha256": None,
        "registry": None,
        "reasons": [],
    }
    path = REPO_ROOT / str(CHEMELEON_PROVENANCE["artifact_path"])
    if not path.is_file():
        record["status"] = "unverified"
        record["reasons"] = [
            (
                f"artifact unavailable: {CHEMELEON_PROVENANCE['artifact_path']} is not present "
                "in the repository, and no weight file is downloaded or fabricated here"
            )
        ]
        return record
    record["artifact_present"] = True
    registry = PretrainedWeightRegistry(
        artifact_path=path,
        source=str(CHEMELEON_PROVENANCE["source"]),
        card_reference=str(CHEMELEON_PROVENANCE["card_reference"]),
    )
    artifact_hash = registry.artifact_hash
    record["measured_sha256"] = artifact_hash
    recorded = CHEMELEON_PROVENANCE["sha256"]
    if recorded is None:
        record["status"] = "unverified"
        record["reasons"] = [
            (
                "artifact present but no provenance sha256 is recorded, so the measured content "
                "hash cannot be verified; record the hash with the artifact (spec §8 A1)"
            )
        ]
        return record
    if artifact_hash != recorded:
        record["status"] = "hash_mismatch"
        record["reasons"] = [
            (
                "artifact present but its measured sha256 does not match the recorded provenance "
                "hash; the rung top cannot be initialised from an unverified weight file"
            )
        ]
        return record
    record["status"] = "verified"
    record["registry"] = registry.to_dict()
    return record


@dataclass(frozen=True)
class RequiredComponent:
    """One thing a rung needs and does not have."""

    kind: str  # UnavailableKind.*
    module: str | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "module": self.module,
            "detail": self.detail,
        }

    @property
    def reason(self) -> str:
        mod = f" (module {self.module})" if self.module else ""
        return f"{self.kind} unavailable{mod}: {self.detail}"


@dataclass(frozen=True)
class Availability:
    """Availability of one rung at one point in a ladder run."""

    endpoint: str
    model: str
    model_version: str
    split: str
    available: bool
    kind: str | None = None
    required: tuple[RequiredComponent, ...] = field(default_factory=tuple)

    @property
    def reason(self) -> str:
        if self.available:
            return "rung available"
        joined = "; ".join(c.reason for c in self.required)
        return (
            f"rung '{self.model}' (spec {self.model_version}) is unavailable on endpoint "
            f"'{self.endpoint}', split '{self.split}': {joined}. "
            "No metric was computed, estimated, imputed or simulated for this rung."
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "endpoint": self.endpoint,
            "model": self.model,
            "model_version": self.model_version,
            "split": self.split,
            "available": self.available,
            "kind": self.kind,
            "required": [c.to_dict() for c in self.required],
            "reason": self.reason,
        }


def module_present(module: str) -> bool:
    """True iff the module can be located. No import is performed."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def artifact_present(path: str) -> bool:
    """True iff the named artifact exists under the repository root."""
    return (REPO_ROOT / path).is_file()


#: One entry per rung that cannot run here. Each entry is what the spec names as required for
#: that rung; the probe below records which piece is actually absent.
_REQUIRED: dict[str, tuple[tuple[str, str, str], ...]] = {
    # model: ((kind, module-or-path, detail), ...)
    "gbdt-maplight-gin": (
        ("module", "maplight", "MapLight fingerprint package is not installed in this environment"),
        (
            "artifact",
            "artifacts/models/maplight_fp/maplight.pkl",
            "MapLight fingerprint artifact is not downloaded and not present in the repository",
        ),
        ("module", "gin_embeddings", "GIN embedding package is not installed in this environment"),
        (
            "artifact",
            "artifacts/models/gin_embeddings/gin_pretrained.pt",
            "pretrained GIN weight artifact is not downloaded and not present in the repository",
        ),
    ),
    "chemprop-v2-random": (
        ("module", "torch", "PyTorch runtime is not installed in this environment"),
        ("module", "chemprop", "Chemprop is not installed in this environment"),
    ),
    "chemprop-v2-chemeleon": (
        ("module", "torch", "PyTorch runtime is not installed in this environment"),
        ("module", "chemprop", "Chemprop is not installed in this environment"),
        (
            "artifact",
            "artifacts/models/chemeleon/chemeleon.pt",
            "CheMeleon pretrained-weight artifact is not present in the repository",
        ),
        (
            "registry",
            "chemprop-v2-chemeleon",
            (
                "CheMeleon pretrained-weight registration is not verified: no artifact and a "
                "verified SHA-256 content hash are required before this rung can run (spec §8 A1)"
            ),
        ),
    ),
}


def unavailable_models() -> tuple[str, ...]:
    """Rung names that this environment cannot run, in ladder order."""
    from benchmark_engine.models.ladder import MODEL_LADDER

    return tuple(m for m in MODEL_LADDER if m in _REQUIRED)


def availability_for(
    model_name: str,
    *,
    endpoint: str,
    split: str,
    model_version: str = MODEL_VERSION,
) -> Availability:
    """Probe one rung and record why it is available or absent.

    Available rungs need no components and return ``available=True`` with an empty
    ``required`` list. Unavailable rungs return every component the probe actually found
    missing, so the absence is auditable rather than asserted.
    """
    required = _REQUIRED.get(model_name)
    if required is None:
        return Availability(
            endpoint=endpoint,
            model=model_name,
            model_version=model_version,
            split=split,
            available=True,
        )
    missing: list[RequiredComponent] = []
    for kind, module_or_path, detail in required:
        if kind == KIND_MODULE:
            present = module_present(module_or_path)
        elif kind == KIND_ARTIFACT:
            present = artifact_present(module_or_path)
        else:
            # A registry kind is measured by the provenance probe: present iff the entry is
            # a verified registration (artifact on disk, recorded hash matches content).
            registration = chemeleon_weight_registration()
            present = registration["status"] == "verified" and registration["registry"] is not None
        if not present:
            missing.append(RequiredComponent(kind=kind, module=module_or_path, detail=detail))
    if missing:
        # A missing artifact outranks a missing runtime in the recorded kind: the weight
        # file is what the spec names first, and a runtime alone does not make the rung
        # runnable. Both kinds are still listed in ``required``.
        kind = (
            KIND_ARTIFACT
            if any(c.kind == KIND_ARTIFACT for c in missing)
            else KIND_MODULE
            if any(c.kind == KIND_MODULE for c in missing)
            else KIND_REGISTRY
        )
        return Availability(
            endpoint=endpoint,
            model=model_name,
            model_version=model_version,
            split=split,
            available=False,
            kind=kind,
            required=tuple(missing),
        )
    return Availability(
        endpoint=endpoint,
        model=model_name,
        model_version=model_version,
        split=split,
        available=True,
    )
