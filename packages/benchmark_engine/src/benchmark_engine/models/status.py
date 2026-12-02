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
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

#: Repository root, from src/benchmark_engine/ -> repo. The same anchor catalog.py uses.
REPO_ROOT = Path(__file__).resolve().parents[5]

#: Model version recorded for the rungs that cannot run in this environment. It names the
#: frozen spec row, so a leaderboard/card reader can tell *which* rung is absent.
MODEL_VERSION = "ladder-v1"

#: Kinds of unavailability recorded for a rung. A module kind is a runtime absence, an
#: artifact kind a missing weight or fingerprint file; both are probed facts.
KIND_MODULE = "module"
KIND_ARTIFACT = "artifact"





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
        ("artifact", "artifacts/models/maplight_fp/maplight.pkl",
         "MapLight fingerprint artifact is not downloaded and not present in the repository"),
        ("module", "gin_embeddings", "GIN embedding package is not installed in this environment"),
        ("artifact", "artifacts/models/gin_embeddings/gin_pretrained.pt",
         "pretrained GIN weight artifact is not downloaded and not present in the repository"),
    ),
    "chemprop-v2-random": (
        ("module", "torch", "PyTorch runtime is not installed in this environment"),
        ("module", "chemprop", "Chemprop is not installed in this environment"),
    ),
    "chemprop-v2-chemeleon": (
        ("module", "torch", "PyTorch runtime is not installed in this environment"),
        ("module", "chemprop", "Chemprop is not installed in this environment"),
        ("artifact", "artifacts/models/chemeleon/chemeleon.pt",
         "CheMeleon pretrained-weight artifact is not present in the repository"),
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
        else:
            present = artifact_present(module_or_path)
        if not present:
            missing.append(
                RequiredComponent(kind=kind, module=module_or_path, detail=detail)
            )
    if missing:
        # A missing artifact outranks a missing runtime in the recorded kind: the weight
        # file is what the spec names first, and a runtime alone does not make the rung
        # runnable. Both kinds are still listed in ``required``.
        kind = (
            KIND_ARTIFACT
            if any(c.kind == KIND_ARTIFACT for c in missing)
            else KIND_MODULE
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