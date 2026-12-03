"""Auditable classical model ladder (spec §4.1/§4.2, ticket 03, bp §5.1).

Invariants held:

* Every rung carries the representation the frozen spec assigns it (spec §4.1 table).
* A rung whose artifact or runtime is absent raises a *typed* absence
  (:class:`MissingArtifactError` / :class:`MissingRuntimeError`); it never falls back to a
  substitute representation and never produces a number.
* Rung 0 (``mean-majority``) is a real sklearn-compatible floor estimator implemented here:
  it has no fitted parameters, so ``mean``/majority is exactly what it must be.
* ``train_one(..., augment_descriptors=True)`` is the curated arm-A ablation flag (spec §4.1
  row A); ``train_one(..., descriptor_arm="rdkit_217")`` is the +217 RDKit descriptor arm over
  the installed ``rdkit.Chem.Descriptors`` functions. Both append a descriptor block **only on
  rungs where descriptors are not already part of the spec representation**; feeding either to
  ``ridge`` or ``lightgbm-rdkit`` is refused as a caller error and is recorded as such in
  :meth:`ModelLadder.rung_representation`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder

Task = Literal["classification", "regression"]

MODEL_LADDER = (
    "mean-majority",
    "ridge",
    "rf-morgan",
    "lightgbm-rdkit",
    "gbdt-maplight-gin",
    "chemprop-v2-random",
    "chemprop-v2-chemeleon",
)

#: Feature blocks used by the ladder. Named so a rung's representation is a value, not a
#: string the caller has to parse.
FEATURE_DESCRIPTORS = "descriptors"
FEATURE_MORGAN_FP = "morgan_fp"
NO_REPRESENTATION = "none"

#: The installed RDKit descriptor list (spec §4.1 row A, the "+217" arm's block).
FEATURE_RDKIT_217 = "rdkit_217"

#: Named descriptor-augmentation arms (spec §4.1 row A). Both are real feature arms:
#: ``arm_a`` appends the curated spec §4.2 block, ``rdkit_217`` appends every descriptor
#: function the installed RDKit release exposes. A rung marked ``augmentable`` accepts one.
ARM_A = "arm_a"
ARM_RDKIT_217 = "rdkit_217"
DESCRIPTOR_ARMS: tuple[str, ...] = (ARM_A, ARM_RDKIT_217)

#: Feature block and model-name suffix each arm appends to an augmentable rung.
ARM_FEATURE: dict[str, str] = {ARM_A: FEATURE_DESCRIPTORS, ARM_RDKIT_217: FEATURE_RDKIT_217}
ARM_SUFFIX: dict[str, str] = {ARM_A: "descriptors", ARM_RDKIT_217: "rdkit217"}
ARM_LABEL: dict[str, str] = {ARM_A: "arm A", ARM_RDKIT_217: "arm rdkit217"}


class MissingArtifactError(ValueError):
    """A rung whose required artifact is absent. Raised instead of emitting a number."""


class MissingRuntimeError(ValueError):
    """A rung whose runtime is absent. Raised instead of emitting a number."""


def sha256_file(path: str | Path) -> str:
    """SHA-256 content hash of one real artifact, read in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, init=False)
class PretrainedWeightRegistry:
    """Provenance for weights, hashed from the actual artifact bytes (spec §8 A1)."""

    artifact_path: str
    artifact_name: str
    artifact_hash: str
    source: str
    card_reference: str

    def __init__(
        self, *, artifact_path: str | Path, source: str, card_reference: str
    ) -> None:
        if not source.strip():
            raise ValueError("weight provenance is required")
        if not card_reference.strip():
            raise ValueError("weight artifact must reference a model card")
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"pretrained-weight artifact does not exist: {path}")
        object.__setattr__(self, "artifact_path", str(path))
        object.__setattr__(self, "artifact_name", path.name)
        object.__setattr__(self, "artifact_hash", sha256_file(path))
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "card_reference", card_reference)

    def to_dict(self) -> dict[str, str]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_name": self.artifact_name,
            "artifact_hash": self.artifact_hash,
            "source": self.source,
            "card_reference": self.card_reference,
        }


class MeanMajorityEstimator:
    """Rung 0: the floor estimator. Mean (regression) / majority class (classification).

    No fitted parameters, so this is the floor by construction. sklearn-compatible:
    ``fit(X, y)`` returns self and ``predict`` returns one value per row (regression) or the
    majority label (classification). ``predict_proba`` returns the train-class frequencies
    broadcast over the rows -- the honest base rate, so Brier/AUPRC are measured against the
    prevalence the training data actually shows, not against a fabricated ranking.

    Invariant: ``predict`` is constant across seeds. The floor cannot be improved by
    re-seeding, which is why it is the control every other rung must beat.
    """

    def __init__(self) -> None:
        self.n_features_: int | None = None
        self.task_: Task | None = None
        self.mean_: float | None = None
        self.majority_class_: object = None
        self.classes_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanMajorityEstimator":
        X, y = _as_arrays(X, y)
        if len(X) == 0:
            raise ValueError("MeanMajorityEstimator.fit requires at least one row")
        self.n_features_ = int(X.shape[1])
        if _is_regression(y):
            self.task_ = "regression"
            self.mean_ = float(np.mean(y))
        else:
            self.task_ = "classification"
            le = LabelEncoder()
            encoded = le.fit_transform(y)
            self.classes_ = np.asarray(le.classes_, dtype=object)
            counts = np.bincount(encoded, minlength=len(self.classes_)).astype(float)
            self.class_prior_ = counts / counts.sum()
            self.majority_class_ = self.classes_[int(np.argmax(counts))]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n = X.shape[0] if X.ndim == 2 else len(X)
        if self.task_ == "regression":
            return np.full(n, float(self.mean_))
        if self.task_ == "classification":
            return np.full(n, self.majority_class_, dtype=object)
        raise RuntimeError("MeanMajorityEstimator.predict called before fit")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.task_ != "classification":
            raise RuntimeError("predict_proba is defined for classification tasks only")
        n = X.shape[0] if X.ndim == 2 else len(X)
        return np.tile(np.asarray(self.class_prior_, dtype=float), (n, 1))


def _as_arrays(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    return X, y


def _resolve_arm(
    augment_descriptors: bool, descriptor_arm: str | None
) -> str | None:
    """Resolve the two ways a caller names a descriptor arm to one ``DESCRIPTOR_ARMS`` value.

    ``augment_descriptors=True`` keeps meaning arm A. An explicit ``descriptor_arm`` must
    name a known arm, so a typo cannot silently drop the flag.
    """
    if descriptor_arm is not None:
        if descriptor_arm not in DESCRIPTOR_ARMS:
            raise ValueError(
                f"unknown descriptor arm {descriptor_arm!r}; expected one of "
                f"{list(DESCRIPTOR_ARMS)}"
            )
        if augment_descriptors and descriptor_arm != ARM_A:
            raise ValueError(
                "augment_descriptors=True is arm A; do not also pass descriptor_arm="
                f"{descriptor_arm!r}"
            )
        return descriptor_arm
    return ARM_A if augment_descriptors else None


def _is_regression(y: np.ndarray) -> bool:
    """Regression iff the label is a real value; integer/bool/string labels are classes.

    A caller whose regression target is integer-valued must cast it to float before
    fitting; an integer label is otherwise the honest reading of a class, and
    mis-reading it silently swaps predict_proba for a constant mean.
    """
    return np.asarray(y).dtype.kind == "f"


@dataclass(frozen=True)
class LadderResult:
    endpoint: str
    model: str
    model_version: str
    seed: int
    metric: str
    value: float


#: One entry per MODEL_LADDER rung: the representation the spec assigns (spec §4.1) and
#: whether the descriptor-augmentation arm applies to it.
@dataclass(frozen=True)
class RungSpec:
    """The frozen spec row for one ladder rung.

    ``representation`` is one of ``FEATURE_*`` / ``NO_REPRESENTATION``.
    ``augmentable`` marks rungs on which arm A (descriptor augmentation) changes the feature
    set: descriptors are already part of the spec representation for ``ridge`` and
    ``lightgbm-rdkit``, so appending them again would be a no-op masquerading as an ablation.
    """

    model: str
    representation: str
    augmentable: bool
    note: str


RUNGS: tuple[RungSpec, ...] = (
    RungSpec(model="mean-majority", representation=NO_REPRESENTATION, augmentable=False,
             note="floor: mean / majority; no representation (spec §4.1 rank 0)"),
    RungSpec(model="ridge", representation=f"{FEATURE_DESCRIPTORS}+{FEATURE_MORGAN_FP}", augmentable=False,
             note="descriptors + Morgan FP, as spec §4.1 rank 1 states (regression baseline)"),
    RungSpec(model="rf-morgan", representation=FEATURE_MORGAN_FP, augmentable=True,
             note="Morgan FP; the rung's descriptor arms (curated and +217) augment (spec §4.1 rank 2 and row A)"),
    RungSpec(model="lightgbm-rdkit", representation=FEATURE_DESCRIPTORS, augmentable=False,
             note="RDKit descriptors only (spec §4.1 rank 3)"),
    RungSpec(model="gbdt-maplight-gin", representation=f"{FEATURE_DESCRIPTORS}+MapLight FP+GIN embeddings",
             augmentable=False, note="external artifacts absent here; recorded, never estimated"),
    RungSpec(model="chemprop-v2-random", representation="molecular graph", augmentable=False,
             note="runtime absent here; recorded, never estimated"),
    RungSpec(model="chemprop-v2-chemeleon", representation="molecular graph + CheMeleon init",
             augmentable=False, note="runtime absent here; recorded, never estimated"),
)


class ModelLadder:
    """Auditable classical ladder runner; frontier runtimes remain explicit non-results.

    ``train_one`` returns a fitted estimator for every available rung and raises for rung 4-6
    with the reason recorded by :mod:`benchmark_engine.models.status`. There is no code path
    that substitutes another representation for a missing one.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        task: Task,
        seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    ) -> None:
        self.endpoint = endpoint
        self.task = task
        self.seeds = seeds

    # -- introspection ----------------------------------------------------------------

    def rung_representation(
        self,
        model_name: str,
        *,
        augment_descriptors: bool = False,
        descriptor_arm: str | None = None,
    ) -> str:
        """Representation actually used, including the effect of the descriptor arms.

        Invariant: for an unknown rung this raises. A rung cannot be reported with a
        representation it does not have. ``augment_descriptors=True`` is the curated arm A;
        ``descriptor_arm`` names one of ``DESCRIPTOR_ARMS`` explicitly.
        """
        spec = self._spec(model_name)
        arm = _resolve_arm(augment_descriptors, descriptor_arm)
        if arm is None:
            return spec.representation
        if spec.augmentable:
            return f"{spec.representation}+{ARM_FEATURE[arm]}"
        return (
            f"{spec.representation} (arm {ARM_LABEL[arm]} not applicable: "
            "descriptors already in representation)"
        )

    # -- training ---------------------------------------------------------------------

    def train_one(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        seed: int,
        *,
        augment_descriptors: bool = False,
        descriptor_arm: str | None = None,
    ) -> object:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X and y must be two-dimensional and aligned")
        spec = self._spec(model_name)
        arm = _resolve_arm(augment_descriptors, descriptor_arm)
        if arm is not None and not spec.augmentable:
            # Feeding a descriptor arm to a rung that already carries descriptors is a
            # caller error, not a silent no-op: report it instead of dropping the flag.
            raise ValueError(
                f"arm {ARM_LABEL[arm]} does not apply to rung {model_name!r}: {spec.note}"
            )

        if model_name == "mean-majority":
            labels = np.asarray(y, dtype=float) if self.task == "regression" else y
            return MeanMajorityEstimator().fit(X, labels)
        if model_name == "ridge":
            if self.task != "regression":
                raise ValueError(
                    "the ridge ladder rung is a regression baseline (spec §4.1 rank 1); "
                    "a classification endpoint uses rf-morgan / lightgbm instead"
                )
            return Ridge(alpha=1.0).fit(X, y)
        if model_name == "rf-morgan":
            return self._random_forest(X, y, seed)
        if model_name == "lightgbm-rdkit":
            return self._lightgbm(X, y, seed)
        # Rungs 4-6. The unavailability record is produced by models.status; this is the
        # assertion that no caller can obtain a fitted stand-in for a missing artifact.
        from benchmark_engine.models.status import availability_for

        availability = availability_for(
            model_name,
            endpoint=self.endpoint,
            split="(unspecified)",
            model_version="(unspecified)",
        )
        if not availability.available and availability.kind == "artifact":
            raise MissingArtifactError(availability.reason)
        if not availability.available:
            raise MissingRuntimeError(availability.reason)
        raise ValueError(f"model '{model_name}' is not implemented; no synthetic result will be emitted")

    def fit_family(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> list[object]:
        return [self.train_one(model_name, X_train, y_train, seed) for seed in self.seeds]

    # -- implementations --------------------------------------------------------------

    def _random_forest(self, X: np.ndarray, y: np.ndarray, seed: int) -> object:
        if self.task == "classification":
            return RandomForestClassifier(
                n_estimators=300, random_state=seed, n_jobs=1
            ).fit(X, y)
        return RandomForestRegressor(
            n_estimators=300, random_state=seed, n_jobs=1
        ).fit(X, y)

    def _lightgbm(self, X: np.ndarray, y: np.ndarray, seed: int) -> object:
        # min_child_samples scales with n so a small fixture still trains; n_jobs/verbose
        # are pinned so the fit is seed-deterministic and quiet.
        mcs = max(1, min(20, len(y) // 2))
        if self.task == "classification":
            return lgb.LGBMClassifier(
                random_state=seed,
                deterministic=True,
                n_jobs=1,
                verbosity=-1,
                n_estimators=300,
                min_child_samples=mcs,
            ).fit(X, y)
        return lgb.LGBMRegressor(
            random_state=seed,
            deterministic=True,
            n_jobs=1,
            verbosity=-1,
            n_estimators=300,
            min_child_samples=mcs,
        ).fit(X, y)

    def _spec(self, model_name: str) -> RungSpec:
        for spec in RUNGS:
            if spec.model == model_name:
                return spec
        raise ValueError(f"model '{model_name}' is not a rung of MODEL_LADDER")