"""Tests for the baseline model ladder and its rung availability (spec §4.1, Phase 3).

Covers: rung 0 is a real floor and never a fabricated ranking; each available rung trains and
predicts with the representation the spec assigns it; arm A appends descriptors only where
they are not already in the representation; rungs whose artifact or runtime is absent raise
typed errors and never yield a number; train-only preprocessing cannot be violated by a
transform; and provenance registration refuses an unspecified weight set.
"""

from __future__ import annotations

import numpy as np
import pytest
from benchmark_engine.models.ladder import (
    FEATURE_DESCRIPTORS,
    MODEL_LADDER,
    RUNGS,
    MeanMajorityEstimator,
    MissingArtifactError,
    MissingRuntimeError,
    ModelLadder,
    PretrainedWeightRegistry,
)
from benchmark_engine.models.status import (
    KIND_ARTIFACT,
    MODEL_VERSION,
    artifact_present,
    availability_for,
    chemeleon_weight_registration,
    module_present,
    unavailable_models,
)
from chemops.descriptors import DESCRIPTOR_NAMES, Featuriser
from rdkit import Chem

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",           # aspirin
    "CC(=O)Nc1ccc(O)cc1",              # paracetamol
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",    # caffeine
    "CCO",
    "CCN",
    "c1ccccc1",
    "Cc1ccccc1",
    "Cc1ccc(cc1)C(=O)O",
    "OC(=O)c1ccc(O)cc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CN1CCC[C@H]1c1cccnc1",
]

MOLS = [Chem.MolFromSmiles(s) for s in SMILES]
Y = np.arange(len(SMILES), dtype=float)
Y_CLS = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0])


def _blocks(mols) -> tuple[np.ndarray, np.ndarray]:
    featuriser = Featuriser().fit(mols)
    block = np.asarray(featuriser.transform(mols), dtype=float)
    n_desc = int(featuriser.column_spec()["n_descriptors"])
    return block[:, :-n_desc], block[:, -n_desc:]


FP, DESC = _blocks(MOLS)
FULL = np.hstack([FP, DESC])


# ---------------------------------------------------------------------------------------
# Rung 0: the floor
# ---------------------------------------------------------------------------------------

class TestMeanMajorityFloor:
    def test_fit_predict_shapes_and_regression_mean(self) -> None:
        est = MeanMajorityEstimator().fit(FP, Y)
        pred = est.predict(FP)
        assert pred.shape == (len(SMILES),)
        assert np.allclose(pred, Y.mean())

    def test_majority_class_is_the_train_majority(self) -> None:
        y = np.array([0] * 7 + [1] * 5)
        est = MeanMajorityEstimator().fit(FP, y)
        assert est.predict(FP).tolist() == [0] * len(SMILES)

    def test_floor_beats_nothing_and_is_exact_for_mae(self) -> None:
        """The floor is the mean, so MAE against its own prediction is the population MAD."""
        est = MeanMajorityEstimator().fit(FP, Y)
        mae = float(np.mean(np.abs(Y - est.predict(FP))))
        assert mae == pytest.approx(float(np.mean(np.abs(Y - Y.mean()))))

    def test_prior_is_base_rate_not_invented_ranking(self) -> None:
        y = np.array([0] * 7 + [1] * 5)
        est = MeanMajorityEstimator().fit(FP, y)
        prob = est.predict_proba(FP)
        assert prob.shape == (len(SMILES), 2)
        assert prob[0].tolist() == pytest.approx([7 / 12, 5 / 12])
        assert np.allclose(prob, prob[0])

    def test_fit_before_predict_raises(self) -> None:
        with pytest.raises(RuntimeError):
            MeanMajorityEstimator().predict(FP)

    def test_regression_ladder_treats_integer_targets_as_regression(self) -> None:
        integer_targets = np.arange(len(SMILES), dtype=int)
        ladder = ModelLadder(endpoint="e", task="regression")
        estimator = ladder.train_one("mean-majority", FP, integer_targets, 42)
        assert estimator.task_ == "regression"
        assert estimator.predict(FP).tolist() == pytest.approx(
            [float(integer_targets.mean())] * len(SMILES)
        )

    def test_constant_predictions_have_zero_seed_dependence(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(1, 2, 3))
        preds = [ladder.train_one("mean-majority", FP, Y, s).predict(FP) for s in ladder.seeds]
        assert all(np.allclose(preds[0], p) for p in preds)


# ---------------------------------------------------------------------------------------
# Every available rung trains and predicts
# ---------------------------------------------------------------------------------------

class TestAvailableRungs:
    @pytest.mark.parametrize(
        ("model", "task", "features"),
        [
            ("mean-majority", "regression", FULL),
            ("mean-majority", "classification", FULL),
            ("ridge", "regression", FULL),
            ("rf-morgan", "regression", FP),
            ("rf-morgan", "classification", FP),
            ("lightgbm-rdkit", "regression", DESC),
            ("lightgbm-rdkit", "classification", DESC),
        ],
    )
    def test_trains_and_predicts(self, model: str, task: str, features: np.ndarray) -> None:
        ladder = ModelLadder(endpoint="e", task=task, seeds=(42,))
        y = Y if task == "regression" else Y_CLS
        est = ladder.train_one(model, features, y, 42)
        out = np.asarray(est.predict(features), dtype=float)
        assert out.shape[0] == len(SMILES)
        assert np.all(np.isfinite(out))

    def test_representation_matches_spec_row(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression")
        assert ladder.rung_representation("ridge") == f"{FEATURE_DESCRIPTORS}+morgan_fp"
        assert ladder.rung_representation("rf-morgan") == "morgan_fp"
        assert ladder.rung_representation("lightgbm-rdkit") == FEATURE_DESCRIPTORS
        assert ladder.rung_representation("mean-majority") == "none"

    def test_rung_specs_cover_the_ladder(self) -> None:
        assert tuple(spec.model for spec in RUNGS) == MODEL_LADDER

    def test_lightgbm_is_seed_deterministic(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42, 43, 44))
        preds = [
            np.asarray(ladder.train_one("lightgbm-rdkit", DESC, Y, seed).predict(DESC), dtype=float)
            for seed in ladder.seeds
        ]
        assert all(np.allclose(preds[0], p) for p in preds)

    def test_rf_is_seeded(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42, 43))
        preds = [
            np.asarray(ladder.train_one("rf-morgan", FP, Y, seed).predict(FP), dtype=float)
            for seed in ladder.seeds
        ]
        assert not np.allclose(preds[0], preds[1]), "RF must vary with the seed"

    def test_unknown_rung_rejected(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression")
        with pytest.raises(ValueError, match="not a rung"):
            ladder.train_one("not-a-rung", FP, Y, 42)

    def test_ridge_refuses_classification_without_substitution(self) -> None:
        ladder = ModelLadder(endpoint="e", task="classification")
        with pytest.raises(ValueError, match="regression baseline"):
            ladder.train_one("ridge", FULL, Y_CLS, 42)

    def test_misaligned_or_1d_input_rejected(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression")
        with pytest.raises(ValueError):
            ladder.train_one("ridge", FP, Y[:-1], 42)


# ---------------------------------------------------------------------------------------
# Arm A: descriptor augmentation
# ---------------------------------------------------------------------------------------

class TestArmA:
    def test_appends_only_where_meaningful(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression")
        assert ladder.rung_representation("rf-morgan", augment_descriptors=True).startswith(
            "morgan_fp+" + FEATURE_DESCRIPTORS
        )
        # Already-descriptor rungs report that the arm does not apply; no silent duplication.
        assert "not applicable" in ladder.rung_representation(
            "ridge", augment_descriptors=True
        )
        assert "not applicable" in ladder.rung_representation(
            "lightgbm-rdkit", augment_descriptors=True
        )

    def test_rdkit_217_arm_is_a_real_representation(self) -> None:
        """The +217 arm is the installed RDKit descriptor list appended to Morgan FP."""
        from benchmark_engine.models.ladder import (
            ARM_RDKIT_217,
            FEATURE_RDKIT_217,
        )

        ladder = ModelLadder(endpoint="e", task="regression")
        representation = ladder.rung_representation("rf-morgan", descriptor_arm=ARM_RDKIT_217)
        assert representation == f"morgan_fp+{FEATURE_RDKIT_217}"
        assert "not applicable" in ladder.rung_representation(
            "ridge", descriptor_arm=ARM_RDKIT_217
        )

    def test_rdkit_217_arm_uses_the_installed_descriptor_functions(self) -> None:
        from chemops.descriptors import (
            DESCRIPTOR_SCOPE_RDKIT_217,
            RDKIT_DESCRIPTOR_NAMES,
            descriptor_matrix,
        )

        mols = MOLS
        block, names = descriptor_matrix(mols, scope=DESCRIPTOR_SCOPE_RDKIT_217)
        assert len(names) == len(RDKIT_DESCRIPTOR_NAMES)
        assert names == RDKIT_DESCRIPTOR_NAMES
        # The measured count is recorded as the fact it is, not asserted to be 217.
        assert len(names) == 217
        assert np.isfinite(block).all(), "every descriptor must be finite on these molecules"
        assert block.shape == (len(SMILES), len(names))

    def test_rdkit_217_arm_is_refused_on_already_descriptor_rungs(self) -> None:
        from benchmark_engine.models.ladder import ARM_RDKIT_217

        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42,))
        with pytest.raises(ValueError, match="does not apply"):
            ladder.train_one("lightgbm-rdkit", DESC, Y, 42, descriptor_arm=ARM_RDKIT_217)

    def test_unknown_descriptor_arm_is_refused(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42,))
        with pytest.raises(ValueError, match="unknown descriptor arm"):
            ladder.train_one("rf-morgan", FP, Y, 42, descriptor_arm="not-an-arm")

    def test_arm_a_uses_the_descriptor_block_chemops_ships(self) -> None:
        from benchmark_engine.models.runner import FEATURISER_DESCRIPTOR_COUNT

        assert FEATURISER_DESCRIPTOR_COUNT == len(DESCRIPTOR_NAMES)
        block = Featuriser().fit_transform(MOLS)
        assert block.shape == (len(SMILES), 2048 + len(DESCRIPTOR_NAMES))

    def test_arm_a_changes_predictions_for_rf(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42,))
        plain = ladder.train_one("rf-morgan", FP, Y, 42).predict(FP)
        arm_a = ladder.train_one("rf-morgan", FULL, Y, 42, augment_descriptors=True).predict(FULL)
        assert not np.allclose(plain, arm_a)

    def test_rdkit_217_arm_changes_predictions_for_rf(self) -> None:
        from benchmark_engine.models.ladder import ARM_RDKIT_217
        from chemops.descriptors import descriptor_matrix

        block, _ = descriptor_matrix(MOLS, scope="rdkit_217")
        features = np.hstack([FP, block])
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42,))
        plain = ladder.train_one("rf-morgan", FP, Y, 42).predict(FP)
        arm = ladder.train_one(
            "rf-morgan", features, Y, 42, descriptor_arm=ARM_RDKIT_217
        ).predict(features)
        assert not np.allclose(plain, arm)
        assert np.isfinite(arm).all()

    def test_arm_a_on_an_already_descriptor_rung_is_refused(self) -> None:
        """Feeding arm A to ridge/lightgbm is a caller error, never a silent no-op."""
        ladder = ModelLadder(endpoint="e", task="regression", seeds=(42,))
        for model in ("ridge", "lightgbm-rdkit"):
            with pytest.raises(ValueError, match="arm A does not apply"):
                ladder.train_one(model, FULL, Y, 42, augment_descriptors=True)


# ---------------------------------------------------------------------------------------
# Unavailable rungs
# ---------------------------------------------------------------------------------------

class TestUnavailableRungs:
    def test_maplight_gin_artifact_absence_recorded(self) -> None:
        availability = availability_for(
            "gbdt-maplight-gin", endpoint="e", split="random", model_version=MODEL_VERSION
        )
        assert availability.available is False
        assert availability.kind == KIND_ARTIFACT
        assert "MapLight" in availability.reason
        assert "GIN" in availability.reason
        assert "No metric was computed" in availability.reason

    def test_chemprop_runtime_absence_recorded(self) -> None:
        for rung in ("chemprop-v2-random", "chemprop-v2-chemeleon"):
            availability = availability_for(rung, endpoint="e", split="random")
            assert availability.available is False
            modules = {c.module for c in availability.required}
            assert {"torch", "chemprop"} <= modules
            assert "torch" in availability.reason

    def test_unavailable_rungs_are_exactly_three(self) -> None:
        assert set(unavailable_models()) == {
            "gbdt-maplight-gin",
            "chemprop-v2-random",
            "chemprop-v2-chemeleon",
        }
        assert set(MODEL_LADDER) - set(unavailable_models()) == {
            "mean-majority",
            "ridge",
            "rf-morgan",
            "lightgbm-rdkit",
        }

    def test_training_an_unavailable_rung_raises_typed_error(self) -> None:
        ladder = ModelLadder(endpoint="e", task="regression")
        with pytest.raises(MissingArtifactError, match="MapLight"):
            ladder.train_one("gbdt-maplight-gin", FP, Y, 42)
        with pytest.raises(MissingRuntimeError, match="torch"):
            ladder.train_one("chemprop-v2-random", FP, Y, 42)

    def test_no_representation_is_substituted(self) -> None:
        """A missing representation must not fall back to the featuriser's own blocks."""
        from benchmark_engine.models.runner import _select_columns

        with pytest.raises(ValueError, match="no substitute block"):
            _select_columns(
                FULL, FULL, "descriptors+MapLight FP+GIN embeddings", n_desc=len(DESCRIPTOR_NAMES)
            )

    def test_probes_are_real(self) -> None:
        assert module_present("torch") is False
        assert module_present("sklearn") is True
        assert artifact_present("artifacts/models/maplight_fp/maplight.pkl") is False
        assert artifact_present("params.yaml") is True

    def test_pretrained_weights_cannot_be_registered_without_provenance(
        self, tmp_path
    ) -> None:
        artifact = tmp_path / "chemeleon.pt"
        artifact.write_bytes(b"weights")
        with pytest.raises(ValueError, match="provenance"):
            PretrainedWeightRegistry(
                artifact_path=artifact,
                source="",
                card_reference="card",
            )

    def test_pretrained_weights_require_a_real_artifact(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="artifact does not exist"):
            PretrainedWeightRegistry(
                artifact_path=tmp_path / "missing.pt",
                source="preprint arxiv:2506.15792",
                card_reference="model_cards/e--chemprop-v2-chemeleon.yaml",
            )

    def test_verified_registration_hashes_the_real_artifact(self, tmp_path) -> None:
        import hashlib

        artifact = tmp_path / "chemeleon.pt"
        contents = b"measured artifact bytes"
        artifact.write_bytes(contents)
        registry = PretrainedWeightRegistry(
            artifact_path=artifact,
            source="preprint arxiv:2506.15792",
            card_reference="model_cards/e--chemprop-v2-chemeleon.yaml",
        )
        assert registry.artifact_hash == hashlib.sha256(contents).hexdigest()
        assert registry.artifact_name == artifact.name
        assert registry.to_dict()["source"].startswith("preprint")

    def test_chemeleon_weight_registration_is_unverified_here(self) -> None:
        """No artifact and no PyTorch/Chemprop runtime: the rung stays unavailable."""
        registration = chemeleon_weight_registration()
        assert registration["status"] == "unverified"
        assert registration["artifact_present"] is False
        assert registration["measured_sha256"] is None
        assert registration["registry"] is None
        assert registration["reasons"]
        availability = availability_for(
            "chemprop-v2-chemeleon", endpoint="e", split="random"
        )
        assert availability.available is False
        assert availability.kind == KIND_ARTIFACT
        modules = {c.module for c in availability.required}
        assert {"torch", "chemprop"} <= modules
        assert "registry" in {c.kind for c in availability.required}
        assert "No metric was computed" in availability.reason

    def test_chemeleon_registration_verifies_measured_hash(self, tmp_path, monkeypatch) -> None:
        import hashlib

        from benchmark_engine.models import status

        artifact = tmp_path / "artifacts" / "models" / "chemeleon" / "chemeleon.pt"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"real local artifact bytes")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        monkeypatch.setattr(status, "REPO_ROOT", tmp_path)
        monkeypatch.setitem(status.CHEMELEON_PROVENANCE, "sha256", digest)

        verified = chemeleon_weight_registration()
        assert verified["status"] == "verified"
        assert verified["measured_sha256"] == digest
        assert verified["registry"]["artifact_hash"] == digest

        monkeypatch.setitem(status.CHEMELEON_PROVENANCE, "sha256", "0" * 64)
        mismatch = chemeleon_weight_registration()
        assert mismatch["status"] == "hash_mismatch"
        assert mismatch["registry"] is None