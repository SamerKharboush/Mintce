# Dataset and model card templates

Status: ready-for-agent

Outcome: reusable dataset-card and model-card templates exist so every dataset and model in
Phase 1 is documented from day one.

Acceptance criteria:
- [ ] `templates/dataset_card.yaml` with source, release, licence, checksum, version,
      intended use (bp §6.4).
- [ ] `templates/model_card.yaml` with intended use, endpoint, dataset version, splits,
      calibration report, applicability-domain limitations, known failure modes, versions
      (bp §14).
- [ ] Templates validate against a schema.
- [ ] A filled example card round-trips through the validator.

Files it touches:
- `templates/dataset_card.yaml`, `templates/model_card.yaml`, `packages/trustbioeval/cards/`.

Blocked by: 01.