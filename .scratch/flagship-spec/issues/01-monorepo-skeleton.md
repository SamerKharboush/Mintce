# Monorepo and scientific package skeleton

Status: ready-for-agent

Outcome: a modular monorepo with independently installable scientific packages exists, so
Phase 1 work has a home before any model training.

Acceptance criteria:
- [ ] `apps/`, `packages/chemops`, `packages/trustbioeval`, `packages/benchmark_engine`,
      `datasets/`, `configs/`, `tests/` exist per blueprint §9.
- [ ] `chemops` and `trustbioeval` install in editable mode.
- [ ] CI runs the test suite on push (GitHub Actions).
- [ ] `pyproject.toml`, `dvc.yaml`, `params.yaml` present (no source logic yet).
- [ ] A new package can be generated, installed and tested automatically (bp M0).

Files it touches:
- `pyproject.toml`, `dvc.yaml`, `params.yaml`, `packages/chemops/`, `packages/trustbioeval/`,
  `packages/benchmark_engine/`, `.github/workflows/`.

Blocked by: none.