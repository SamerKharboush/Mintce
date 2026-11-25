# Trivial-lookup contamination probe

Status: ready-for-agent

Outcome: a nearest-neighbour lookup baseline runs on every test fold, proving the benchmark is
not trivially solvable.

Acceptance criteria:
- [ ] For each endpoint x split, fit a nearest-neighbour lookup on train, predict test.
- [ ] Report lookup MAE (regression) / error (classification) per fold.
- [ ] Flag any fold where the lookup matches the model (benchmark broken, not the model)
      (brief §4).
- [ ] Reference check: TDC Lipophilicity trivial lookup MAE 0.0069 on its scaffold fold is
      reproducible as a fixture (brief §4).
- [ ] Probe result stored in the leakage/benchmark report.

Files it touches:
- `packages/benchmark_engine/src/benchmark_engine/contamination/`, tests.

Blocked by: 06, 07.