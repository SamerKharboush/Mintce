# chemops standardisation pipeline

Status: ready-for-agent

Outcome: every molecule passes a deterministic, version-pinned standardisation pipeline that
satisfies the spec §3.7 invariants.

Acceptance criteria:
- [ ] Parse/validate, sanitise, salt/fragment policy, parent identification, tautomer/charge
      policy, stereochemistry preservation, canonical isomeric SMILES (bp §4.1).
- [ ] Original structure preserved; standardised parent stored separately.
- [ ] Stereochemistry never silently removed.
- [ ] Salt/fragment retained with reason recorded.
- [ ] Stable compound id from versioned structure identity, not row number.
- [ ] Same input + same policy version => byte-identical output (determinism test).

Files it touches:
- `packages/chemops/src/chemops/standardize.py`, `smiles.py`, tests.

Blocked by: 01.