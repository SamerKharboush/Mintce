# chemops fingerprints, descriptors, scaffolds

Status: ready-for-agent

Outcome: fingerprints, physicochemical descriptors and Bemis-Murcko scaffolds are computed
deterministically for downstream splits and models.

Acceptance criteria:
- [ ] Morgan FP radius 2, 2,048 bits; count FP behind a flag (bp §5.2).
- [ ] Descriptors: MW, LogP, TPSA, HBD, HBA, rotatable bonds, ring count, fraction Csp3,
      formal charge, aromaticity features (bp §5.2).
- [ ] No undocumented missing values; missing-descriptor report emitted.
- [ ] Bemis-Murcko scaffold extraction valid and reproducible; acyclic handled explicitly.
- [ ] Fingerprint dimensions and output deterministic (bp §11.1).

Files it touches:
- `packages/chemops/src/chemops/fingerprints.py`, `descriptors.py`, `scaffolds.py`, tests.

Blocked by: 03.