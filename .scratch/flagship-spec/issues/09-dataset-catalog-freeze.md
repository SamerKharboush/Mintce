# Dataset catalog and freeze (ChEMBL 37 EGFR + ADMET)

Status: needs-info

Outcome: immutable, versioned, licence-tracked input datasets exist for Phase 1, with raw and
curated layers separated.

Acceptance criteria:
- [ ] Catalog entries for ChEMBL 37 EGFR (CHEMBL203, primary CHEMBL5736995), AqSolDB, TDC hERG,
      TDC Clearance_Microsome_AZ, ExpansionRx, Polaris single-lab sets (spec §3).
- [ ] Each entry records source URL, release, licence, download timestamp, checksum, data
      version, preprocessing version, intended use (bp §3.3).
- [ ] Raw records immutable; curated derived and versioned separately.
- [ ] Censored measurements flagged (`<`, `>`), never imputed as exact (spec §3).
- [ ] EGFR label `pIC50 = 9 - log10(IC50_nM)`, original units preserved.
- [ ] `licenses/datasets.csv` records ChEMBL CC BY-SA 3.0, ExpansionRx CC BY 4.0, AqSolDB CC0.

Blocked by: 01.

Note: TDC hERG and TDC Clearance_Microsome_AZ licences are `[NEEDS VERIFICATION]`; this ticket
is `needs-info` until resolved. See open-questions.md.