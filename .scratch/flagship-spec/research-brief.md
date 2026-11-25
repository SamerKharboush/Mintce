# Research brief — verified state of the art (searched 2026-11-25)

Every claim below came from a web search run on 2026-11-25. Confidence is marked. Preprints are
flagged as unreviewed. **Do not add claims to the spec that are not in this file or in
`blueprint.md`** — if a number is needed and is not here, write `[NEEDS VERIFICATION]` instead of
inventing it.

## 1. ADMET model families — what actually wins in 2026

| Finding | Confidence | Source |
|---|---|---|
| On TDC ADMET, well-tuned fingerprint/GBDT models and Chemprop **trade wins per endpoint**; margins are often tiny (NovoExpert-2 reports Chemprop v2 beating CatBoost on DILI by only +0.016 AUROC, and per-endpoint family selection buying +0.004 overall) | Preprint, unreviewed | NovoExpert-2, chemRxiv 10.26434/chemrxiv.15000061 (v4) |
| NovoExpert-2's recipe = GBDT on **MapLight fingerprints + GIN embeddings**, with Chemprop v2 as a second candidate, best-of-two per endpoint. Exceeds published SOTA on CYP2D6 Veith | Preprint | same |
| **CheMeleon** (MIT Green group): D-MPNN pretrained on ~1M PubChem molecules to regress ~1,600 Mordred descriptors, ~12.9M params. Win rate 75% on Polaris tasks vs Random Forest 68%, fastprop 36%, Chemprop 32%; 97% on MoleculeACE. Ships inside Chemprop, permissive licence | Preprint arXiv:2506.15792 (v2); a secondary source claims a JCIM peer-reviewed version — verify | arXiv:2506.15792 |
| CheMeleon limitation: still fails to resolve **activity cliffs**, like most tested models | Preprint | same |
| Secondary claim (single source, dates look inconsistent — treat as unverified): 9 of the top 20 entries in a 2026 OpenADMET contest used CheMeleon | Low | unite.ai |
| Tabular/in-context foundation models are now credible baselines; Chemprop was competitive but did not dominate on Polaris + MoleculeACE | Preprint | arXiv:2604.16123 |
| ChemFM claimed avg +6.98% over prior SOTA across 34 MoleculeNet/ADMET sets (2025, baselines not Chemprop-specific) | Published | Nat. Commun. Chem. s42004-025-01793-8 |

**Implication for this project:** the blueprint's RF + LightGBM + Chemprop D-MPNN competition is
*sound but no longer frontier*. The frontier ladder is:
`RF/Morgan` → `LightGBM/RDKit desc` → `GBDT on MapLight FP + GIN embeddings` → `Chemprop v2`
→ **`Chemprop v2 initialised from CheMeleon weights`** → per-endpoint best-of selection.
Add the +217-RDKit-descriptor augmentation arm (Zenodo 23812131) as a cheap ablation.

## 2. Uncertainty — where the real differentiation is

| Finding | Confidence | Source |
|---|---|---|
| Standard conformal prediction assumes exchangeable calibration/test data, "rarely realistic in practice" | Preprint | KMM-CP, arXiv:2603.26415 |
| **KMM-CP** corrects calibration under covariate shift via selective kernel mean matching: reports >50% reduction in coverage gap on molecular benchmarks with realistic shift | Preprint, Mar 2026 | arXiv:2603.26415 |
| Label-shift CP: reweight conformal scores by marginal label probability ratios → valid intervals without retraining | NeurIPS 2025 workshop | neurips.cc/virtual/2025/125228 |
| Apr-2026 survey taxonomises molecular UQ into ensemble / mean-variance / distance-based / union-based; notes CP gives finite-sample coverage **only under exchangeability** and that standalone CP is limited for large libraries | Preprint survey | arXiv:2604.16586 |
| **MUBen** benchmark: not every UQ method improves performance — UQ choice must be benchmarked, not assumed | Published | arXiv:2306.10060 |
| Interval adaptivity depends on the nonconformity score; theory for choosing it is undeveloped | Published | arXiv:2304.00970 |

**Implication:** this is the project's strongest claim to novelty. A screening cascade is *by
construction* a covariate-shift problem (calibrate on ChEMBL/TDC, deploy on a vendor library), so
plain split-conformal is **provably mis-calibrated in exactly the regime the product operates in**.
Shift-aware weighted CP (KMM-CP / label-shift reweighting) as the production abstention gate is a
defensible, measurable advance over every alternative listed in §4.

## 3. Docking / affinity — the blueprint is one generation behind

| Finding | Confidence | Source |
|---|---|---|
| **GNINA > Vina** on binding-affinity accuracy across all targets examined except CDK2; default CNN affinity scoring generally improves early enrichment on DUD-E and LIT-PCBA, though target-dependent | Published | Molecules 30(16):3361; Rowan Sci. overview |
| **Boltzina** = Boltz-2's affinity module scored on Vina-generated poses. On 8 MF-PCBA assays: mean AP Boltz-2 0.084, Boltzina 0.056, GNINA and Vina "very low". Boltzina up to 11.8× faster than Boltz-2 | Preprint Aug 2025, 8 assays only | arXiv:2508.17555 |
| Boltz-2 cost ≈ 20 s/compound/GPU → ~55 GPU-hours for 10,000 compounds. Not viable as a first-pass filter; viable as a re-scoring tier | Preprint | same |
| Adapting Boltz-2 with limited experimental activity data improves early enrichment in VS | Preprint arXiv:2609.24302, findings not confirmed | arXiv:2609.24302 |
| No 2026 head-to-head of Boltz-2 vs Vina vs GNINA on a common VS set exists | — | search gap |

**Implication:** replace the blueprint's flat `Vina → GNINA` with a **cost-tiered cascade**:
`Vina (10,000) → GNINA CNN rescore (top ~1,000) → Boltzina on Vina poses (top ~300) → full Boltz-2
co-folding + affinity (top ~50)`. Each tier's retention rate becomes a tunable, and the missing
head-to-head benchmark above is a **publishable gap this project can fill**.

## 4. Evaluation — scaffold split is no longer a defensible hard split

| Finding | Confidence | Source |
|---|---|---|
| A 2026 preprint shows the **TDC Lipophilicity** benchmark is a single-assay task a trivial lookup predictor solves: MAE 0.0069 on its own scaffold-split test fold | Preprint, NeurIPS 2026 submission | NeurIPS 2026/161188 |
| **"Beyond Scaffold Splits: Structural-Frontier Evaluation"** — a Murcko scaffold id is only one notion of unfamiliarity; a structural-frontier split inflates error by a taskwise median of **87.0%** over a scaffold control on six public ADMET tasks | Preprint 2026 | arXiv:2604.26498 |
| TDC ADMET Group = 22 endpoints, scaffold split, **five seeded runs required**; a 2026 preprint notes many public leaderboard entries do not meet that standard | Preprint | CHIMIYA-1 preprint |
| Known data-quality problems in both MoleculeNet and TDC | Blog/secondary | mirrorphysics.substack.com |
| **Polaris** offers single-lab-provenance datasets with defined experimental protocols (incl. a single-lab Biogen ADME set) — cleaner than TDC for honest evaluation | Secondary | mirrorphysics.substack.com; polaris-lib |
| Could not confirm any Polaris "antidote" ADMET leaderboard exists | — | search gap |

**Implication:** Engine B must add a **fifth split — structural-frontier** — alongside
random/scaffold/cluster/temporal, and must evaluate on **Polaris single-lab sets** in addition to
TDC. Mandate 5 seeds everywhere. The leakage auditor should include the *trivial-lookup baseline*
as an explicit contamination probe: if a nearest-neighbour lookup matches the model, the benchmark
is broken, not the model.

## 5. The alternatives this project must beat

| Tool | What it is | Documented limitation (for the comparison table) |
|---|---|---|
| **ADMET-AI** | Chemprop-RDKit on 41 TDC datasets; ranks highest on average on the TDC ADMET leaderboard; fastest web predictor (−45% vs next fastest); DrugBank percentile context; open source | No uncertainty quantification, no abstention, no applicability domain, scaffold-split evaluation only, no structure/target awareness |
| **SwissADME** | Physicochemical + PK + drug-likeness; confidentiality-preserving | Rule-based/limited ML; no UQ; no target awareness; does not predict pKa |
| **pkCSM** | Broad parameter coverage, incl. clearance and half-life; retains no uploaded molecules | "Lower predictive ability than SwissADME" per comparison study; no UQ |
| **admetSAR** | ~210,000 training entries | No UQ; older models; no structure awareness |
| **Deep-PK** | Deep-learning PK web server | No data found in this search — `[NEEDS VERIFICATION]` |
| **Vina / GNINA alone** | Docking + CNN rescoring | No ADMET, no calibration, scores routinely misread as affinities |
| **Boltz-2 alone** | Co-folding + affinity module | ~20 s/compound/GPU; no ADMET; no abstention; infeasible at 10k scale unaided |
| General review finding | — | "The majority of currently proposed tools do not consider a proper set of ADMET endpoints nor open their used experimental data" (Springer s13321-021-00557-5) |
| Reality check | — | A retrospective MDPI study tested SwissADME/FAF-Drugs4 against approved-drug reference data, showing how far predictions drift from clinical outcomes |

**The defensible positioning claim** (and the only one the spec may assert): no existing open
platform combines (a) shift-aware calibrated uncertainty with a tuned abstention policy, (b)
multi-split *including structural-frontier* generalisation auditing with contamination probes, and
(c) a cost-tiered structure-aware cascade — under one reproducible, decision-traceable artifact.
Do **not** claim higher raw per-endpoint accuracy than ADMET-AI. Claim **decision quality under
distribution shift**, which is a different and measurable axis.

## Sources

- https://chemrxiv.org/doi/full/10.26434/chemrxiv.15000061/v4 (NovoExpert-2)
- https://arxiv.org/abs/2506.15792 (CheMeleon)
- https://arxiv.org/html/2604.16123 (tabular foundation models)
- https://zenodo.org/records/23812131 (descriptor augmentation)
- https://www.nature.com/articles/s42004-025-01793-8 (ChemFM)
- https://arxiv.org/pdf/2603.26415 (KMM-CP, shift-aware CP)
- https://neurips.cc/virtual/2025/125228 (CP under label shift)
- https://arxiv.org/pdf/2604.16586 (molecular DL/UQ survey)
- https://arxiv.org/html/2306.10060v4 (MUBen)
- https://arxiv.org/pdf/2304.00970 (nonconformity score adaptivity)
- https://arxiv.org/abs/2508.17555 (Boltzina)
- https://arxiv.org/pdf/2609.24302 (adapting Boltz-2)
- https://www.mdpi.com/1420-3049/30/16/3361 (GNINA vs Vina)
- https://rowansci.substack.com/p/binding-affinity-beyond-boltz-2
- https://arxiv.org/html/2604.26498v3 (Beyond Scaffold Splits)
- https://zitniklab.hms.harvard.edu/TDC/benchmark/overview/ (TDC leaderboard rules)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11226862 (ADMET-AI)
- https://mdpi.com/1420-3049/28/2/776 (free ADMET tool evaluation)
- https://link.springer.com/article/10.1186/s13321-021-00557-5 (ADMET tooling review)
- https://www.mdpi.com/1424-8247/19/6/840 (retrospective anticancer ADMET study)
- https://mirrorphysics.substack.com/p/updating-our-admet-toolkits (Polaris / TDC data quality)
