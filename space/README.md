---
title: Molecular Intelligence
emoji: 🧪
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: other
short_description: Evidence-first molecular triage workflow demo (illustrative)
---

# Molecular Intelligence — workflow demo

Drag in a compound library (`.smi`, `.txt`, `.csv`) or paste SMILES, then press
**Run screening** to watch the cost-tiered triage cascade run stage by stage:

1. Chemical quality (real RDKit standardisation + validation)
2. ADMET risk (illustrative)
3. Target activity (illustrative)
4. Structure-aware scoring (illustrative)
5. Pareto prioritisation + per-compound evidence dossier

Every ADMET / target / structure score is **synthetic and illustrative**. This Space
demonstrates the decision workflow — including first-class abstention — not real model
performance or experimental results. Docking values are not binding affinities.

Attribution: Samer Kharboush. Research software, not medical advice.
