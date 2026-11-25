# AI-Discovery-Platform

Molecular Intelligence & Discovery Platform — an evidence-first drug-discovery platform that
takes a compound library and a biological target and answers: *which compounds are worth
experimental spend, why, and how confident are we?*

The long-form product thinking lives in [`blueprint.md`](./blueprint.md).
The frozen engineering specification lives in `.scratch/flagship-spec/`.

## Agent skills

### Issue tracker

Issues and specs are local markdown files under `.scratch/<feature-slug>/` in this repo. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` at the repo root plus ADRs in `docs/adr/`. See `docs/agents/domain.md`.

## Non-negotiable scientific rules

These override convenience, benchmark scores and deadlines:

1. Never mix different target variants or different assay types into one unexplained label.
2. Never call a molecule safe or promising because a model scored it favourably.
3. Never present a docking or co-folding score as a measured binding affinity.
4. An uncertain prediction is never rendered as a confident recommendation — the system
   abstains, and abstention is a first-class output, not an error.
