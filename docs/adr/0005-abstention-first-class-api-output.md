# 5. Abstention as a first-class API output

Status: accepted
Date: 2026-11-25

## Context

AGENTS.md rule 4: an uncertain prediction is never rendered as a confident recommendation; the
system abstains, and abstention is a first-class output, not an error. The blueprint's decision
contract (bp §5.5) lists statuses (Prediction available / Caution / Abstain / Invalid) but the
API design (bp §8.3) does not make abstention a required response field. If abstention is
optional or an error, a favourable score can silently mask a liability, violating the core
architectural principle (bp §1).

## Decision

Every prediction response carries `uncertainty` and `abstention` as required fields.
`abstention.verdict` is one of `predict | caution | abstain | invalid`, never omitted and never
an HTTP error. Interaction predicates P1-P5 (spec §7) enforce that abstention propagates and no
favourable axis masks a `fail`.

## Consequences

- API schema makes abstention non-optional; clients cannot ignore it.
- Dossiers and leaderboards must carry the verdict.
- Slightly more verbose responses; accepted for safety.

## Alternatives considered

- Abstention as an error/HTTP 4xx: rejected, conflates "too uncertain" with "bad request".
- Optional field: rejected, allows silent masking (violates blueprint §1, AGENTS rule 4).
- Fold abstention into a single "score": rejected, hides the reason.

## Revisit when

A downstream consumer contract requires a different shape, or a formal selective-prediction
standard emerges that supersedes this schema.