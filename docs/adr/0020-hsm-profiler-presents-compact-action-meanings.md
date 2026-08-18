---
status: accepted
amends: 0016
amended_by:
  - 0021
  - 0022
  - 0023
  - 0024
---

# HSM Profiler Presents Compact Action Meanings

ADR 0024 scopes compact same-solve explanations and authoritative
hierarchy-resolved action headers to Boundary Catalogue Inspection. ADRs 0021
and 0022 govern card coordinates and legal-action presentation.

The profiler presents actions in canonical actor-relative order and retains
each Canonical Action ID. Each action header alone owns its final Follow and
Violation classification. When both Booleans are false, the action receives no
invented third classification. Detail statuses explain individual meanings or
rule checks and are not independent violations.

Relevant discard, play, clue, priority, exception, and semantic evidence may be
rendered compactly. Explanations and classifications must be projected from the
same action-local solve; the profiler cannot rerun semantic evaluation for
presentation.

Exact rows, masks, labels, colors, host report models, and device tensors are
private presentation and implementation details rather than durable runtime
interfaces.

## Amendment history

- ADRs 0021 and 0022 refined coordinates and legal-action presentation.
- ADR 0023 removed exact presentation rows and internal masks from the durable
  contract.
- ADR 0024 makes explanations and rich action detail exclusive to Boundary
  Catalogue Inspection; selected-action workflows retain only Follow and
  Violation.
