---
status: accepted
amends:
  - 0016
  - 0020
  - 0021
amended_by:
  - 0023
  - 0024
  - 0025
  - 0026
---

# HSM Profiler Omits Illegal Actions

ADR 0024 scopes this legal-action catalogue and its rich report contract to
Boundary Catalogue Inspection.

The installed profiler's terminal presents only authority-legal actions at the
inspected decision boundary. An illegal action contributes no terminal header,
classification, or explanation row. Legal actions retain canonical actor-relative
order, Canonical Action IDs, same-call explanations, and hierarchy-resolved Follow
and Violation.

ADR 0025 replaces the action-local solver with one forward classification call.
The v11 JSON report preserves every Canonical Action ID in `result.snapshot`,
including illegal actions and NOOP, with explicit legality and false final and
reduced rule flags for illegal actions. The human legal-only view is derived
from that complete canonical catalogue.

Preset traversal remains authority-checked at its real command/process seam. A
requested historical action that was illegal at its boundary fails the run
instead of being silently omitted.

## Amendment history

- ADR 0023 removed a required padded complete-action result axis.
- ADR 0024 names `evaluate_profiled_catalogue` as the operation that produces
  this Boundary Catalogue Inspection-only catalogue; neither selected-action
  workflow publishes it.
