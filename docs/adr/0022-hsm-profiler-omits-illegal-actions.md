---
status: accepted
amends:
  - 0016
  - 0020
  - 0021
amended_by:
  - 0023
  - 0024
---

# HSM Profiler Omits Illegal Actions

ADR 0024 scopes this legal-action catalogue and its rich report contract to
Boundary Catalogue Inspection.

The installed profiler presents only authority-legal actions at the inspected
Replay Boundary. An illegal action contributes no header, classification, or
explanation row. Legal actions retain canonical actor-relative order,
Canonical Action IDs, same-solve explanations, and hierarchy-resolved Follow
and Violation.

Each legal action is solved independently through the shared action-local
engine. The implementation may use statically shaped private storage, but no
padded complete-action result axis or illegal-action row is part of the public
command contract.

Preset traversal remains authority-checked at its real command/process seam. A
requested historical action that was illegal at its boundary fails the run
instead of being silently omitted.

## Amendment history

- ADR 0023 removed a required padded complete-action result axis.
- ADR 0024 names `evaluate_profiled_catalogue` as the operation that produces
  this Boundary Catalogue Inspection-only catalogue; neither selected-action
  workflow publishes it.
