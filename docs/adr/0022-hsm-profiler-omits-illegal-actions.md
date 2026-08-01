---
status: accepted
amends:
  - 0016
  - 0020
  - 0021
---

# HSM Profiler Omits Illegal Actions

The HSM profiler's `ACTIONS` section contains only authority-legal actions at
the inspected Replay Boundary. An illegal action contributes no header or
explanation rows; the report does not display an `ILLEGAL` classification.
Legal actions retain their existing actor-relative order, Canonical Action ID,
HSM explanations, and final convention classification.

This is a presentation projection only. The profiled catalogue retains its
fixed complete action axis and legal-action mask, and the compiler continues
to solve every legal action independently. Validation of preset traversal
actions also remains unchanged: a requested earlier action that was illegal at
its boundary still fails the profile run explicitly.

This decision supersedes ADR 0016 and ADR 0020's visible header-only treatment
of unavailable actions. It narrows ADR 0021's preserved action presentation to
the ordered legal subset without changing its zero-based slots, explanation
rows, styling, Play-connection evidence, or Save Principle semantics.
