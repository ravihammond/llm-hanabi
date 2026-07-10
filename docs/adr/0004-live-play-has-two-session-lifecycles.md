---
status: accepted
---

# Live Play Has Two Session Lifecycles

Live play exposes Single Game for one-off play and Pregame Table for a stable roster playing a reproducible sequence of games. Keeping these modes explicit prevents repeated-table behavior from leaking into one-off inspection and gives table sessions ownership of their monotonically increasing game index. User-visible lifecycle and configuration details belong in the live-session and configuration reference documentation.
