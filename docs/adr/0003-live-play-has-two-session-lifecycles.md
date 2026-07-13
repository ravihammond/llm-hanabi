---
status: accepted
---

# Live Play Has Two Session Lifecycles

Live play exposes a manually advanced Single Game and a Pregame Table for a configured reproducible sequence of games. A Single Game keeps one active game at a time and advances only when its Restart Controller chooses an exact-layout retry or the next Game Index; a Pregame Table owns its repeated-game schedule. Keeping these modes explicit separates interactive continuation from table-driven evaluation. User-visible lifecycle and configuration details belong in the live-session and configuration reference documentation.
