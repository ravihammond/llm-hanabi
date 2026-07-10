---
status: accepted
---

# Willflame Live Clients Are Compose-Managed Per Player

Willflame live play uses the vendored native Hanabi.live client, with one generated Docker Compose service per Willflame Roster Player, rather than the oracle adapter used for headless evaluation. A client remains alive across a Pregame Table session because its upstream state is player-local and spans table restarts.
