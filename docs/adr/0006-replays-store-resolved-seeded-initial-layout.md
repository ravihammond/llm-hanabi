---
status: accepted
---

# Replays Store the Resolved Seeded Initial Layout

Each Saved Replay stores the resolved Seeded Initial Layout and players by seat in addition to seed metadata and actions. Replay inspection trusts the stored layout rather than recomputing it from the Game Seed, so old evidence remains inspectable after RNG behavior, dependencies, or layout adapters change.
