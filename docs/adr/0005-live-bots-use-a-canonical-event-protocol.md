---
status: accepted
---

# Live Bots Use a Canonical Event Protocol

Repository-owned live bot runtimes are stable Roster Players that communicate over a JSON-lines subprocess boundary using explicit game-start and game-end messages, Canonical Public Events, legal actions, and the current seat assignment. Each game-start message resets the Bot Game Mirror and policy state from the resolved layout. This keeps policy code independent of Hanabi.live wire messages and isolates model dependencies and failures from orchestration.
