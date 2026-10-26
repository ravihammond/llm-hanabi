---
status: accepted
---

# The Research Control Plane Is Local

The Hanabi.live fork exposes an admin-token-protected, localhost-only research control API for creating live research sessions and allocating Roster Players. Humans and external bots receive participant-scoped join credentials instead of the admin token, public accounts, or lobby choreography. This boundary centralizes seat allocation while ensuring remote exposure can publish the game UI without publishing the control plane.

The local Docker runtime builds Hanabi.live's Go server, so research-only protocols such as `unified_manual_v1` live in that deployed control plane. Hanabi.live's shared browser routes must remain aligned with its TypeScript server, but the research protocol is not duplicated there until that server has equivalent research-session and game-command infrastructure. This keeps the local extension explicit without creating a second projection implementation that can drift.
