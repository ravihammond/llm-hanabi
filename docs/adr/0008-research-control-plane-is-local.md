---
status: accepted
---

# The Research Control Plane Is Local

The Hanabi.live fork exposes an admin-token-protected, localhost-only research control API for creating live research sessions and allocating Roster Players. Humans and external bots receive participant-scoped join credentials instead of the admin token, public accounts, or lobby choreography. This boundary centralizes seat allocation while ensuring remote exposure can publish the game UI without publishing the control plane.
