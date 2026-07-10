---
status: accepted
---

# Player Runtime Stays Outside Hanabi.live

User-facing play configuration discriminates Roster Players by runtime kind, while the Hanabi.live control surface sees every non-human runtime through one uniform bot-player interface. Python orchestration retains runtime-specific configuration and Saved Replays retain enough runtime metadata for auditability. This prevents the fork from depending on model paths or Willflame settings while keeping completed runs attributable.
