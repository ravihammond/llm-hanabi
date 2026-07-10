---
status: accepted
---

# Sandcastle Uses Host Docker Through a Per-Agent Socket Shim

Docker-capable Sandcastle workers share the host Docker daemon through a private per-agent socket shim instead of privileged Docker-in-Docker. The shim preserves each agent's localhost semantics by brokering loopback-published ports inside the agent namespace, while identical host and agent worktree paths keep ordinary Compose bind mounts valid. This design supports bounded parallel workers and shared host build cache without introducing a Sandcastle-specific Hanabi.live command surface.
