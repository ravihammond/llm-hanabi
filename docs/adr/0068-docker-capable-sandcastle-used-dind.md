---
status: superseded by ADR-0069
---

# Docker-Capable Sandcastle Used Compose-Owned DinD

Docker-capable Sandcastle originally used a privileged Docker-in-Docker sidecar so an agent could run the repository's normal Docker Compose commands without access to the host daemon. The topology provided an isolated daemon and a repo-scoped cache but complicated parallel worker identity, bind mounts, lifecycle, and cache reuse. ADR-0069 replaced it with per-agent access to the host daemon through a socket shim.
