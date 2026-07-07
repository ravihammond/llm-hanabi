# Sandcastle Uses Host Docker Through a Per-agent Socket Shim

Status: Accepted.

The Sandcastle planner can select multiple issues that are safe to implement in
parallel. The main runner therefore uses bounded worker slots, with
`--parallel-workers` defaulting to `1`. Each worker slot owns a stable Docker
identity such as `sandcastle-llm-hanabi-worker-1`, and each completed branch is
returned to the merge phase in planner order.

Docker-capable Sandcastle no longer uses a privileged Docker-in-Docker sidecar.
Each agent mounts the host Docker socket privately at `/run/host-docker.sock`
and talks to `DOCKER_HOST=unix:///run/sandcastle/docker.sock`. That shim
forwards ordinary Docker API calls to the host daemon so workers share host
image and build cache.

The shim preserves agent-local localhost semantics for Compose-published
loopback ports. When an agent asks Docker to publish a loopback port, the shim
removes the host daemon port binding, records the mapping, connects the agent
container to the Compose project network, and starts a local TCP forwarder
inside the agent namespace. Host `127.0.0.1` is not bound by agent stacks.

Sandcastle worktrees are mounted at the same absolute host path inside the
agent. This keeps normal Docker Compose bind mounts working because bind-mount
sources are resolved by the Docker daemon host, not by the client container.

Host shells and Sandcastle agents keep the same Hanabi.live command surface:

```sh
uv run hanabi-live
docker compose -f docker-compose.hanabi-live.yml ...
```

No Sandcastle-specific Hanabi Compose file or alternate invocation path is
introduced.
