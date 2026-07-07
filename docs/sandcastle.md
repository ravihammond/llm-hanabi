# Sandcastle Modes

This repo has two Sandcastle execution modes.

## Standard Sandcastle Sandbox

The Standard Sandcastle Sandbox is the default for ordinary coding loops:

```sh
npm run sandcastle
```

It uses the same `sandcastle:llm-hanabi` image as Docker-capable mode, so the
Docker CLI and Compose plugin are present in the image. Docker access is only
available when the Compose-backed agent runtime mounts the host Docker socket
and starts the per-agent shim.

## Docker-Capable Sandcastle Sandbox

Docker-capable Sandcastle is an explicitly trusted local workflow for tasks
that need Docker or Docker Compose, including `uv run hanabi-live`:

```sh
npm run sandcastle_dindtest -- --config path/to/config.yaml --exec
```

The name `dindtest` is historical. The runtime no longer uses Docker-in-Docker.
The `.sandcastle/compose.yaml` topology now starts one Docker-client-only agent
container, mounts the host Docker socket privately at `/run/host-docker.sock`,
and exposes Docker to the agent through the per-agent shim socket:

```text
DOCKER_HOST=unix:///run/sandcastle/docker.sock
```

The shim forwards ordinary Docker API calls to the host daemon, so workers share
the host daemon and image/build cache. It also strips loopback `ports` bindings
from agent-created containers and brokers those ports inside the agent network
namespace, preserving agent-local `localhost` behavior without binding host
`127.0.0.1`.

## Worker Identity

The main Sandcastle runner accepts bounded issue concurrency:

```sh
npm run sandcastle -- --parallel-workers 2
```

Each issue worker gets a stable slot and Docker identity:

```text
COMPOSE_PROJECT_NAME=sandcastle-llm-hanabi-worker-N
SANDCASTLE_AGENT_CONTAINER_NAME=sandcastle-llm-hanabi-worker-N-agent
```

The Compose provider also mounts each Sandcastle worktree at the same absolute
host path inside the agent. That is required because Docker bind mounts resolve
on the Docker daemon host, not inside the Docker client container.

## Compose Lifecycle

The Compose provider owns startup and teardown for the agent container. It uses
provider-local `.sandcastle/compose.yaml`, supplies `-p` at runtime, and does
not rely on a top-level Compose `name:` field.

For explicit stable project names, the provider cleans the previous project and
agent container before starting a new run. Normal close stops the project and
removes the named agent container. There is no repo-owned nested Docker cache
volume because Docker cache is now the host daemon cache.

## Hanabi.Live Surface

Host shells and Sandcastle agents use the same Hanabi.live files and commands:

```sh
uv run hanabi-live
docker compose -f docker-compose.hanabi-live.yml ...
```

There is no Sandcastle-specific Hanabi Compose file or alternate agent command
path. The socket shim is the Sandcastle-specific layer that preserves isolated
agent-local localhost for published loopback ports.

## Reset

Reset guidance stays narrow. Stop the relevant Sandcastle Compose project when
needed:

```sh
cd .sandcastle
docker compose -f compose.yaml --project-directory "$PWD" -p sandcastle-llm-hanabi-dindtest down --remove-orphans
docker compose -f compose.yaml --project-directory "$PWD" -p sandcastle-llm-hanabi-dindtest rm --stop -f agent
```

For worker runs, replace `sandcastle-llm-hanabi-dindtest` with the worker
project, such as `sandcastle-llm-hanabi-worker-1`. Do not run broad Docker
prune commands as part of Sandcastle reset.
