# Sandcastle Modes

This repo has two Sandcastle execution modes.

## Standard Sandcastle Sandbox

The Standard Sandcastle Sandbox is the default for ordinary coding loops:

```sh
npm run sandcastle
```

It stays lightweight. It does not get Docker client tooling, a Docker daemon, a privileged sidecar, or Hanabi.live service dependencies. Standard worker concurrency remains controlled by the normal Sandcastle runner settings.

## Docker-capable Sandcastle Sandbox

The Docker-capable Sandcastle Sandbox is an explicitly trusted mode for workflows that need Docker or Docker Compose. Run it with `npm run sandcastle -- --docker`:

```sh
npm run sandcastle -- --docker
```

It uses the Docker-capable agent image plus one privileged DinD sidecar named `sandcastle-llm-hanabi-dind`. The agent joins the sidecar network namespace and reaches the nested daemon through `DOCKER_HOST=tcp://127.0.0.1:2375`; no Docker API host port is published.

The nested Docker cache is repo-scoped in the `sandcastle-llm-hanabi-dind-cache` volume, mounted into the sidecar at `/var/lib/docker`. The Sandcastle worktree is mounted at `/home/agent/workspace` for both the agent and sidecar so nested Compose bind mounts resolve against the same path.

Docker-capable mode is limited to one worker. That no-concurrency rule prevents two Docker-capable workers from sharing or tearing down the same deterministic sidecar. Standard Sandcastle Sandbox worker concurrency behavior is unchanged.

## Sidecar Lifecycle

Docker-capable startup uses the deterministic sidecar as the concurrency signal:

- If `sandcastle-llm-hanabi-dind` is already running, startup fails loudly and leaves it alone.
- If `sandcastle-llm-hanabi-dind` exists in a stopped or exited state, startup removes that stale sidecar before starting a fresh one.
- If the sidecar is in another state, startup refuses to remove it automatically.

The sidecar itself is ephemeral for each Docker-capable run. Nested image and build cache survives through the named cache volume, not through a long-lived sidecar.

## Local dindtest Compose Path

The local `dindtest` workflow is the first Compose-backed Docker-capable path:

```sh
npm run sandcastle_dindtest -- --docker --smoke --exec
npm run sandcastle_dindtest -- --docker --config path/to/config.yaml --exec
```

Use the smoke command as the smallest Docker-capable validation first. It runs
inside the Compose-backed agent and proves that the worktree is
`/home/agent/workspace`, `DOCKER_HOST` targets the loopback-only nested daemon,
`docker version` works, nested `docker run` can bind mount the worktree, nested
`docker compose up` works, `docker compose logs` exposes a known service log
line, `curl localhost:18080` reaches the nested Compose service, and the
repository stays clean after the run.

When `--docker` is selected, `dindtest` uses `.sandcastle/docker-compose.dindtest.yml` instead of the direct sidecar prototype used by the larger runner. That Compose file owns the stable topology: a Docker-client-only agent service, a privileged DinD sidecar service, shared network namespace, `DOCKER_HOST=tcp://127.0.0.1:2375`, no host port publishing for the nested Docker API, the shared `/home/agent/workspace` worktree mount, and the `sandcastle-llm-hanabi-dind-cache` volume mounted at `/var/lib/docker`.

`dindtest` startup replaces only the exact deterministic `sandcastle-llm-hanabi-dind-agent` and `sandcastle-llm-hanabi-dind` containers before `docker compose up -d`. Normal close runs Compose teardown without removing named volumes, so the nested Docker cache survives.

## Reset

Use `npm run sandcastle:docker-reset` to clear Docker-capable Sandcastle state:

```sh
npm run sandcastle:docker-reset
```

Reset refuses to run while `sandcastle-llm-hanabi-dind` is running. When the sidecar is stopped or exited, reset removes only that deterministic sidecar and the `sandcastle-llm-hanabi-dind-cache` volume if present. It must not remove host Docker containers, images, networks, unrelated volumes, or use broad Docker prune commands.

The narrow manual equivalent is:

```sh
docker ps -a --filter 'name=^sandcastle-llm-hanabi-dind$' --format '{{.Names}}\t{{.State}}'
docker rm sandcastle-llm-hanabi-dind
docker volume rm sandcastle-llm-hanabi-dind-cache
```

Only run the removal commands when the sidecar is stopped or exited.

## Remaining #36 Work

Remaining #36 work, including #62 through #66, should continue with Compose and Docker-capable Sandcastle assumptions. Do not revive the old native Hanabi.live runner path for Sandcastle-container workflows.
