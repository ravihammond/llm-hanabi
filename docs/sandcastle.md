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

Compose owns the Docker-capable `dindtest` topology and lifecycle. The repo-owned Compose file declares the Docker-client-only agent service and the privileged DinD sidecar service; the provider supplies runtime Sandcastle values such as the host worktree path, the container worktree path, and shared agent environment. The larger Sandcastle runner remains out of scope for the Compose-backed `dindtest` workflow.

The nested Docker API is loopback-only inside the sandbox pair through `DOCKER_HOST=tcp://127.0.0.1:2375` and is not published to the host or LAN. The privileged sidecar enables nested Docker for trusted local automation; it is not a hard security boundary.

The nested Docker cache lives in the repo-scoped named volume `sandcastle-llm-hanabi-dind-cache`, mounted into the sidecar at `/var/lib/docker`. The Sandcastle worktree is mounted at `/home/agent/workspace` for both `sandcastle-llm-hanabi-dind-agent` and `sandcastle-llm-hanabi-dind` so nested Compose bind mounts resolve against the same path.

Docker-capable mode is limited to one worker. That no-concurrency rule prevents two Docker-capable workers from sharing or tearing down the same deterministic sidecar. Standard Sandcastle Sandbox worker concurrency behavior is unchanged.

## Compose Lifecycle

Compose owns startup and teardown for the local Docker-capable `dindtest` sandbox pair:

- `dindtest` startup replaces only the exact deterministic `sandcastle-llm-hanabi-dind-agent` and `sandcastle-llm-hanabi-dind` containers before `docker compose up -d`.
- The replacement list is exact-name only and exists for this deterministic local workflow; broad container matching is out of scope.
- Normal close uses `docker compose down --remove-orphans`.
- Normal close does not remove the `sandcastle-llm-hanabi-dind-cache` volume, so the nested Docker cache survives.

The service containers are ephemeral for each Docker-capable `dindtest` run. Nested image and build cache survives through the named cache volume, not through long-lived containers.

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

When `--docker` is selected, `dindtest` uses `.sandcastle/docker-compose.dindtest.yml` for the implemented local Compose path. That Compose file owns the stable topology: a Docker-client-only agent service, a privileged DinD sidecar service, shared network namespace, `DOCKER_HOST=tcp://127.0.0.1:2375`, no host port publishing for the nested Docker API, the shared `/home/agent/workspace` worktree mount, and the `sandcastle-llm-hanabi-dind-cache` volume mounted at `/var/lib/docker`.

`dindtest` startup replaces only the exact deterministic `sandcastle-llm-hanabi-dind-agent` and `sandcastle-llm-hanabi-dind` containers before `docker compose up -d`. Normal close runs Compose teardown without removing named volumes, so the nested Docker cache survives.

## Reset

Use `npm run sandcastle:docker-reset` for the existing Docker-capable reset helper:

```sh
npm run sandcastle:docker-reset
```

For Compose-owned `dindtest`, reset guidance stays narrow: remove only the exact deterministic `sandcastle-llm-hanabi-dind-agent` and `sandcastle-llm-hanabi-dind` containers and the `sandcastle-llm-hanabi-dind-cache` volume. The rule is that broad Docker prune commands are out of scope. Reset must not remove host Docker containers, images, networks, or unrelated volumes.

The narrow manual equivalent is:

```sh
docker ps -a --filter 'name=^sandcastle-llm-hanabi-dind-agent$' --format '{{.Names}}\t{{.State}}'
docker ps -a --filter 'name=^sandcastle-llm-hanabi-dind$' --format '{{.Names}}\t{{.State}}'
docker rm sandcastle-llm-hanabi-dind-agent
docker rm sandcastle-llm-hanabi-dind
docker volume rm sandcastle-llm-hanabi-dind-cache
```

Only run the removal commands when the listed containers are stopped, exited, or known stale.

## Remaining #36 Work

Remaining #36 work, including #62 through #66, should continue with Compose and Docker-capable Sandcastle assumptions. Do not revive the old native Hanabi.live runner path for Sandcastle-container workflows.
