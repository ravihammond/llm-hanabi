# Sandcastle Modes

This repo has two Sandcastle execution modes.

## Standard Sandcastle Sandbox

The Standard Sandcastle Sandbox is the default for ordinary coding loops:

```sh
npm run sandcastle
```

It uses the same `sandcastle:llm-hanabi` image as Docker-capable mode, so the
Docker CLI and Compose plugin are present in the image. Standard mode is still
not Docker-capable because it does not get a Docker daemon, a privileged sidecar,
or the `DOCKER_HOST` runtime wiring. Standard worker concurrency remains
controlled by the normal Sandcastle runner settings.

## Docker-capable Sandcastle Sandbox

The Docker-capable Sandcastle Sandbox is an explicitly trusted mode for workflows that need Docker or Docker Compose. Run it with `npm run sandcastle -- --docker`:

```sh
npm run sandcastle -- --docker
```

Compose owns the Docker-capable `dindtest` topology and lifecycle. The repo-owned Compose file declares the Docker-client-only agent service and the privileged DinD sidecar service; the provider supplies runtime Sandcastle values such as the host worktree path, the container worktree path, and shared agent environment. The larger Sandcastle runner remains out of scope for the Compose-backed `dindtest` workflow.

The nested Docker API is loopback-only inside the sandbox pair through `DOCKER_HOST=tcp://localhost:2375` and is not published to the host or LAN. The privileged sidecar enables nested Docker for trusted local automation; it is not a hard security boundary.

`dindtest` passes `projectName: "sandcastle-llm-hanabi-dindtest"` to the Compose provider, so both `--exec` and prompt-mode runs use the same outer Compose project. The project name is supplied at the provider call site because the provider invokes Docker Compose with `-p`, which takes precedence over any top-level Compose `name:` field. The nested Docker cache lives in the repo-scoped named volume `sandcastle-llm-hanabi-dind-cache`, mounted into the sidecar at `/var/lib/docker`. The Sandcastle worktree is mounted at `/home/agent/workspace` for both the agent service and the DinD sidecar so nested Compose bind mounts resolve against the same path.

Docker-capable `dindtest` is treated as a single-active-session workflow. The no-concurrency rule prevents two Docker-capable workers from sharing or tearing down the same Compose project. Standard Sandcastle Sandbox worker concurrency behavior is unchanged.

## Compose Lifecycle

Compose owns startup and teardown for the local Docker-capable `dindtest`
sandbox pair. Compose uses provider-local `compose.yaml`: the provider invokes
Compose from the folder that owns the Compose setup and passes `compose.yaml` as
the base file, with generated override files layered after it:

- `dindtest` startup runs `docker compose down --remove-orphans`, then `docker compose up --wait --remove-orphans`.
- The provider does not pre-remove fixed container names; Compose owns service container recreation.
- Normal close uses `docker compose down --remove-orphans`.
- Normal close does not remove the `sandcastle-llm-hanabi-dind-cache` volume, so the nested Docker cache survives.

The service containers are ephemeral for each Docker-capable `dindtest` run. Nested image and build cache survives through the named cache volume, not through long-lived containers.

## Local dindtest Compose Path

The local `dindtest` workflow is the first Compose-backed Docker-capable path:

```sh
npm run sandcastle_dindtest -- --config path/to/config.yaml --exec
```

`dindtest` opts the local Compose provider into declared Git submodule
preparation with `submodules: "recursive"`. Before the Compose-backed agent
starts, `dockerCompose(...)` syncs, initializes, verifies, and recursively
updates submodules in the Sandcastle worktree. This keeps the temporary worktree
isolated while ensuring the nested Docker daemon can build Hanabi.live from
vendored source files. Compose provider submodule preparation remains disabled
by default for callers that do not set a `submodules` option.

`dindtest` omits `composeFile`; the provider uses its folder-local `compose.yaml`
for the implemented local Compose path. In this repo that file is
`.sandcastle/compose.yaml`. That Compose file owns the stable topology: a
Docker-client-only agent service using `sandcastle:llm-hanabi`, a privileged
DinD sidecar service, shared network namespace,
`DOCKER_HOST=tcp://localhost:2375`, no host port publishing for the nested
Docker API, the shared `/home/agent/workspace` worktree mount, and the
`sandcastle-llm-hanabi-dind-cache` volume mounted at `/var/lib/docker`.

`dindtest` passes the stable project name `sandcastle-llm-hanabi-dindtest` through the provider's `projectName` option. `--exec` runs and prompt-mode runs both call the same sandbox factory, so they share the same outer Compose project identity, the same DinD sidecar lifecycle, and the same named Docker cache volume. `dindtest` startup runs Compose teardown for that named project before starting it again with `up --wait --remove-orphans`. Normal close runs Compose teardown without removing named volumes, so the nested Docker cache survives.

## Reset

Use `npm run sandcastle:docker-reset` for the existing Docker-capable reset helper:

```sh
npm run sandcastle:docker-reset
```

For Compose-owned `dindtest`, reset guidance stays narrow: stop the named Compose project and remove only the `sandcastle-llm-hanabi-dind-cache` volume when needed. The rule is that broad Docker prune commands are out of scope. Reset must not remove host Docker containers, images, networks, or unrelated volumes.

The narrow manual equivalent is:

```sh
cd .sandcastle
docker compose -f compose.yaml --project-directory "$PWD" -p sandcastle-llm-hanabi-dindtest down --remove-orphans
docker volume rm sandcastle-llm-hanabi-dind-cache
```

Only remove the cache volume when the nested Docker build/image cache should be discarded.

## Remaining #36 Work

Remaining #36 work, including #62 through #66, should continue with Compose and Docker-capable Sandcastle assumptions. Do not revive the old native Hanabi.live runner path for Sandcastle-container workflows.
