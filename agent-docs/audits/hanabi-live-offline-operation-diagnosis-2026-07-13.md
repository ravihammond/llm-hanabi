# Hanabi.live Offline-Operation Diagnosis

Date: 2026-07-13

Status: diagnosis complete; no production code changed

## Executive conclusion

The game traffic is already local, but the startup path is not offline-safe.

The primary cause is that every normal `hanabi-live play` invocation constructs the local Docker stack with `build_images=True`, and `DockerComposeStack.start()` consequently runs:

```text
docker compose ... up -d --build
```

That build is part of every roster shape, including `human.local + Willflame`. The build graph contains several operations that require the public internet on a cold or invalidated cache:

- pulling the `postgres`, `node`, `golang`, and `debian` base images;
- `npm install`, whose lockfile resolves packages from `registry.npmjs.org`;
- `go build` in a clean builder without a vendored module tree, which may download Go modules;
- `apt-get update` and `apt-get install`.

This explains why the problem feels intermittent. With a completely warm Docker cache, `--build` may finish without a visible network failure. Once source changes invalidate a layer, an image is missing, or Docker needs registry/package metadata, the same command needs internet access. The current Dockerfile copies the entire `third_party/hanabi-live` tree before both the Node and Go build steps, so ordinary source edits invalidate expensive dependency-bearing layers.

The behavior is amplified by teardown ordering: `DockerComposeStack.start()` stops the existing stack before it starts/builds the replacement. An offline build failure therefore removes a possibly working local stack and leaves the whole session unavailable.

This default was introduced in commit `3d279b0e` (`feat: expand Hanabi.live Sandcastle docker workflow`, 2026-06-30). Before that change, the normal stack start did not add `--build`.

### What is not broken

The application-level routing matches the intended architecture:

| Participant/control path | Actual target | Internet-dependent? |
| --- | --- | --- |
| Local human browser | loopback Hanabi.live port | No |
| Research control client | `http://127.0.0.1:8081` | No |
| Willflame | `http://hanabi-live-server`, converted to `ws://hanabi-live-server/ws` | No |
| Hanabi.live database | Compose-local database service | No |
| Remote human | Cloudflare Quick Tunnel | Yes, intentionally |

Cloudflare is not started for a roster without a remote human. A diagnostic snapshot of the live stack showed the local server, database, and three Willflame containers, with no `cloudflared` container. A Willflame runtime log confirmed:

```text
Willflame connected to http://hanabi-live-server with HGroup.
```

So local humans and Willflame are not accidentally connecting to the public Hanabi.live service. The unwanted dependency happens while preparing containers, before and around game startup.

## Required runtime contract

The desired behavior should be made explicit as two invariants:

1. After a deliberate online preparation/install step has completed, `hanabi-live play` must never build, pull, resolve, or download anything. A roster with no remote human must run with zero required internet connectivity.
2. If a remote human is rostered, only the Cloudflare tunnel may require egress. The server, database, local browser path, control plane, and all bot clients must keep using local addresses and must continue working if the tunnel/internet disappears.

A first-ever run on a machine cannot be made offline without already having dependencies and images. The practical guarantee is therefore “prepare once while online; every play invocation is offline-safe.” Preparation must be separate from play rather than silently performed by play.

## Feedback loop and reproduction

The compact red-capable command used during diagnosis was:

```sh
uv run --no-sync python -c 'from hanabi_live import cli; a=cli._build_parser().parse_args(["play", "--player1", "human.local", "--player2", "willflame"]); s=cli._build_stack(a); print(f"local_only build_images={s.build_images}"); assert not s.build_images, "RED: local-only hanabi-live schedules docker compose --build"'
```

Observed output:

```text
AssertionError: RED: local-only hanabi-live schedules docker compose --build
local_only build_images=True
```

This is fast (about 0.2 seconds), deterministic, unattended, and exercises the real CLI-to-stack configuration seam. A second harness drove `DockerComposeStack.start()` with a recording command runner and observed the concrete command suffix `up -d --build`.

The minimization result was:

```text
original_local_human_willflame: RED; build_images=True; up=[['up', '-d', '--build']]
willflame_removed_two_local_humans: RED; build_images=True; up=[['up', '-d', '--build']]
roster_removed_stack_minimum: RED; build_images=True; up=[['up', '-d', '--build']]
original_plus_no_build: GREEN; build_images=False; up=[['up', '-d']]
repeat_1: RED
repeat_2: RED
repeat_3: RED
```

Willflame and the local human are therefore not load-bearing for the bug. The load-bearing condition is a normal stack-owning play invocation using the default build policy.

## Root-cause chain

### 1. Normal play defaults to building

`src/hanabi_live/stack.py:52` defines `build_images: bool = True`. Lines 75-86 append `--build` to every normal stack start.

`src/hanabi_live/cli.py:957-964` only changes that default when the user supplies the undocumented `--no-build-stack` flag. The current test suite deliberately locks in both behaviors:

- `tests/hanabi_live/test_cli_play.py:196-201` asserts that `--no-build-stack` disables building;
- `tests/hanabi_live/test_cli_play.py:204-209` asserts that normal play builds by default.

The second expectation is the direct regression point for the offline requirement.

### 2. A rebuild is genuinely network-dependent

`docker/hanabi-live.Dockerfile` has remote base images at lines 3, 10, 31, and 48. Its client stage runs `npm install` at lines 25-29. Its Go stage runs `server/build_server.sh` at line 46; that script executes `go build`, while `server/src/go.mod` declares external modules and no vendor tree exists. Its final stage runs `apt-get update` at lines 55-57.

The Node and Go stages each copy the whole fork before dependency resolution/building (`Dockerfile` lines 17 and 38). As a result, edits unrelated to dependency manifests can invalidate layers that need package servers. The current submodule is dirty, including `package.json`, `package-lock.json`, client code, templates, and tests, which makes a rebuild especially likely in the present workspace. Those edits predated this diagnosis and were not changed.

The current runtime snapshot corroborates the path: the active server container had been up for roughly 17 minutes while its image had been freshly created roughly 21 minutes earlier. That timing is consistent with the normal play launch rebuilding the server image immediately before starting it; this is an inference from the timestamps rather than a captured build log.

### 3. Teardown happens before offline readiness is known

`src/hanabi_live/stack.py:69` calls `self.stop()` before checking/building the replacement. The CLI also starts previous-session cleanup early in play setup. If the subsequent build cannot reach a registry or package server, the command does not fall back to the already-built/running local stack.

Offline prerequisites must be checked before any existing service or volume is removed.

### 4. The existing opt-out is useful but not a hard offline guarantee

`--no-build-stack` removes the explicit `--build`, and the repository already has a test for starting from prebuilt images. It is not documented in the CLI reference.

More importantly, the generated command is only `docker compose up -d`. It does not pass Docker Compose's explicit `--no-build --pull never` controls. If an image is missing or Compose policy decides it must be built/pulled, play can still attempt network access.

The Willflame startup has the same guarantee gap. `src/hanabi_live/willflame.py:103-115` starts generated services without `--pull never`. The service uses `node:22-bookworm`, so a machine without that cached image can pull it during play.

The required server, database, Node, and Cloudflare images happen to be present in the current local Docker cache. That makes the workaround below practical now, but it is state-dependent rather than enforced.

### 5. `uv run` is another preparation boundary

The documented launcher is `uv run hanabi-live ...`. `uv run` may synchronize the environment when it is stale. The current environment and lockfile were checked and are up to date, so this was not the reproduced failure. For a formal offline contract, play documentation or a wrapper should still use `uv run --offline --no-sync` (or invoke the already-installed virtual-environment entry point directly), while dependency synchronization belongs in the preparation step.

## Ranked hypotheses and results

| Rank | Hypothesis | Result |
| --- | --- | --- |
| 1 | Every play invocation rebuilds the base stack | Confirmed. The exact local roster produces `up -d --build`; removing only the build flag turns the repro green. |
| 2 | Willflame falls back to public `hanab.live` | Falsified. Generated runtime commands use `http://hanabi-live-server`; the live log confirms that target. |
| 3 | Critical browser assets are hosted externally | Falsified as a startup/gameplay dependency. The main CSS, JS, fonts, images, and WebSocket URL are same-origin/local. There are user-clicked external links and an optional Discord custom-emoji CDN path, but they do not bootstrap the game. |
| 4 | Cloudflare starts for local-only rosters | Falsified. Tunnel construction is guarded by `_has_remote_human`, the Compose service is behind the `remote` profile, and no tunnel was present in the live local stack. |
| 5 | The server blocks startup on an external service | Falsified for the local configuration. Sentry and Discord are disabled; Google Analytics middleware is only installed when `GA_TRACKING_ID` is set, and the local environment does not set it. Local health and players connected successfully. |

## Recommended fix

### Priority 0: split preparation from play

Add an explicit preparation operation, for example `hanabi-live prepare`, that is intentionally allowed to use the internet and does all of the following while online:

1. synchronize the `uv` environment;
2. build the two repository-owned Hanabi.live images;
3. pull/pin the Willflame Node runtime image;
4. optionally pull the pinned Cloudflare image for remote-human use;
5. record/check the expected image IDs and report offline readiness.

Normal `play` must never perform those operations implicitly.

### Priority 0: make runtime startup fail-closed for network

Change base-stack play startup to invoke Compose with explicit runtime-only controls:

```text
docker compose ... up -d --no-build --pull never
```

Change Willflame service startup to include at least `--pull never` (and `--no-build` for a uniform contract). Do this for both local-only and remote-human rosters; remote-human presence should authorize only tunnel egress, not rebuilding local components.

Before stopping anything, preflight all images required by the resolved roster:

- always: local server and database images;
- when Willflame is rostered: pinned Node runtime image;
- when a remote human is rostered: pinned Cloudflare image, or explicitly allow only that image/tunnel setup to use the network.

If a prerequisite is missing, leave the existing stack untouched and return a targeted error such as: “Offline runtime image X is missing; run `hanabi-live prepare` while online.”

The public option should preferably become an opt-in `--build-stack`/`prepare` action rather than the current opt-out `--no-build-stack` default.

### Priority 1: enforce the boundary with Compose networks

Command policy prevents accidental pulls/builds, but network topology can enforce the stronger statement that only the tunnel talks to the internet.

Define an `internal: true` game network and attach the database, Hanabi.live server, and every Willflame service only to it. For remote play, attach `cloudflared` to both that internal network and a separate egress-capable network. This lets the tunnel reach `hanabi-live-server` locally while keeping the server, database, and bots without a route to the public internet.

Keep the host browser and control API on their existing loopback-published ports. Verify Docker Desktop/Colima port publishing with the internal network in an integration test before adopting this topology.

For an absolute browser-side contract, research mode should also prevent automatic external resources (for example Discord custom emoji) with same-origin assets or an appropriate Content Security Policy. Ordinary external help links are user-initiated and are not part of gameplay bootstrap.

### Priority 1: make online builds predictable and cache-friendly

The preparation build should:

- pin base images and `cloudflared` by immutable version/digest instead of mutable tags such as `node:22-bookworm` and especially `cloudflare/cloudflared:latest`;
- copy Node package manifests/lockfiles first and use `npm ci`, then copy application source;
- copy `go.mod`/`go.sum`, run `go mod download`, then copy Go source;
- retain the full-source copy only after dependency layers.

This does not replace the runtime no-network controls, but it makes deliberate online preparation faster and less sensitive to unrelated source edits.

### Priority 1: add regression coverage at the real seams

A correct regression seam exists; the architecture does not prevent this bug from being locked down. Add or change tests for:

1. `human.local + Willflame` defaults to runtime-only startup and emits `--no-build --pull never`;
2. two local humans and bot-only rosters use the same offline-safe policy;
3. a remote-human + local-human + Willflame roster keeps base/Willflame commands local and starts exactly one tunnel service;
4. the Willflame start command cannot pull its Node image;
5. missing-image preflight fails before `stack.stop()` and leaves an existing healthy stack untouched;
6. Compose configuration gives only `cloudflared` an egress-capable network;
7. an opt-in end-to-end smoke test starts from prepared images with outbound access unavailable, loads the local UI, connects Willflame, and advances at least one game action.

The existing `test_play_builds_stack_images_by_default` expectation should be inverted/replaced. The existing tests for local Willflame addressing and remote-human tunnel gating should remain.

## Immediate workaround before code changes

Because the necessary images are currently cached on this machine, the closest available offline invocation is:

```sh
uv run --offline --no-sync hanabi-live play --config path/to/game.yaml --no-build-stack
```

Build once while online after relevant source changes, then use that command offline. This is a workaround, not the final guarantee: current play code does not force `--pull never`/`--no-build`, does not preflight before teardown, and the cached image may not contain the latest dirty submodule changes.

## Validation scope and workspace safety

No pytest command was run because the repository instructions prohibit test execution for analysis-only work unless explicitly requested. Validation used standalone `uv run --no-sync` diagnostic harnesses, source inspection, Git history, Docker Compose help/config inspection, and read-only inspection of the already-running containers/images/logs.

No production code, configuration, submodule content, containers, or running services were changed or stopped. No temporary diagnostic file remains. The pre-existing dirty worktree was preserved; this report is the only file added by the diagnosis.
