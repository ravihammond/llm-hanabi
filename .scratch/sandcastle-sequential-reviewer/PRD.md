# PRD: Sandcastle Sequential Reviewer for llm-hanabi

## Problem Statement

The repository has a working historical Sandcastle simple-loop setup, but the active Sandcastle setup is still close to the official sequential-reviewer scaffold and is not yet ready for autonomous `llm-hanabi` ticket work.

The desired workflow is stricter than the scaffold. This is a Python/JAX research codebase with RL environments, algorithms, models, evaluation code, experiment configs, and potentially expensive or stochastic behavior. Autonomous work needs test-driven implementation, a real review gate, deterministic branch mapping, bounded verification, controlled artifacts, and durable handoff without accidentally touching existing GitHub PRDs or active project tickets.

The current setup also needs to preserve proven operational behavior from the old simple-loop runner: smoke mode, live stdout logging, iteration count control, Docker image build-if-missing, GitHub token injection from host `gh auth token`, Codex auth mounted from `~/.codex-shared`, Codex auth copied into the sandbox, `CODEX_HOME=/home/agent/.codex`, no direct `dexctl` calls, and fast smoke tests that prove Docker/GitHub/Codex plumbing.

## Solution

Build a v1 Sandcastle sequential-reviewer workflow tailored to `llm-hanabi`.

The runner will select one open `ready-for-agent` GitHub issue at a time, create or reuse a deterministic `sandcastle/issue-{number}` branch, run a Codex implementer, run a separate Codex reviewer on the same sandbox and branch, then run a read-only extractor pass that emits structured review output. The runner, not the agents, will validate the structured result, write local artifacts, push approved branches, post the final GitHub issue comment, and close only approved issues.

The workflow will keep the active coding standards file unchanged, embed TDD principles directly in the implement prompt, use `gpt-5.4` with high reasoning for implementer, reviewer, and extractor, and use staged verification suited to CPU-only Python/JAX development. Smoke mode will share the same Docker/Codex/GitHub setup path as real mode while remaining read-only and fast.

The PRD and later implementation tickets for this setup live locally under `.scratch` for now. This avoids interfering with the repository's existing GitHub PRDs and issues.

## User Stories

1. As the repository owner, I want Sandcastle to select only `ready-for-agent` issues, so that autonomous work starts only from bounded, specified, AFK-ready tickets.
2. As the repository owner, I want deterministic `sandcastle/issue-{number}` branches, so that reruns resume the same work instead of creating timestamp branch sprawl.
3. As the repository owner, I want the implementer and reviewer to share one sandbox and branch per issue, so that review sees exactly the implementation branch it must accept or block.
4. As the repository owner, I want the implementer and reviewer to be separate Codex runs, so that review has fresh context and a different mandate from implementation.
5. As the repository owner, I want both implementer and reviewer to use `gpt-5.4` with high reasoning, so that subtle JAX/RL defects get stronger analysis throughout the workflow.
6. As the repository owner, I want TDD rules embedded directly in the implement prompt, so that test-driven behavior does not depend on personal Codex skills being available inside the container.
7. As an implementer agent, I want clear TDD instructions, so that I write one failing behavior test, make the smallest passing implementation, repeat vertically, and refactor only while green.
8. As a reviewer agent, I want a constrained repair scope, so that I can fix correctness, test, verification, flakiness, and maintainability issues without expanding the ticket.
9. As the repository owner, I want GitHub issue closure to happen only after review passes, so that "done" means implemented, reviewed, verified, and accepted.
10. As the repository owner, I want the runner to own final comments and closure, so that issue state transitions are mechanical and based on validated structured output.
11. As the repository owner, I want approved branches pushed before closure, so that accepted work is durable and inspectable even without a PR workflow.
12. As the repository owner, I want no automatic merge to main in v1, so that branch acceptance and repository integration remain separate decisions.
13. As the repository owner, I want no PR creation in v1, so that the initial workflow stays focused on sequential implementation, review, and durable branch handoff.
14. As the repository owner, I want blocked issues to remain open and stop the current run, so that the runner does not repeatedly churn through the same `ready-for-agent` issue.
15. As the repository owner, I want no label edits in v1, so that the only issue state mutation is final comment and closure for approved work.
16. As the repository owner, I want `--iterations N` preserved, so that I can batch approved issues when I choose to.
17. As the repository owner, I want real mode to default to one iteration, so that v1 is conservative until the workflow proves itself.
18. As the repository owner, I want `--stdout` preserved, so that I can watch agent behavior live during smoke and real runs.
19. As the repository owner, I want `--smoke` preserved, so that I can quickly verify Docker, GitHub auth, Codex auth, account switching, and `/tmp` writes.
20. As the repository owner, I want smoke mode to share the real sandbox/auth path, so that smoke proves the fragile operational pieces used by real work.
21. As the repository owner, I want smoke mode to be read-only, so that it never selects issues, edits files, commits, pushes, comments, closes, or changes labels.
22. As the repository owner, I want Docker image build-if-missing behavior, so that first runs bootstrap the sandbox image without a separate manual step.
23. As the repository owner, I want a manual rebuild reminder when the image already exists, so that Dockerfile changes are explicit and do not cause surprise rebuilds.
24. As the repository owner, I want Sandcastle to mount `~/.codex-shared` read-only, so that `dexctl` remains the external account selector.
25. As the repository owner, I want Codex auth copied into `/home/agent/.codex`, so that the sandboxed Codex CLI can authenticate with the already selected account.
26. As the repository owner, I want only Codex auth/config/rules copied, so that personal skills, sessions, history, caches, plugins, memories, and logs do not leak into the sandbox.
27. As the repository owner, I want `CODEX_HOME` set consistently, so that hooks, smoke commands, Codex agents, and subprocesses resolve auth from the same directory.
28. As the repository owner, I want the Docker image to stay CPU-only, so that v1 remains stable and avoids CUDA/GPU complexity.
29. As the repository owner, I want the sandbox environment to force CPU/headless defaults, so that JAX, MuJoCo, pygame, plotting, and W&B behavior are predictable.
30. As the repository owner, I want no Docker CPU limit by default, so that normal tests are not slowed or made flaky by artificial throttling.
31. As the repository owner, I want the Dockerfile to keep Matt's Node-based shape, so that it stays close to the official Sandcastle container pattern.
32. As the repository owner, I want `uv` and Python 3.11 preinstalled in the image, so that real issue runs do not spend time bootstrapping the interpreter.
33. As the repository owner, I want real mode to run `uv sync --locked`, so that dependencies are reproducible and lockfile drift fails early.
34. As the repository owner, I want smoke mode to skip dependency sync, so that smoke stays fast and focused on plumbing.
35. As the repository owner, I want no `copyToWorktree` dependency copying, so that host virtualenvs, caches, artifacts, and platform-specific state do not enter the sandbox.
36. As the repository owner, I want a conservative headless scientific system-library baseline, so that predictable import/runtime failures do not block first real use.
37. As the repository owner, I want macOS-safe UID/GID alignment in the Dockerfile, so that image builds work with common macOS group IDs and generated files keep host ownership.
38. As the repository owner, I want provider-level UID checks left to Sandcastle, so that the project runner does not duplicate Docker provider internals.
39. As the repository owner, I want staged reviewer verification, so that narrow changes run focused checks and broader/JAX/shared changes escalate appropriately.
40. As the repository owner, I want expensive training and evaluation commands opt-in per issue, so that agents do not run long jobs or create artifacts without bounded acceptance criteria.
41. As the repository owner, I want flaky and stochastic tests treated as defects, so that acceptance is not based on retry-until-green behavior.
42. As the repository owner, I want unrelated known-baseline flaky failures documented rather than silently blocking every issue, so that progress is possible without hiding regressions.
43. As the repository owner, I want experiment outputs and generated artifacts default-denied, so that autonomous commits stay reviewable and source-like.
44. As the repository owner, I want checked-in configs editable when required by the issue, so that experiment behavior can still be changed deliberately.
45. As the repository owner, I want PRDs referenced by issues read as context but not as binding scope, so that implementation stays constrained to the selected issue.
46. As the repository owner, I want parent PRD issues skipped when they link to implementation children, so that the runner does not try to implement broad planning documents.
47. As the repository owner, I want no-commit implementer outcomes to stop immediately, so that blocked or already-satisfied issues do not proceed to misleading review or closure.
48. As the repository owner, I want a read-only extraction pass after review, so that structured review artifacts can be generated without asking the reviewer to self-format perfectly.
49. As the repository owner, I want extraction retries bounded to three attempts, so that malformed structured output can be corrected cheaply without rerunning implementation or review.
50. As the repository owner, I want local per-issue artifacts, so that I can audit the runner's final verdict, summary, and checks without digging through logs.
51. As the repository owner, I want generated runner artifacts ignored by Git, so that local audit files do not become source changes.
52. As the repository owner, I want exact checks and skipped checks in the structured result, so that staged verification is auditable rather than prose-only.
53. As the repository owner, I want artifact-policy confirmation required for approval, so that generated outputs, checkpoints, W&B files, and large binaries cannot slip into accepted work.
54. As the repository owner, I want the coding standards file left unchanged, so that existing local standards are treated as authoritative and not overwritten during setup.
55. As a future maintainer, I want the v1 setup to avoid porting Matt's full PR machinery, so that the first implementation remains understandable and specific to this repository.

## Implementation Decisions

- Use a local markdown PRD for this Sandcastle setup work now. Do not publish this PRD to GitHub and do not create implementation issues in this step.
- Keep the v1 architecture as a sequential-reviewer workflow: runner-side issue selection, deterministic issue branch, implementer phase, reviewer phase, extractor phase, then runner finalization.
- Use `ready-for-agent` as the only binding backlog selection label. `Sandcastle` may remain metadata but must not be the readiness gate.
- Select one open `ready-for-agent` issue deterministically by sorting issue numbers ascending. Skip explicitly blocked issues and obvious parent PRD/planning issues that link to implementation children.
- Use `sandcastle/issue-{number}` as the deterministic branch name. Create or reuse that branch before starting the shared sandbox.
- Preserve `--iterations N`, but default real mode to one iteration. Stop immediately on blocked verdict, no implementer commits, extraction failure, setup failure, or no suitable issue.
- Preserve `--smoke` and `--stdout`.
- Real mode uses the shared sandbox branch path. Smoke mode uses the same Docker/Codex/GitHub setup path but skips issue selection and dependency sync.
- Use `gpt-5.4` with high reasoning effort for implementer, reviewer, and extractor.
- Set `CODEX_HOME=/home/agent/.codex` in both Docker sandbox env and Codex agent env.
- Mount host `~/.codex-shared` read-only and copy only the auth/config allowlist into the sandbox Codex home.
- Do not copy personal Codex skills into the sandbox. Embed TDD rules directly in the implement prompt.
- Do not call `dexctl` from the runner. Account selection remains an external host concern.
- Get `GH_TOKEN` from the host environment if present, otherwise from `gh auth token`.
- Use runner-owned finalization. Agents must not comment, close issues, push branches, create PRs, merge, or edit labels.
- On approved verdict, the runner pushes the issue branch to origin, posts a final issue comment, and closes the issue as completed.
- On blocked verdict, the runner posts a final issue comment, leaves the issue open, does not push by default, and stops the invocation.
- If the implementer produces no commits, the runner stops without reviewer, extractor, push, comment, close, or label edits.
- Use a separate read-only extractor run after review. The extractor receives reviewer stdout and runner metadata as prompt input and emits exactly one structured review result block.
- Use a bounded extraction-only retry loop with a maximum of three attempts. Include validation errors and previous invalid output in retry prompts.
- Write local artifacts for each issue: review result JSON, summary markdown, and verdict text. Ignore generated artifacts in Git.
- Keep the active coding standards file unchanged and have prompts refer to it as authoritative.
- Do not port Matt's full PR workflow machinery in v1. Borrow process patterns only: issue context, deterministic branches, implement/review split, structured extraction, staged verification, handoff artifacts, and runner-owned finalization.
- Do not use the old simple-loop merge-to-head strategy for real ticket work.
- Do not use `copyToWorktree` for dependency state. The Docker image and setup hook provide the runtime environment.
- Keep the Sandcastle Docker image based on `node:22-bookworm` and add Python support through uv-managed Python.
- Install uv in the image from the official uv image and preinstall Python 3.11 during image build.
- Real mode runs `uv sync --locked` after Codex auth copy. Smoke mode skips dependency sync by default.
- Keep the Docker image CPU-only. Do not add CUDA, GPU runtime configuration, or GPU-specific dependency handling.
- Include a conservative CPU/headless scientific system-library baseline for JAX/scientific Python imports and tests.
- Harden UID/GID alignment for macOS group conflicts while preserving build-time ownership alignment.
- Leave Docker provider UID pre-flight checks to Sandcastle.
- Do not set a Docker CPU limit by default.
- Set Docker sandbox environment defaults for CPU/headless/no-external-logging behavior: JAX CPU platform, OSMesa MuJoCo rendering, hidden pygame support prompt, and disabled W&B mode.
- Use build-if-missing Docker image behavior only. If the image already exists, print a manual rebuild reminder rather than hashing the Dockerfile or rebuilding automatically.

## Testing Decisions

- Good tests verify external behavior through public interfaces. They should not couple to private functions, internal collaborators, or incidental implementation shape.
- Code changes should follow TDD: write and run one failing behavior test, implement the smallest correct passing change, repeat one vertical slice at a time, then refactor while green.
- Do not write all tests first and then all implementation. Tests should respond to what the previous vertical slice revealed.
- Prefer behavior and integration-style tests through public interfaces. Avoid mocking internal modules or collaborators.
- The Sandcastle runner should have focused tests for CLI argument parsing, iteration defaulting, issue selection, branch naming, review-result extraction, validation, artifact writing, and finalization decisions.
- The auth/smoke path should be validated with the dedicated smoke prompt rather than by real ticket execution.
- Reviewer verification should be staged. It should always include a cheap syntax/import sanity check and focused tests for the changed area, then escalate based on touched surface.
- Non-JAX changes should normally run focused tests and broader non-JAX pytest when appropriate.
- JAX, environment, shared utility, fixture, dependency, config, or multi-module changes should escalate to targeted JAX checks or the full suite as warranted.
- Expensive training, large rollouts, W&B-backed runs, heavy downloads, and artifact-producing commands are not default verification. They require explicit issue authorization with bounded command, seed policy, budget, expected signal, and artifact policy.
- Flaky or stochastic tests should be made deterministic where possible through fixed seeds, small fixtures, explicit tolerances, and invariant/property checks.
- An unrelated known-baseline flaky failure may be documented without blocking closure only when changed-area verification passes and the failure is clearly unrelated. New, related, ambiguous, or changed-surface failures block closure.
- Smoke mode verifies Docker, Codex auth, GitHub auth, stdout logging, clean repo behavior, and `/tmp` write/read plumbing. It is not ticket acceptance verification.
- Dockerfile changes should be validated by rebuilding the Sandcastle image and running smoke mode before trusting real ticket work.

## Out of Scope

- Creating GitHub issues for this PRD.
- Creating local implementation issue files in this step.
- Porting Matt's full `agent-workflows` PR review, inline comment, reply, update-branch, or merge machinery.
- Parallel planner or dependency graph implementation.
- Auto-merging approved branches to main.
- Creating PRs for approved branches.
- Label editing or blocked-label policy.
- Dockerfile hash tracking, automatic image rebuild-on-change, or `--rebuild-image`.
- Docker CPU limit CLI/env plumbing.
- GPU/CUDA support.
- Copying `.venv`, host dependency state, Codex skills, Codex sessions, history, cache, plugins, memories, or logs into the sandbox.
- Running long training/evaluation by default.
- Editing the active coding standards file.
- Changing the repository's existing GitHub-oriented agent setup docs.

## Further Notes

- This PRD intentionally lives in local `.scratch` space because the repository already has another active GitHub PRD/issues workflow that should not be disturbed.
- Later implementation tickets can be written as local markdown files under this feature directory using the local issue-tracker convention.
- The first implementation should prioritize a working, inspectable v1 over a fully generalized platform.
- The most important acceptance signal is that smoke mode proves the old working operational path still works, and real mode can process one `ready-for-agent` issue through implement, review, extraction, artifact writing, branch push, final comment, and closure only when approved.
