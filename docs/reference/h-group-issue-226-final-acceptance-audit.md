# H-Group issue #226 final two-path acceptance audit

Issue #226 is the audit-only acceptance ticket for PRD #185. This record does
not add a semantic implementation, compatibility path, private test seam, or
deleted-token scanner. It reconciles the repository at `hgroup-ravi` after
issues #187–#225 and separates evidence available in Sandcastle from evidence
that the durable host must still capture.

## Audit verdict

The inspected source has the intended two workflow entry points: selected-
action training and the installed `hsm-profiler` command. Fast public-seam
checks for command configuration and supervision, archive adapters, independent
physical-oracle literals, capacity proofs, raw proxy evaluation, normal no-HSM
live play, and the real Willflame configuration pass. Manual inspection found
no second package-root evaluator, evaluation sidecar, synthetic Willflame
comparison, live-debug calculation route, production fake, or test-module
dependency in the H-Group runtime.

Final baseline-relative acceptance is **not established in Sandcastle**. The
issue #187 baseline explicitly records that no raw timing or resource samples
were captured, and the issue #226 execution contract prohibits the JAX-marked,
known-multi-minute, and performance runs needed to create or compare those
samples. The same restriction leaves the real semantic parity, JAX composition,
and installed-command corpus gates unexecuted here. No estimate, source shape,
or fast substitute below is presented as that missing evidence.

The durable host must therefore complete the validation in [Durable-host
handoff](#durable-host-handoff) before PRD #185 receives final acceptance. A
failed host gate belongs to the implementation issue named there; issue #226
must not absorb its fix.

## Retained architecture

- `pyproject.toml` installs `hsm-profiler` from
  `obl.obl_train.conventions.h_group.profile:main`; its process command and
  versioned structured report are the rich public seam.
- The H-Group package root exports only `FollowViolation` and `HGroupRuntime`.
  `FollowViolation` has exactly the `follows` and `violates` Boolean leaves.
- `ArchiveReplaySpine.evaluate_selected` and
  `ArchiveReplaySpine.evaluate_hsm_profiled_catalogue` enter the same archive,
  boundary preparation, compiler, physical solver, world fold, rule, and
  hierarchy owners. `_runtime_shapes.RetainedProjection` has exactly
  `SELECTED` and `PROFILER`; callers select these as static specializations,
  not through a traced semantic-mode value.
- Profiler replay records Canonical Transitions through the archive reducer and
  reports one replay dispatch, zero traversal convention evaluations, and one
  catalogue dispatch. Catalogue actions are filtered by the authority legal
  mask before presentation. Selected training constructs a width-one request
  and returns the hierarchy pair directly.
- Raw evaluation constructs JAXMARL authority directly. The tested proxy route
  retains raw authority under `LogWrapper` without an HSM lane. Normal
  Hanabi.live imports, starts, advances, writes a replay, and shuts down while
  HSM modules are made unavailable. The retained Willflame configuration is
  `kind: willflame`, `convention: h-group`, Level 1 and produces the external
  Compose-managed client.
- ADR 0023, `CONTEXT.md`, and `h-group-runtime-contract.md` agree that the two
  workflow results are selected Follow/Violation and the command-owned
  legal-action catalogue. They retain exact exponential CSP complexity and do
  not describe a supported full-diagnostic, sidecar, policy-proposal, synthetic
  comparison, or live-debug pathway.

The compact typed failure carried only by the profiler is not the removed rich
per-training-lane failure path: unsuccessful commands publish no beliefs or
classifications, while selected-action training returns only `FollowViolation`.
Profiler phase callbacks are the real worker protocol used to report command
progress, not injectable test controls.

One inert production declaration remains: `contract.SelectedActionMode` has no
call site, is not exported, and does not select an executable. It is therefore
not a third pathway or a dynamic mode, but it is an orphan found by the manual
dead-code audit. If zero orphaned mode vocabulary is required, that deletion
belongs back in issue #210's public/API contraction rather than in this audit.

## Acceptance evidence matrix

| Gate | Sandcastle evidence | Status here |
| --- | --- | --- |
| Installed command, Boundary zero, nonempty presets, 2–5 players | Parser geometry and installed `--help` passed for every topology. Existing real-command nodes are JAX-marked. | Durable-host run required. The immutable performance corpus has nonempty cases for 2, 3, and 5 players but only Boundary zero for 4 players, so the host must also run a representative nonempty four-player command. |
| Selected Follow/Violation, including neither | Public type and width-one call path inspected. Worked semantic nodes exist in `test_workflow_scenarios.py` but are JAX-marked. | Durable-host run required. |
| Every-legal-action training/profiler parity | The semantic anchor declares six parity boundaries and all-action comparison. Worked two- and three-player command parity nodes exist. | Durable-host execution required for every legal action and all 2–5-player coordinates. |
| Independent oracle, privacy, chronology, correlation, capacity, witnesses | Three independent Boolean physical-oracle literals and all 13 offline capacity-proof checks passed. The JAX workflow counterparts were not run. | Partial; durable-host JAX gates required. |
| `jit`, outer `vmap`, `scan`, terminal replacement, lane independence | Archive adapter tests, including terminal transition preservation, passed. Compilation/composition nodes are JAX-marked. | Durable-host JAX gates required. |
| One replay and one catalogue dispatch | Report model and source call path expose exactly those two dispatch fields; traversal convention count is separate. | Real warm command confirmation required. |
| Exactly two compile-time projections, one source engine | Static call-graph and `RetainedProjection` inspection completed; no dynamic semantic selector found. | Pass by inspection. |
| Minimal training lowering | Issue #209's checked-in lowering audit records the two-leaf output and absent profiler/catalogue/diagnostic state. No durable lowering-structure test remains. | Pass by prior audit; host resource comparison still required. |
| Raw nested evaluation, normal live, Willflame | Raw proxy, no-HSM live, package/configuration, and real Willflame tests passed. Folder/self/cross/render routes were also inspected as raw evaluation callers. | Pass for fast adjacent seams; Docker/browser and full raw cross-play remain optional host evidence. |
| Versioned complete report and legal-only same-solve presentation | Structured schema, topology parsing, command help, optional bounded search detail, and absence of a policy route passed. | Real semantic report execution required. |
| Protocol and supervision | Fifteen focused tests passed for bounded terminal framing, oversize rejection, malformed framing, crash, timeout, noisy streams, interrupt cleanup, late descendants, and command options. | Pass for fast process seams. |
| Dead code and production test controls | Manual `rg`/call-site review found no H-Group imports from tests, fake implementations, test modes, removed diagnostic/sidecar/comparison names, or package-root compatibility facade. The unused, unexported `SelectedActionMode` declaration is recorded above. | One inert orphan referred to #210; no scanner or catchall fix was added. |
| Latency, XLA bytes, host bytes, dispatches, sampled RSS | The checked-in baseline has a protocol and budget but explicitly has no raw samples. | Not measurable here; durable-host capture required. |
| Complexity and documentation | Performance contract and runtime contract retain separate replay/shared/historical/action-local work and acknowledge exponential worst-case CSP complexity. | Pass by inspection. |

## Directional line-count reconciliation

Counts use `wc -l` over checked-in Python files, matching the issue #187 source
context. They are supporting evidence only.

| Surface | Issue #187 context | Current | Change | Planning estimate |
| --- | ---: | ---: | ---: | --- |
| H-Group production Python | 45,809 | 33,660 | −12,149 (−26.5%) | 12,000–18,000; initial contraction 40–50% |
| H-Group test Python | 23,589 | 6,179 | −17,410 (−73.8%) | 10,000–14,000 |

The production tree therefore remains 15,660 lines above the top of the
directional range, and its contraction is smaller than planned. The test tree
is 3,821 lines below the bottom of its range because issues #214 and #215
deleted implementation-coupled solver/compiler suites and retained a smaller
public-workflow corpus. Neither deviation proves a semantic or performance
failure, but neither can be used as evidence of successful contraction.

The named implementation estimates also did not materialize:

- `compiler.py` contracted from 12,391 to 10,899 lines (1,492 lines), rather
  than 4,000–6,000. Including `program.py` and `canonical_semantics.py`, the
  compiler family contracted from 16,362 to 13,049 lines (3,313 lines).
- `compiler.py`, `program.py`, `canonical_semantics.py`, `solver.py`,
  `pipeline.py`, and `_shared_core/**` total 23,929 lines, not the projected
  4,500–6,000-line unified solver. The retained tree converged call paths but
  did not achieve the planned physical source-size deepening.
- `profile_supervisor.py` is 1,900 lines; with `profile_protocol.py` and
  `profile_worker.py`, the supervised process boundary is 2,263 lines, not
  roughly 350–500. Issues #223–#225 retained versioned framing, bounded stream
  capture, sampled resources, process-group/session cleanup, interrupt/timeout
  handling, late-descendant discovery, and human progress rendering in this
  larger implementation.

These deviations require reviewer acknowledgement. The PRD explicitly makes
the ranges directional rather than acceptance metrics, so this audit does not
authorize source deletion that could obscure semantics or weaken supervision.

## Fast Sandcastle validation

After `uv sync`, the following passed, one H-Group pytest file per process and
with no JAX-marked tests:

- 15 selected `test_profile.py` command/protocol/supervision nodes;
- all 13 `test_workflow_adapters.py` nodes;
- three non-JAX `test_physical_csp_oracle.py` literal-oracle nodes;
- all 13 `test_capacity_proofs.py` nodes; and
- nine adjacent configuration, installed-help, raw-proxy, no-HSM-live, and
  Willflame nodes.

`uv run python -m compileall -q src tests` and `git diff --check` are the final
syntax and patch-integrity checks for this audit commit.

## Durable-host handoff

The host must use the immutable corpus and procedure in
`h-group-performance-baseline.md`, retaining the full environment coordinates,
one synchronized warm-up, five synchronized literal samples, median/range,
compile time, warm training and profiler latency, XLA output/temporary/alias
bytes, recursively counted host-result bytes, device dispatches, and highest
observed sampled process-tree RSS at 0.1 seconds. It must first capture the
missing pre-shared-engine baseline at commit
`e0e6613f7f9d752cf97c9e19e586569dd7f1dbba`; without that capture, a ratio to
the 1.0 non-regression budget cannot be calculated.

The same host run must establish:

1. installed Boundary-zero and representative nonempty-preset success for
   every player count, including an additional nonempty four-player coordinate;
2. every-authority-legal-action selected/profiler parity on the semantic-anchor
   coordinates, legal-only presentation, Follow-only, Violation-only, and
   neither;
3. observer privacy/equivalence, chronology, counterfactual clue, duplicate
   correlation/precedence, exact physical oracle, capacity, and deterministic
   witness gates;
4. multi-game `jit`, outer `vmap`, `scan`, terminal archive replacement, and
   lane independence; and
5. exactly one replay and one catalogue dispatch per warm profiler run, zero
   convention evaluation during traversal, and separately reported historical
   lowering/search/world/semantic work.

Semantic/parity/oracle failures return to the owning shared-engine issues
#195–#220; installed replay/catalogue failures return to #208; selected-action
training failures return to #209; evaluation/live/Willflame failures return to
#193–#194; report/protocol/supervision failures return to #223–#225. Resource
non-regression failures return to the optimization issue that introduced the
regression. This audit makes none of those catchall fixes.
