# H-Group issue #226 historical two-path acceptance audit

This audit records the architecture accepted at issue #226. ADR 0024
supersedes its workflow-count claims while preserving the two external
interfaces and the accepted regression behavior recorded here. This is
historical acceptance evidence, not current architecture authority.

Issue #226 is the audit-only acceptance ticket for PRD #185. This record does
not add a semantic implementation, compatibility path, private test seam, or
deleted-token scanner. It reconciles the repository at `hgroup-ravi` after
issues #187–#225 and separates evidence available in Sandcastle from evidence
that the durable host must still capture.

## Audit verdict

At issue #226, the inspected source had the intended two workflow entry points: selected-
action training and the installed `hsm-profiler` command. Fast public-seam
checks for command configuration and supervision, archive adapters, independent
physical-oracle literals, capacity proofs, raw proxy evaluation, normal no-HSM
live play, and the real Willflame configuration pass. Manual inspection found
no second package-root evaluator, evaluation sidecar, synthetic Willflame
comparison, live-debug calculation route, production fake, or test-module
dependency in the H-Group runtime.

Final baseline-relative acceptance is **not established in Sandcastle**. The
issue #187 baseline explicitly records that no raw timing or resource samples
were captured, and the current Sandcastle review execution contract prohibits
the JAX-marked, known-multi-minute, and performance runs needed to create or
compare those samples. The same restriction leaves the real semantic parity,
JAX composition, and installed-command corpus gates unexecuted here. No
estimate, source shape, or fast substitute below is presented as that missing
evidence.

The missing baseline is also a sequencing failure, not only future evidence:
PRD #185 and issue #187 required it before dependent replacement work began,
but issues #188–#225 closed without that capture. A durable-host run can recover
a before/after comparison from the retained commits, but cannot retroactively
satisfy the required ordering. Issue #187 must record that deviation before
the dependent tickets' baseline-relative acceptance can be reconsidered.

The durable host must therefore complete the validation in [Durable-host
handoff](#durable-host-handoff), and the #187 and #210 deviations must be
resolved, before PRD #185 receives final acceptance. A failed host gate belongs
to the implementation issue named there; issue #226 must not absorb its fix.

## Retained architecture

- `pyproject.toml` installs `hsm-profiler` from
  `obl.obl_train.conventions.h_group.profile:main`; its process command and
  versioned structured report are the rich public seam.
- The H-Group package root exports only `FollowViolation` and `HGroupRuntime`.
  `FollowViolation` has exactly the `follows` and `violates` Boolean leaves.
- As amended by issue #228, the selected and profiler runtime compositions
  enter the same archive, observer preparation, compiler, physical solver,
  world fold, rule, and hierarchy owners. `ArchiveReplay` owns chronology only.
  `_runtime_shapes.RetainedProjection` has exactly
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
- At issue #226, ADR 0023, `CONTEXT.md`, and `h-group-runtime-contract.md` agreed that the two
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
not a third runtime pathway or dynamic selector, but its presence fails issue
#210's explicit requirement to delete generic modes. Issue #210 must be
reopened to remove the orphan; this audit does not apply that catchall fix.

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
| Raw nested evaluation, normal live, Willflame | Raw proxy, no-HSM live, package/configuration, and real Willflame tests passed. Folder/self/cross/render routes were also inspected as raw evaluation callers. | Partial. Full raw cross-play through the real adjacent workflow is mandatory durable-host evidence; return a failure to #193. |
| Versioned complete report and legal-only same-solve presentation | Structured schema, topology parsing, command help, optional bounded search detail, and absence of a policy route passed. | Real semantic report execution required. |
| Protocol and supervision | Fifteen focused tests passed for bounded terminal framing, oversize rejection, malformed framing, crash, timeout, noisy streams, interrupt cleanup, late descendants, and command options. | Pass for fast process seams. |
| Dead code and production test controls | Manual `rg`/call-site review found no H-Group imports from tests, fake implementations, test modes, removed diagnostic/sidecar/comparison names, or package-root compatibility facade. The unused, unexported `SelectedActionMode` declaration is recorded above. | Fail: the orphan violates #210's deletion contract; reopen #210. No scanner or catchall fix was added here. |
| Latency, XLA bytes, host bytes, dispatches, sampled RSS | The checked-in baseline has a protocol and budget but explicitly has no raw samples. | Fail: #187's required pre-replacement capture did not occur. A durable-host capture can recover comparison evidence, but not the required sequencing. |
| Complexity and documentation | The profiler formula and exponential-CSP statement match issue #226. The retained #187 reference instead states training as `CurrentOrArchivePrepare(T) + SharedPrepare(T) + L_selected + N_selected + W_selected R`. | Partial: that training formula does not reproduce issue #226's required `ArchiveUpdate + Shared/CurrentPrepare + L_selected + N_selected + W_selected R`; reopen #187 to reconcile the authorities. |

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

This recovery run does not cure the missed pre-replacement ordering. Issue
#187 must be reopened to record the sequencing deviation and reconcile its
training work formula with issue #226 before recovered comparisons are used to
reconsider dependent-ticket acceptance.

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
   lane independence;
5. exactly one replay and one catalogue dispatch per warm profiler run, zero
   convention evaluation during traversal, and separately reported historical
   lowering/search/world/semantic work; and
6. folder/render/self/cross/proxy evaluation through their real nested raw
   workflows, including real Willflame raw cross-play, without HSM execution.

Failed gates have the following exact owners. This review does not mutate those
issues; the merge/triage phase must reopen the named owner before applying a
fix.

| Failed gate | Owning issue |
| --- | --- |
| Missing pre-replacement baseline or conflicting work formula | #187 |
| Semantic-anchor Follow/Violation, neither, or all-action parity | #188 |
| Independent physical-oracle mismatch | #189 |
| `jit`/`vmap`/`scan`, topology, terminal replacement, or lane independence | #190 |
| Replay traversal or replay-dispatch behavior | #192 |
| Raw evaluation or real Willflame cross-play | #193 |
| Normal no-debug Hanabi.live | #194 |
| Shared-core tracer or convergence | #195 and #207 respectively |
| Shared preparation/privacy/chronology | #196 |
| Physical identity domains or copy multiplicities | #197 |
| Cardinality, matching support, or knowledge-query semantics | #198 |
| Semantic choices, streamed worlds, or witnesses | #199 |
| Action-local `SolverPlan` compilation | #200 |
| Follow/Violation hierarchy reduction | #201 |
| Play, discard, Trash, chop, or dead-suit semantics | #202 |
| Focused clues, Good Touch, Save, or MCVP semantics | #203 |
| Play Connection, Connection Obligation, or Prompt semantics | #204 |
| Finesse, play response, readiness, or effective-gotten semantics | #205 |
| Historical meanings or Mistaken Action fixed point | #206 |
| Installed catalogue dispatch or selected training projection | #208 and #209 respectively |
| Orphaned mode/API surface | #210 |
| Capacity proof | #211 |
| Full diagnostics or materialization residue | #212 |
| Live-debug infrastructure or runtime-manifest residue | #213 |
| Workflow-seam scenario/test migration | #214 |
| Production test control or obsolete-test residue | #215 |
| Trusted-core verification, semantic identity, or residual configuration | #216 |
| Internal action scheduling or catalogue dispatch count | #222 |
| Report, protocol, or supervisor behavior | #223, #224, and #225 respectively |
| Replay, plan, physical-state, propagation, matching, scheduling, report, protocol, or supervisor resource regression | #217, #218, #219, #220, #221, #222, #223, #224, and #225 respectively |

This audit makes none of those catchall fixes.
