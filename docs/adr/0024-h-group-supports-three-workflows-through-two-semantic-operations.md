---
status: superseded
superseded_by: "0025"
supersedes:
  - 0013
  - 0015
  - 0016
  - 0017
  - 0023
amends:
  - 0018
  - 0019
  - 0020
  - 0021
  - 0022
---

# H-Group Supports Three Workflows Through Two Semantic Operations

The durable architecture is:

one canonical HSM engine

two semantic operations

three workflows

two external interfaces

The engine owns Canonical Transition normalization, HSM Archive State
reduction, Observer Replay Projection and boundary preparation,
`ActionLocalPlan` compilation, exact physical solving, feasible-world
enumeration, H-Group rule evaluation, hierarchy reduction, and archive
reduction. These capabilities have one implementation. A workflow may select
a projection or retain private evidence, but it may not fork or rerun semantic
meaning.

## Semantic operations

`evaluate_selected_action`

Classifies one action already established as authority-legal at its
pre-transition Replay Boundary. It returns only `FollowViolation`. Both
selected-action training and Selected Rollout Timing use this operation.

`evaluate_profiled_catalogue`

Independently classifies every authority-legal action at one unchanged Replay
Boundary. Only Boundary Catalogue Inspection uses this operation. Its
command-private projection may retain the complete legal-action catalogue,
HSM Card Beliefs, explanations, search detail, work evidence, and the rich
report needed to present them from the same solve.

There is no generic evaluator, shared rich HSM Result, workflow discriminator
inside the engine, or third semantic operation.

## Workflows

selected-action training

The training workflow receives one authority-legal selected action, classifies
it before transition, advances Game Authority and `CanonicalReplay`, records a
terminal action, and only then performs its existing training-only Archive
Generation replacement. Its Action-Time Classification Record remains only
Follow and Violation; it gains no profiler lifecycle, telemetry, or report.

Boundary Catalogue Inspection

This profiler workflow replays an explicit preset prefix without convention
evaluation, stops at an unchanged Replay Boundary, and calls
`evaluate_profiled_catalogue`. It alone owns catalogue, HSM Card Belief,
explanation, search, rich failure, resource, and rich report contracts.

Selected Rollout Timing

This profiler workflow executes finite games from the Preset Game Corpus. At
each Timed Turn it calls `evaluate_selected_action` for active lanes before the
accepted Game Authority and `CanonicalReplay` transition. It records terminal
actions before lanes freeze and owns timing-specific progress, measurements,
terminal validation, and its separate structured result. It owns no catalogue,
HSM Card Beliefs, explanations, or search detail.

`CanonicalReplay` is shared by all three workflows; it is archive machinery,
not a semantic operation or external interface.

## External interfaces

training package interface

The package interface exposes `HGroupRuntime` and `FollowViolation` to the
training integration. Internal plans, solvers, collectors, profiler reports,
and workflow configuration do not become package interfaces.

installed `hsm-profiler` process interface

The installed command, its arguments, exit status, human output, and
workload-specific versioned structured results are one process interface. The
process owns both profiler workflows, supervision, workers, progress,
resources, and unconditional cleanup. Adding Selected Rollout Timing does not
create a third external interface or transfer process ownership into the
engine.

## Consequences

The workflow count and interface count describe different boundaries. The
training workflow alone uses the training package interface. Boundary
Catalogue Inspection and Selected Rollout Timing share the installed process
interface while retaining separate configurations, execution owners, result
schemas, and semantic operations.

ADRs 0013, 0015, 0016, and 0017 remain historical records of removed
diagnostic, sidecar, proposal, and public-result designs. ADR 0023 remains the
historical two-workflow migration decision. This decision supersedes all five.

ADRs 0018 through 0022 remain accepted only for Boundary Catalogue Inspection
as amended here. They do not define selected-action training or Selected
Rollout Timing contracts.
