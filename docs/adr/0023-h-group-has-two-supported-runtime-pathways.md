---
status: accepted
supersedes:
  - 0013
  - 0015
  - 0016
  - 0017
amends:
  - 0018
  - 0019
  - 0020
  - 0021
  - 0022
---

# H-Group Has Two Supported Runtime Pathways

The canonical H-Group Semantic Model supports exactly two runtime pathways:

1. selected-action training classifies one action that Game Authority has
   already established as legal and returns only hierarchy-resolved Follow and
   Violation Booleans; and
2. the installed `hsm-profiler` command inspects an unchanged Replay Boundary,
   evaluates every authority-legal action, and owns all rich explanations,
   HSM Card Beliefs, search detail, timings, resource measurements, and
   optimization telemetry.

Both pathways use one implementation of Canonical Transition normalization,
HSM Archive State reduction, Observer Replay Projection, observer-relative
boundary preparation, action-local `SolverPlan` compilation, physical CSP
solving, feasible-world enumeration, H-Group rule evaluation, license
reduction, and archive reduction. Training and profiling are separate
compile-time projections over that shared engine, not runtime modes of a
generic evaluator.

Training has static action width one. Follow-only, Violation-only, and neither
are valid outcomes; both true is impossible. The training result contains no
beliefs, explanations, rule masks, action catalogue, search counters,
diagnostic capacities, rich failures, or profiling state. Its selected action,
archive chronology, and topology shape are trusted authority/internal inputs.

The profiler replays its explicit preset history without convention evaluation
and then performs one read-only boundary inspection. It prepares shared history
once and solves authority-legal candidate actions independently, without a
Cartesian product across mutually exclusive actions. Classification and detail
come from the same solves. Physical Truth Overlay is added only for display and
cannot affect observer-relative semantics.

The profiler command and its versioned structured output are the public
process seam. Worker messages, report-model types, tensors, plans, collectors,
solver/rule modules, and telemetry transport are private. The command preserves
fixed-shape bounded same-run telemetry, bounded optional search choices, honest
synchronized timings, sampled process-tree resource measurements, bounded
output capture, process isolation, and unconditional cleanup. It presents only
authority-legal actions, uses zero-based HSM Hand Slots, and presents compact
exact HSM Card Beliefs and explanations without claiming probabilities.

There is no supported full-diagnostic evaluator, diagnostic result, evaluation
sidecar, selected-action profiler, optional policy proposal, synthetic
comparison pathway, generic mode-driven evaluator, or HSM live-debug
calculation. These capabilities are removed, not deprecated behind modes or
compatibility DTOs. Folder, self-play, cross-play, proxy, and replay evaluation
do not execute HSM. Normal Hanabi.live sessions without HSM debug and the real
external Willflame Bot remain supported.

This decision supersedes ADR 0013's full-diagnostic materialization contract;
ADR 0015's selected-action telemetry sidecar; ADR 0016's shared result,
selected-action projection, policy proposal, and fixed public report schema;
and ADR 0017's policy proposal, selected evaluation sidecar, and public
catalogue-result contract. ADRs 0018–0022 remain accepted only as amended:

- ADR 0018 retains supported topologies, shared preparation, and independent
  action-local solving, but not its public fixed-shape operation or internal
  cache/result layout.
- ADR 0019 retains compact observer-relative beliefs, exact Candidate Identity
  Masks, zero-based HSM Hand Slots, and display-only Physical Truth Overlay,
  but not tensor or renderer internals.
- ADR 0020 retains compact same-solve action explanations and authoritative
  hierarchy-resolved headers, but not exact rows, masks, or styling.
- ADR 0021 retains zero-based slots and relevant Play Connection and urgent
  protection explanations, but not presentation or tensor layout.
- ADR 0022 retains legal-action-only presentation and independent legal-action
  solving, but not a required padded complete-action result axis.

The exact Level-1 H-Group meaning, observer privacy, Stable Card IDs, Candidate
Identity Masks, chronology, physical feasibility, and rule hierarchy do not
change. Future performance acceptance is baseline-relative on the fixed corpus
established by issue #187; source-line reduction is directional evidence only.
