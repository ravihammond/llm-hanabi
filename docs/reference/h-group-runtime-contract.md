# H-Group runtime contract

The canonical H-Group Semantic Model (HSM) has one engine, two semantic
operations, three workflows, and two external interfaces.

The semantic operations are:

1. `evaluate_selected_action`, shared by selected-action training and Selected
   Rollout Timing; and
2. `evaluate_profiled_catalogue`, used only by Boundary Catalogue Inspection.

The workflows are selected-action training, Boundary Catalogue Inspection, and
Selected Rollout Timing. The external interfaces are the training package and
the installed `hsm-profiler` process. No generic evaluation mode, shared rich
result union, or diagnostic API adds an operation, workflow, or interface.
`legacy-h-group-flat` is a separate reproduction-only verifier and never a
fallback for HSM failure.

ADR
[0024](../adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md)
governs this contract.

## Shared semantic engine

The three workflows are thin consumers of one private in-process engine. They
use the same implementation of:

- Canonical Transition normalization and HSM Archive State reduction;
- observer-relative replay and boundary preparation;
- `ActionLocalPlan` compilation;
- exact physical CSP solving and feasible-world enumeration;
- Level-1 H-Group rule evaluation and hierarchy-resolved license reduction;
  and
- archive transition reduction.

Historical accepted actions and current candidate actions lower through the
same canonical rule and condition representation. There is one compiler, one
physical solver, one feasible-world enumerator, one semantic rule
implementation, one license reducer, and one archive reducer. No workflow may
carry a parallel implementation or rerun semantics to produce detail.

`ActionLocalPlan`, boundary preparations, worker messages, internal tensors, collectors,
rule tables, solver modules, report-model types, and telemetry transport are
private implementation details. They are not package exports or library
extension points. The engine has no configurable compiler, solver, rule,
collector, or workflow-adapter plugin interface.

All semantic calculation is observer-relative. Rules consume an Observer
Replay Projection containing only Observer-Legal Evidence. Still-hidden
Physical Card Identity cannot affect a plan or result. Stable Card IDs remain
opaque identities across hand compaction and zones, and Candidate Identity
Masks remain exact sets rather than probabilities.

Follow and Violation are hierarchy-resolved Booleans. Exactly these pairs are
valid:

| Follow | Violation | Meaning |
| --- | --- | --- |
| true | false | the action follows the resolved H-Group hierarchy |
| false | true | the action violates the resolved H-Group hierarchy |
| false | false | neither result is established |

Both true is impossible. Empty feasibility is handled before universal or
existential reduction and cannot become Follow by vacuous truth.

## Semantic operations

`evaluate_selected_action` accepts one authority-legal selected action at its
pre-transition Replay Boundary and returns only `FollowViolation`. It owns no
catalogue, beliefs, explanation, search, resource, timing, or report contract.
Training and Selected Rollout Timing call this exact operation; neither wraps a
second semantic implementation.

`evaluate_profiled_catalogue` evaluates every authority-legal action at one
unchanged Replay Boundary. It returns the command-private evidence from which
Boundary Catalogue Inspection builds its legal-action catalogue, HSM Card
Beliefs, explanations, search detail, and rich report. No other workflow calls
or publishes this operation.

## Private capacity and schema proofs

Runtime execution selects one private action-local numeric shape from player
count. The two concrete projection owners use the same compiler row minima;
their compile-time collector and output shapes differ. Runtime code does not
generate, hash, validate, or carry a diagnostic capacity artifact. Tests cover
every topology and both concrete owners without making private allocator rows
or buffer layout a behavioral contract.
The same bounds cover the static default-off MCVP option because it changes
rule truth, not any emission domain or retained schema axis.

Topology follows standard Hanabi geometry: hand size is five for two or three
players and four for four or five; action count is
`2 * hand_size + 10 * (players - 1) + 1`, including NOOP. The reviewed reachable
transition maxima are 89, 80, 79, and 72 for two through five players, and each
archive has one additional Replay Boundary for Boundary zero. The shared
archive's 89 transition rows are therefore the elementwise maximum. Its 50-card
registry is the physical deck bound; Play Connections and obligations each
have at most one owner row per Stable Card ID, so each is bounded by 50.

`PreparedReplayBoundary` reuses the archive's fixed five-slot and 25-identity axes.
Each action slice in `ActionLocalPlan` retains only emitted decisions, guards,
knowledge frames, identity restrictions, cardinalities, relationships, licenses,
sources, provenance, outputs, and physical/formula predicates. The former exact
Knowledge Query and Evidence Availability tables had no emitter and are absent.
Feasible physical worlds are folded exactly into classification and belief
support; no feasible-world table or diagnosis table is retained.

Compiler rows are sums of reviewed emission-loop products. Solver bounds then
follow mechanically: Decision domains equal Decision rows; DFS frames and trail
checkpoints are Decision rows plus one; propagation slots and mutable cells are
the sums of propagated table rows times each propagator's reviewed incidence;
GCC storage is 50 cards, 25 identities, and 1,250 card-identity edges. Formula
edges are twice formula rows, provenance edges are four times provenance rows,
and continuation frames are DFS frames plus Play Connections. Exact action-local search uses one fixed-shape sequential DFS
continuation; zero-capacity caches fall back to exact uncached computation.

The former catalogue-wide profiler compiler allocation and its byte estimates
are obsolete. The profiler now reuses the action-local proof minima for each
independently solved legal candidate and retains only its bounded
profiler-owned collector. Both owners retain zero diagnoses, diagnostic guards,
consensus rows, and diagnostic payload rows. Profiler work counters use
saturating `int32` addition and explicit overflow flags. Counter saturation and
bounded optional search-choice presentation never gate feasibility, beliefs,
explanations, catalogue membership, or Follow/Violation classification.

## Selected-action training

The selected-action training adapter is the first durable caller seam.
Training classifies exactly one Canonical Action ID that Game Authority has
already established as legal. Its static action width is one. The public
`FollowViolation` training result contains only Boolean `follows` and
`violates` values; these are the Action-Time Classification Record used by the
learning consumer before the accepted Canonical Transition is appended.

The selected action, archive chronology, and compiled topology shapes are
trusted internal inputs. The hot training core does not revalidate them or
construct an alternate failure result. It contains no:

- legal-action catalogue or all-action intermediate;
- rule masks, beliefs, explanations, search detail, counters, or timings;
- profiler collector, callback, sidecar, or report state;
- Diagnostic Snapshot, HSM Diagnosis, HSM Consensus Projection, rich failure,
  unsatisfiable-core, or diagnostic-capacity payload; or
- runtime mode that can enable any of those values.

Training may stop feasible-world enumeration early only after the final
Follow/Violation pair is mathematically determined. That continuation choice
must not change accepted worlds, rule meaning, or parity with exhaustive
profiler calculation.

The training wrapper publishes the two values for the acting lane without
changing authority actions, legal masks, rewards, or successful transitions.
Reward shaping, constraint cost, and learning remain caller-owned. Game lanes
have independent archive and classification state; no batch-wide validity gate
may suppress a contract-valid lane.

## Profiler process ownership

`uv run hsm-profiler` is the profiler process interface. The supported caller
seam is the installed command plus its workload-specific versioned structured
output, not an in-process profiler library result. The process owns both
profiler workflows, their closed configuration union, workers, supervision,
progress, output, resource sampling, and cleanup.

## Boundary Catalogue Inspection

Catalogue, HSM Card Belief, explanation, search, and rich report contracts in
this document belong only to Boundary Catalogue Inspection.

### Replay and read-only boundary inspection

An HSM Profiler Run is identified by its game coordinates, observer, and
explicit preset action history. It supports standard two-to-five-player
Hanabi:

| Players | Hand size | Actions including NOOP | Greatest Replay Boundary |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 89 |
| 3 | 5 | 31 | 80 |
| 4 | 4 | 39 | 79 |
| 5 | 4 | 49 | 72 |

Preset traversal normalizes and appends accepted transitions through the same
archive reducer used by training, but performs no convention evaluation. It
retains only the final authority/archive state and compact traversal status,
not per-transition telemetry. An empty preset reaches Replay Boundary zero.

After traversal, the profiler performs one read-only inspection of the
resulting Replay Boundary. The inspected authority state and archive do not
advance. Candidate actions are hypothetical: none is applied to authority or
recorded as a Canonical Transition.

The profiler accepts no selected action and makes no policy proposal. It does
not load a checkpoint, sample an unplayed policy action, or publish
`CHOSEN ACTION`/`POLICY WOULD CHOOSE` output.

### Legal-action catalogue

Boundary preparation reconstructs grounded/public history, observer-relative
knowledge, accepted meanings, source dependencies, and Mistaken Action
retraction once for the inspection coordinate. The profiler then evaluates
every authority-legal Canonical Action ID exactly once through the shared
action-local compiler, solver, world enumerator, rules, and license reducer.

Each candidate action is solved independently. The calculation never forms a
Cartesian product across mutually exclusive candidate-action worlds. It may
map or tile actions inside one catalogue executable, but it does not create a
per-action host dispatch or another public mode.

The presented catalogue contains only authority-legal actions, in canonical
actor-relative order, and retains each Canonical Action ID. Authority-illegal
actions and padding/sentinel entries are omitted rather than labelled. Action
headers own the hierarchy-resolved Follow and Violation result; a neither
result receives no invented third classification.

### Beliefs, explanations, and physical display

Profiler detail is derived from the same completed action solves as the
authoritative classifications. A second semantic evaluation for beliefs,
explanations, search evidence, or failure detail is forbidden.

HSM Card Beliefs compactly present exact Candidate Identity Masks and surviving
convention reasons for current cards. They preserve observer perspective and
cross-card uncertainty without treating identities as independent
probabilities. Card coordinates use zero-based HSM Hand Slots: slot zero is the
oldest/rightmost card and increasing slots move toward the newest/leftmost
card.

Compact action explanations may include rule evidence, Play Connections,
Prompt/Finesse obligations, Good Touch, Save Principle, and urgent protection
when relevant. Their exact rows, colors, host model, and internal identifiers
are presentation details, not engine interfaces.

A Physical Truth Overlay may add authority-known card identities to the host
report only after the observer-relative result is synchronized. It is display
data and never enters boundary preparation, solving, beliefs, explanations, or
classification.

### Telemetry and supervision

Boundary Catalogue Inspection owns its HSM Profile Telemetry: exact calculation-work
counters, derived rates, synchronized phase timings, search detail, resource
measurements, and optimization diagnostics. Device-side collection is
fixed-shape and bounded for its compiled topology. The public contract is the
versioned command report, not a fixed public tensor or Python DTO.

Default output remains compact. `--show-search-choices` may request explicitly
bounded decisions or witnesses. Capacity or counter saturation is reported
honestly; no unbounded search-event stream is supported. Measurements and
explanations come from the same solve, and profiler detail never appears in a
training carry or result.

Timing separates initialization, replay, catalogue dispatch/synchronization,
host projection, rendering, and whole-command time. Asynchronous work is
synchronized before its duration or result is reported. One synchronized host
snapshot drives structured and human output; presentation must not repeatedly
transfer semantic state from the device.

The command runs under a parent-owned subprocess supervisor with:

- one monotonic whole-command deadline;
- sampled process-tree RSS at the configured cadence, labelled as sampled RSS
  rather than a hard proof against unsampled peaks;
- bounded stdout, stderr, and terminal structured output;
- process-group isolation; and
- unconditional termination, cleanup, and reaping on success, failure,
  timeout, or interruption.

Terminal animation and resource sampling have independent schedules. Worker
framing, progress messages, envelopes, report classes, and cleanup mechanics
remain private. Malformed input, worker failure, timeout, or malformed terminal
framing produces a nonzero process exit. A failed inspection publishes no partial HSM
Card Beliefs or action classifications as valid output.

## Selected Rollout Timing

Selected Rollout Timing is the profiler workload for complete finite games
from the versioned Preset Game Corpus. It direct-resets consecutive Game Seeds,
executes the requested fixed-width batch to each lane's terminal state, and
uses `evaluate_selected_action` once for every active lane at each Timed Turn.
The accepted terminal action is classified and appended to Game Authority and
`CanonicalReplay` before its lane freezes; lanes do not reset.

Ordered callbacks bracket the concurrent selected-action semantic operation.
Their fixed-capacity collector records one exact host-observed duration per
Timed Turn, not per-game attribution. Compilation is excluded, authority
advancement remains outside the interval, completed lanes remain frozen, and
the full result plus ordered effects synchronize before validation or report
construction.

The workload owns timing progress, timing-specific HSM Profile Telemetry,
terminal validation, a separate versioned success/failure result, and compact
human output. It owns no catalogue, HSM Card Beliefs, explanations, or search detail.
It does not load a model or select an action. Failures are atomic and publish no
partial Timed Turns, aggregates, or game-completion array as successful data.

The installed profiler process retains deadline, bounded transport and output,
process-tree resource sampling, process isolation, failure precedence, and
unconditional cleanup for this workload. These responsibilities do not enter
the canonical engine or the training package interface.

## Removed and unsupported pathways

The [integration-boundary inventory](h-group-integration-boundaries.md)
characterizes the pre-disconnection production routes and assigns their
removal to issues #193 and #194.

The following are removed rather than deprecated or hidden behind modes:

- full-diagnostic evaluation and materialized HSM Diagnoses;
- Diagnostic Snapshots, HSM Consensus Projection, and a generic HSM Result
  union;
- evaluation sidecars and selected-action performance telemetry;
- selected-action profiling and training-triggered evaluation workloads;
- optional profiler policy proposals;
- synthetic HSM comparison workflows;
- a generic mode-driven evaluator or compatibility facade; and
- Hanabi.live HSM debug calculation, workers, caches, and transports.

Folder, self-play, cross-play, proxy, and replay evaluation of an HSM-trained
policy use Game Authority and policy execution without constructing or running
HSM. They are not H-Group pathways.

Normal Hanabi.live sessions without HSM debug continue to import, start, and
run without diagnostic dependencies. HSM live debug is deliberately
unavailable in this phase. The real external Willflame Bot and its H-Group
behavior remain supported; it is distinct from removed synthetic comparison
code.

## Failures and exactness

Training carries no rich per-lane HSM failure object. Unexpected device/runtime
failures remain ordinary failures and cannot publish a neutral substitute,
stale cache, partial classification, reward, cost, or transition.

The profiler may report a small structured phase/category plus available
same-run work and privacy-safe contradiction evidence. HSM Evaluation Failure,
HSM Unsatisfiable Core, and HSM Invariant Failure are not public core DTOs or
separately callable diagnostic seams.

Removing diagnostic materialization and post-hoc validators does not relax
correctness. Physical copy/cardinality feasibility, source chronology,
positive and negative literal clue evidence, observer privacy, exact witness
search, feasible-world correlations, Prompt/Finesse geometry, Good Touch, Save
Principle, Mistaken Action retraction, and hierarchy resolution remain in the
shared engine. Exact CSP solving retains exponential worst cases; the contract
promises neither approximation nor polynomial time.

## Performance acceptance

Performance changes are compared on the [fixed corpus and measurement
contract](h-group-performance-baseline.md) established by issue #187. That
baseline records compilation time, synchronized warm latency, XLA
output/temporary/alias bytes, host-result bytes, replay dispatch count, sampled
process-tree RSS, hardware/software coordinates, and repeated-run ranges.
Semantic parity is required before an optimization claim. Source-line
reduction is directional evidence, not an acceptance metric.

The obsolete full-diagnostic memory shape has no successor. Profiler detail may
scale only with legal actions, cards or semantic cells, identities, compact
reason/counter data, and explicitly bounded choices or witnesses. Training has
no legal-action multiplier or profiler-state multiplier.
