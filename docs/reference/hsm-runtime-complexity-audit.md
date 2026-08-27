# H-Group Semantic Model Runtime Complexity Audit

## Abstract

This report statically audits the current working-tree implementation of the
H-Group Semantic Model (HSM) selected-action path at commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. It explains the complete algorithm,
JAX composition, fixed shapes, retained state, recomputation, and scalar-work
complexity behind a performance symptom that is wholly unsuitable for serious
ML/RL training: in the supplied CPU five-player profiler output, 53 HSM-off
instrumentation-floor brackets average 69.152 microseconds, while the only
completed HSM-on bracket—Turn 0—takes 10.923 seconds. Turn 1 delivers no
completion event before the command-wide 300-second timeout and therefore has
no authoritative exact duration.

HSM is a bounded exact convention-proof engine within represented
proof-derived capacities. For every selected action it reconstructs
observer-legal replay, allocates all 17 semantic plan tables and populates
applicable rows in stages, performs exactly `B+1` chronological Knowledge Frame solves,
recompiles accepted historical meanings through a fixed `H`-slot scan, builds
the Source graph twice, resolves nonliteral Source retractions through zero to
`B+1` Mistaken Action passes, compiles the current action, and runs one final
exact solve. Only the archive survives as HSM lane state; prepared projections,
plans, graphs, fixed-point state, solver continuations, and Knowledge answers
are rebuilt. The selected Knowledge cache has zero rows, and the two-Boolean
public result does not expose several internally computed capacity statuses.

One exact solve scans the full Action License and plan dependency tables, sorts
the complete Decision table, depth-first searches relevant Decision domains,
partitions referenced identities into predicate-equivalent Semantic Cells, and
checks constrained cells with an MRV physical-witness search. Every witness
identity attempt can rerun Cardinality propagation and the `O(C⁴)` complete
copy-assignment feasibility matcher, without its support closure. Separately,
a full Knowledge solve computes exact copy support using that complete matching
plus alternating reachability, for `O(C⁴+C³+C²*I)` scalar work. The full current
support path is therefore not merely `O(C³)` and is not the subset-DP retained
implementation claimed by a stale reference. Historical exact-solve invocations satisfy
`n_hist <= B*p(B) <= B(B+1)`, while the deepest loose risk multiplies historical
solves, Decision assignments, Semantic Cell combinations, witness attempts,
and propagation/matching work.

Turn 0 is the strongest measured constraint: `B=0`, so it has no valid
accepted historical compiler body, no Mistaken Action pass, and no historical
exact solve. Its severe latency must lie somewhere in the remaining logical
composition—fixed observer/plan/history-shaped work, current Knowledge and
Source processing, current exact search, or profiler callback/backend effects—but
the supplied timing does not attribute it. The incomplete Turn 1 does not prove
that elapsed time grows exponentially with turn number.

The profiler lowers once, compiles once, invokes once, and executes every turn
inside that invocation's compiled `jax.lax.while_loop`; there is no source-level
per-turn compilation. Its CPU, five-player, ordered-callback makespan is not
numerically equivalent to checked-in two-player production, which maps 1,024
environment lanes per device inside 128-step and 1,003-update scans and device
`pmap`, with no profiler per-action callbacks. Strict asymptotic complexity is
technically `O(1)` for each fixed topology, but that hides large finite
capacities and combinatorial products; this report therefore derives a
variable-capacity scalar-work model while explicitly refusing to equate it
with XLA wall time or physical memory.

The implementation already uses dependency closure, minimum-domain-first
ordering, Semantic Cell equivalence, MRV branching, monotone fixed points, and
augmenting-path matching, so “the solver is simply naive” is inaccurate. The
source nevertheless establishes large fixed work, pervasive cross-turn
recomputation, repeated historical proof, and nested exact-search risk. Without
internal work/timing evidence, synchronized warm same-coordinate samples,
callback-free comparison, executable buffer analysis, or production
throughput, this audit does not identify the dominant measured stage and makes
no optimization or redesign proposal.

## 1. Introduction

The H-Group Semantic Model (HSM) is intended to classify the one action
selected by a Hanabi policy as following or violating the convention hierarchy.
For large-scale JAX ML/RL training, that classification ultimately needs to run
in real time: below one second per selected action, preferably 0.1–0.5 seconds,
while composing across many parallel environments. The supplied CPU profiler
output is nowhere near that requirement. Across 53 HSM-off
instrumentation-floor brackets, turns average about 69 microseconds; the only
completed HSM-enabled turn takes 10.923 seconds, and the next turn does not
deliver a completion event before the whole command reaches its 300-second
limit.

This report is a static, source-grounded explanation of the current runtime
problem. It is written for an expert agent arriving without prior repository
context and answers four diagnostic questions:

1. What does one current selected-action evaluation actually do?
2. Which operations are fixed-capacity, repeated with history, or nested inside
   exact search?
3. What scalar-work bounds follow from the literal implementation?
4. What do the existing timings prove, and what remains unmeasured?

It does **not** propose an optimization, redesign, approximation, alternative
solver, implementation plan, or performance experiment. Its purpose is to
prevent later work from starting with an inaccurate mental model—for example,
that every turn recompiles, that Turn 1 has an exact 220-second duration, that
Turn 0 is slow because of historical replay, or that the entire solver is a
naive brute-force implementation.

### 1.1 Audited operation and workflow boundary

ADR-0024 defines three supported H-Group workflows through two semantic
operations. This report studies the narrow operation shared by selected-action
training and Selected Rollout Timing:

```text
evaluate_selected_action(HGroupLaneState, selected_action_id, ...)
    -> FollowViolation(follows, violates)
```

It does not analyze Boundary Catalogue Inspection as though its all-legal-action
evidence catalogue were the selected training path. Both selected workflows do
share canonical replay preparation and the exact semantic engine, but they
surround it differently: the profiler is CPU-only, five-player,
callback-instrumented, and at most ten games wide; checked-in production is
two-player and places the operation inside a 1,024-environment `vmap`, nested
`scan`s, and device `pmap` without profiler per-action timing callbacks.

The current working tree at commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981` is authoritative. The exact branch,
status, ADR authority, and stale-document handling are recorded in §2. No
runtime was executed for this report; the only timings discussed are the
supplied command output and explicitly labeled historical records.

### 1.2 Central source finding

The current HSM is best understood as a bounded exact convention-proof engine.
For every selected action it reconstructs observer-legal replay, allocates all
17 plan tables and populates applicable rows in stages, re-solves chronological
Knowledge Frames, recompiles accepted historical meanings, may repeatedly
re-prove old actions while disabling nonliteral Sources dependent on proved
Mistaken Actions, then exact-solves the selected action across relevant
Decision assignments, Semantic Cell combinations, and physically feasible
witnesses.

That exactness is within the represented proof-derived capacities. The narrow
two-Boolean result does not surface every internally computed capacity status,
so the supplied output cannot independently certify those status values. §4
and §7 record the precise qualification.

Most of that derived semantic state is call-local. `HGroupLaneState` carries
the archive across turns, but not the prepared projection, plan, Source graph,
fixed-point result, solver continuation, or Knowledge answers. The selected
runtime's Knowledge cache has zero rows. Fixed table axes remain large even
when logical history is short, and the expensive historical/current proof
spine can nest several finite combinatorial dimensions.

That structure explains why catastrophic runtime is plausible; it does not
identify a measured dominant term. Turn 0 is especially informative: with
`B=0`, it has no valid accepted historical compiler body, no Mistaken Action
pass, and no historical exact solve. Its 10.923-second bracket therefore proves
that severe latency already exists in the no-history composition, which still
contains fixed preparation, current compilation/search, and instrumentation.

### 1.3 How to read the report

- §2 fixes repository provenance and evidence authority.
- §3 interprets every supplied progress phase and Timed Turn.
- §4 gives the everyday-English model and terminology.
- §5 defines the scalar-work symbols and explains why strict fixed-topology
  `O(1)` is mathematically true but operationally misleading.
- §6 traces profiler, semantic, replay, and production call paths.
- §7 gives complete source-referenced pseudocode with inline complexity
  comments.
- §8 derives local stage costs; §9 composes their nested multipliers.
- §10 records topology capacities, representative shapes, and logical byte
  payloads without pretending they are physical XLA peaks.
- §11 records what is recomputed and what survives across turns.
- §12 separates profiler latency from production batching and throughput.
- §13 strictly separates established facts, measurements, theoretical
  ceilings, runtime hypotheses, missing evidence, and stale references.
- §14 is the implementation source map; §15 states the bounded conclusion.

Throughout, “Big-O” means a scalar-work model that allows retained capacities
to vary. It is not a claim about JAX/XLA wall time. Exact invocation counts,
loose worst-case ceilings, supplied measurements, plausible mechanisms, and
unknown backend behavior are labeled separately.

## 2. Audit scope and source provenance

### 2.1 Repository snapshot

This report is a static audit of the repository state below.

| Coordinate | Audited value |
| --- | --- |
| Audit date | 2026-08-25 |
| Branch | `hgroup-ravi` |
| Commit | `b8cc6b2d1081167dc1232bfc49f4b9442cd52981` (`Control-gate selected rollout timing`) |
| Working-tree authority | Current working tree |
| Pre-authoring working-tree status | Clean: `git status --porcelain=v1` produced no entries |
| Relationship to HEAD | At audit start, the implementation being described was exactly HEAD |
| Intentional audit change | This report is the only file created by the audit |

The line references in this report name repository-relative paths and the line
numbers in that snapshot. They may drift after later source edits. No
production code, test, configuration, generated artifact, or other reference
document was changed to produce this audit.

### 2.2 Authorities and terminology

The audit uses the domain vocabulary in `CONTEXT.md`, especially H-Group
Semantic Model (HSM), HSM Archive State, Replay Boundary, Observer Replay
Projection, Action License, Source, Mistaken Action, Knowledge Frame, and
Selected Rollout Timing. The repository-wide working rules are in `AGENTS.md`,
and `docs/agents/domain.md` identifies `src/obl/obl_train` as the relevant
project source root.

ADR-0024 is the current architectural authority. It establishes one canonical
HSM engine, two semantic operations, and three workflows. Both selected-action
training and Selected Rollout Timing call `evaluate_selected_action`, which
returns only `FollowViolation`; Boundary Catalogue Inspection alone calls
`evaluate_profiled_catalogue` and owns rich catalogue evidence. `CanonicalReplay`
is shared archive machinery rather than another semantic operation. Source:
`docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md`,
sections “Semantic operations,” “Workflows,” and “External interfaces.”

The following related decisions were read to delimit the supported workflow:

- ADR-0001 and ADR-0002 establish workflow-specific Game Authority and
  JAXMARL ownership of Seeded Initial Layouts.
- ADR-0018 remains accepted for Boundary Catalogue Inspection only, as amended
  by ADR-0024. It is not the selected-action contract.
- ADR-0015, ADR-0017, and ADR-0023 are explicitly superseded by ADR-0024. Their
  former selected-action sidecar, older profiler result, and two-pathway
  descriptions are historical, not current implementation authority.

### 2.3 Evidence method and limits

Every implementation statement in the completed report is intended to be
traceable to current source. Existing reference documents and ADRs establish
contracts and terminology, but current source is authoritative for current
control flow, array shapes, and solver mechanics. Older documentation is not
used as a substitute for inspecting the implementation.

This is a source audit. No tests, profiler commands, benchmarks, Python
programs, or JAX executions were run while authoring it. Consequently, source
inspection can establish control flow, static shapes, logical invocation
counts, and theoretical bounds, but it cannot by itself establish which
operations XLA physically materializes, which operations dominate elapsed
time, or how the implementation behaves on an unmeasured accelerator.

## 3. Performance symptom and measurement scope

The supplied command output establishes a severe performance symptom in the
CPU Selected Rollout Timing workflow. It does not, by itself, identify which
solver stage caused that symptom or establish production-training throughput.

### 3.1 Supplied measurements

Both supplied commands requested one trusted five-player game at Game Seed
zero on the CPU backend. The following values are measurements copied from
that output, not values reproduced during this audit.

| Reported quantity | HSM disabled | HSM enabled |
| --- | ---: | ---: |
| `Starting the game` | 1.566 s | 1.472 s |
| `Preparing the game state` | 1.125 s | 1.095 s |
| `Preparing executable game logic` | 1.112 s | 23.161 s |
| `Compiling the game logic` | 0.764 s | 35.345 s |
| `Executing requested games` | 0.000 s | 0.000 s |
| Completed Turn 0 | 0.000137500 s | 10.923 s |
| Completed later turns | 52, ranging from 0.000058917 to 0.000097583 s | None |
| Completed timed-turn total | 53 turns; 0.003665080 s | One turn only |
| Completed timed-turn arithmetic mean | 0.000069152 s | Not reported |
| Terminal result | 53 actions; score 23; deck exhausted | None |
| Failure | None | Turn 1 was open when the whole command exceeded 300.000 s |

The HSM-disabled completed-turn mean is about 69.152 microseconds, whereas the
only completed HSM-enabled turn is about 10.923 seconds. That is an important
observed contrast, but it is a contrast between two callback-instrumented
measurements: a 53-bracket disabled mean and one completed enabled bracket. The
disabled result is the instrumentation floor defined by
`_classify_hsm_off`; it is not an exact overhead number that can be subtracted
from 10.923 seconds to recover an uninstrumented HSM kernel duration. Sources:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_classify_hsm_on`,
lines 156–173, and `_classify_hsm_off`, lines 176–185;
`src/obl/obl_train/conventions/h_group/profiler/rollout_callbacks.py:bracket_selected_action`,
lines 18–94.

Turn 1 has no authoritative duration. The 300-second deadline starts before
argument parsing and covers startup, worker launch, preparation, lowering,
compilation, execution, and timeout detection. Cleanup begins after the
deadline is detected and can extend terminal wall time. The parent received
Turn 1's start event but no paired completion event or authoritative duration;
the progress layer therefore correctly marks the open row failed. Static
source and the parent output cannot determine whether the worker's stop
callback never entered or was interrupted after sampling its private stop
clock but before publishing the completion frame. Neither “roughly 220
seconds” nor any other exact Turn 1 duration follows from this output. Sources:
`src/obl/obl_train/conventions/h_group/profiler/command.py:main`, lines 122–129;
`src/obl/obl_train/conventions/h_group/profiler/supervision.py:_monitor_worker`,
lines 354–447;
`src/obl/obl_train/conventions/h_group/profiler/progress.py:ProfilerProgress.terminate`,
lines 462–482; and
`src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnCollector`,
lines 64–181;
`src/obl/obl_train/conventions/h_group/profiler/protocol.py:ProtocolWriter.timed_turn_complete`,
lines 195–201.

### 3.2 What the phases measure

The progress rows divide a Python-orchestrated lifecycle; they are not all
exclusive device-kernel timings.

| Cost category | Where it appears in the supplied output | What it includes | What it does not establish |
| --- | --- | --- | --- |
| Startup | `Starting the game` | Time from the parent command's pre-parse clock through parent setup, isolated worker launch/import/configuration, and trusted-game loading, until `PREPARATION` is observed. | HSM semantic execution time. |
| Replay/authority preparation | `Preparing the game state` | History rectangularization, five-player JAXMARL construction, direct resets, initial HSM archives/carry, collector creation, and jitted-callable construction. | A synchronized pure-host interval; eager JAX work can dispatch asynchronously. |
| Lowering | `Preparing executable game logic` | The single `jitted_rollout.lower(initial_tree)` call. | Executable runtime or per-turn recompilation. |
| Explicit compilation | `Compiling the game logic` | The single `lowered.compile()` call. | A cost paid once per turn; every turn is already inside the resulting compiled loop. |
| First-execution lead-in | `Executing requested games` | Between the supervisor's observation of the `EXECUTION` frame sent just before the one executable invocation and its observation of the first Turn start frame. It logically spans initial dispatch, the first loop condition, action lookup, and prevalidation. | Full-game execution or a pure dispatch measurement. Differential protocol, queue, and supervisor-handling latency is also present. The displayed `0.000 s` is rounded and is not proof of zero work. |
| First timed execution | `Turn 0` | Host-clock time between ordered start and stop callbacks around the logical fixed-width selected-action classifier. This is the first timed loop iteration; there is no prior warm-up invocation. | Pure semantic-kernel time, authority advancement, or a production-training lane latency. |
| Later timed execution | Later `Turn X` rows | The same bracket at a later, different archive/history coordinate in the same compiled `lax.while_loop`. | Controlled warm repeats of an unchanged input. History and selected actions differ by turn. |
| Callback/instrumentation effects | Included in every Timed Turn | Start-callback return, callback-gated `lax.cond`, stop-callback arrival, and device/host scheduling required between the worker's two clock samples. | A separately measured callback penalty or proof of physical placement of every pure operation. |
| Semantic-engine work | Logically inside an HSM-enabled Timed Turn | Inactive-input substitution and the fixed-width `vmap` of `evaluate_selected_action`, including preparation, history interpretation, fixed point, and exact solve. | Which internal stage dominated elapsed time; no internal timestamps are present. |
| Authority/replay advancement | Logically downstream of the Timed Turn stop callback | Raw JAXMARL transition, archive append, carry adoption, terminal checks, next action fetch, and next prevalidation. | It is outside the reported host timestamp pair in source/dataflow order and has no separate row after Turn 0 begins. Static source cannot rule out overlap or hoisting of action-independent pure work. |

The phase definitions follow
`src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:execute_compiled_rollout`,
lines 38–102;
`src/obl/obl_train/conventions/h_group/profiler/progress.py:ProfilerProgress.observe`,
lines 421–443;
`src/obl/obl_train/conventions/h_group/profiler/progress.py:ProfilerProgress._observe_lifecycle`,
lines 484–495;
`src/obl/obl_train/conventions/h_group/profiler/supervision.py:_drain_messages`,
lines 149–180;
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_make_rollout`,
lines 286–373; and
`src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnCollector.start`,
lines 85–139, and `TimedTurnCollector.stop`, lines 141–181.

The complete rollout is lowered once, compiled once, and invoked once. All
turns execute inside that invocation's compiled `jax.lax.while_loop`; current
source contains no per-turn lowering or compilation path. The much larger
HSM-enabled lowering and compilation rows are themselves material costs for
this fresh command, but they are separate from the 10.923-second Turn 0 host
interval. There is also no synchronized pre-timing warm-up, so the supplied
output does not contain a clean steady-state sample at an identical selected
action/archive coordinate.

### 3.3 What Turn 0 rules out—and what it does not

At Turn 0, `B = 0`: there are no prior accepted actions. Consequently:

- the historical compiler has no logically valid accepted-action body, although
  the fixed `H`-slot staged scan remains and static source cannot prove that
  batched/masked branch operations are physically eliminated;
- the Mistaken Action loop executes zero passes, `p(0) = 0`;
- there are zero historical exact-solve invocations; and
- the `O(B²*K_h*I)` Early Game history contribution is zero.

The 10.923-second completed Turn 0 therefore cannot be caused by replaying old
actions or repeatedly exact-solving historical roots. It still contains the
fixed-width Observer Replay preparation, full-capacity plan construction,
current chronological Knowledge solve, accepted-Source installation and the
fixed `H`-slot historical scan, two Source-graph constructions, fixed-point
setup/finalization, current-action compilation, the current exact solve, and
profiler callback/scheduling effects. Source establishes that these logical
operations are present; the supplied measurement does not establish which of
them XLA materializes or which accounts for most of the 10.923 seconds.

Turn 1 shows that the next bracket did not complete before the whole-command
deadline, but it does not prove that runtime grows exponentially with turn
number. There is only one completed HSM-enabled turn, no exact Turn 1 duration,
no internal stage timing, and no controlled boundary sweep. The correct
source-grounded statement is therefore narrower: current measured profiler
latency is already unacceptable at `B = 0`, and the first bracket with history
remained unfinished when the command-wide deadline was reached.

## 4. Everyday-English mental model and terminology

> HSM is an exact convention-proof engine. For each selected action, it
> reconstructs what players could have known, rebuilds the convention meaning
> of history, determines whether earlier actions must be treated as mistakes,
> and then tests the current action across every semantically relevant and
> physically feasible surviving explanation.

“Exact” is the important word. HSM is not a small pattern matcher that sees a
clue and looks up one label. It constructs a bounded symbolic model of the
game, asks which convention rules could apply, and proves whether the selected
action follows or violates the rule hierarchy without using hidden information
that the observer could not know.

Here, “exact” means no deliberate approximation inside the represented
proof-derived capacities. The current selected interface returns only two
Booleans and does not surface several capacity statuses that internal source
computes and then drops from the public result: historical/current plan
compilation, final Action License compaction, Mistaken Action resolution, and
Semantic Partition construction. The supplied output contains no evidence of
a capacity overflow, but it also cannot certify those statuses through
`FollowViolation`. Sources:
`src/obl/obl_train/conventions/h_group/solver/solve.py:classify_action_plan`,
lines 719–749;
`src/obl/obl_train/conventions/h_group/projections/selected.py:_classify_action_plan`,
lines 49–96;
`src/obl/obl_train/conventions/h_group/history/interpretation.py:interpret_accepted_actions`,
lines 317–436, and
`compile_current_action_plan`, lines 486–533; and
`src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:compile_selected_semantic_partition`,
lines 320–373.

### 4.1 One selected action, in ordinary language

For one authority-legal selected action, current source logically does this:

1. **Rebuild the observer's view.** It first projects the archive without
   leaking information hidden from the selected outer observer. Within that
   privacy-safe projection, each represented actor row—historical roots plus
   the current target—is prepared from the acting player's perspective at that
   boundary: visible cards, remembered clues, public events, and
   evidence-permitted candidate identities. It prepares a fixed 90-row boundary
   structure even when the actual history is short.
2. **Build the literal rule database.** It allocates the complete fixed-shape
   17-table semantic plan. The initial literal compiler populates Knowledge
   Frames, identity restrictions, identity Decisions, and physical-copy
   Cardinalities. Historical clue-Source installation separately populates the
   Source table. Historical and current convention compilers later populate
   Guards, Focused Interpretations and relationship tables, Action Licenses,
   Provenance, output contributions, and Physical Predicate Sets in the other
   allocated tables. The Predicate Formula table is allocated and consumed by
   generic solver machinery, but current source has no writer for a live row.
3. **Recompute chronological knowledge.** It solves what the current actor can
   know and what each earlier actor could have known when their action was
   taken. With `B` earlier accepted actions, this is exactly `B+1` direct
   Knowledge solves.
4. **Reconstruct the convention meaning of old actions.** It installs clue
   Sources, builds the first Source graph, visits the fixed `H` historical
   slots, and invokes both the clue and play/discard compiler routes for each
   valid old action. Masks decide which produced rule rows are meaningful.
5. **Resolve Mistaken Actions.** If an old action might violate a convention,
   HSM exact-solves the valid historical roots, disables Sources proved to come
   from mistakes, follows their dependencies, and repeats until no additional
   Source is disabled or the proof bound is reached.
6. **Rebuild the current Source view.** It compiles the Source graph a second
   time using the final disabled-Source set, calculates current relationship
   and Early Game facts, and invokes both current-action compiler routes.
7. **Exactly prove the selected action.** It narrows the full Action License
   table to this action, finds its relevant Decisions, orders them, searches
   consistent Decision assignments, groups predicate-equivalent card
   identities into Semantic Cells, solves constrained Knowledge Frames, checks
   for a real deck assignment, and folds every verified case into the final
   Follow and Violation Booleans.
8. **Return only two Booleans.** All the prepared plans, graphs, proof stacks,
   and Knowledge results are call-local. Production keeps the archive for the
   next turn, but none of those semantic intermediates.

This source-level sequence is owned by
`src/obl/obl_train/conventions/h_group/projections/selected.py`, lines 49–149;
`src/obl/obl_train/conventions/h_group/history/interpretation.py`, lines 161–533;
`src/obl/obl_train/conventions/h_group/history/fixed_point.py`, lines 242–469;
and `src/obl/obl_train/conventions/h_group/solver/solve.py`, lines 452–749.
JAX/XLA may fuse, vectorize, or schedule pure
parts differently; “step” here means logical algorithm/dataflow order.

### 4.2 Plain definitions of the main terms

**HSM Archive State.** The durable game diary. It stores the generation,
topology, public boundaries, accepted actions, card births and movements,
remembered identity evidence, literal clue evidence, and repairs. This is the
one HSM value that survives to the next nonterminal production turn.

**Replay Boundary.** A point between transitions: Boundary `b` is the game
state after a prefix of `b` accepted actions. A selected evaluation targets the
pre-action boundary for its chosen action; a terminal boundary need not have a
following action.

**Observer Replay Projection.** The archive rewritten from one player's legal
point of view. Hidden card truth is replaced by candidate domains allowed by
literal/Grounded Observer-Legal Evidence and permitted memory, without adding
convention assumptions. Global card-count/copy feasibility is enforced later
by Knowledge solving.

**Action-local plan.** The fixed-shape symbolic database used to prove one
selected or historical action. “Action-local” does not mean small: the current
constructor returns all 17 plan tables at their topology-derived capacities.

**Action License.** A conditional semantic contribution about an action. A row
can assert or retract a classifier-level Follow/Violation fact when its
required Sources, optional Decision/Guard, direct card conditions, Physical
Predicate Set, and Predicate Formula gates hold. It is not a JAXMARL legality
check and does not grant the authority permission to play an action; authority
legality has already been handled elsewhere.

**Source.** A named fact that can gate convention rows. Literal Sources record
immutable literal history/facts. Convention-derived Sources can depend on an earlier
clue/action; if that origin is later proved mistaken, the fixed point can
disable the valid nonliteral Source so dependent rules no longer count.

**Source graph.** The dependency map that connects historical clue Sources to
chronological, convention, derived-belief, and relationship dependency nodes.
HSM uses it to propagate the consequences of retracting a mistaken Source. The
plan's separate Provenance table participates in exact-solve relevance closure,
not this Source-graph dependency compiler. Current selected evaluation builds
the graph once for historical interpretation and once more after the final
retractions; it is not rebuilt on each fixed-point pass.

**Mistaken Action fixed point.** A bounded “repeat until nothing changes”
process. HSM exact-solves eligible old actions, identifies old roots universally
proved to violate the convention, disables Sources caused by those roots, and
propagates the dependency consequences simultaneously. Newly disabled Sources
can change how another old action is judged, so the process may run again. It
can run zero passes and at most `B+1` passes.

**Knowledge Frame.** A boundary/observer/frame-kind constraint context that
represents a set of possible joint card-identity assignments, not one concrete
world. It starts with candidate identity masks, applies restrictions and
relationship constraints, propagates card-count rules, and enforces the finite
copies in the Hanabi deck. The result says whether any represented assignment
is satisfiable and which card–identity edges have exact support.

**Decision and Decision DFS.** A Decision is a bounded symbolic variable whose
allowed domain can be empty in an inconsistent state, contain one forced value,
or still contain several. HSM
first finds only Decisions relevant to the selected action, sorts the full
Decision table so narrower domains come first, then depth-first searches
consistent assignments. On each choice and backtrack it reconstructs full
Decision-domain and Guard state. A complete consistent assignment reaches
semantic evaluation.

**Guard.** A rule condition controlled by a Decision. Guards turn plan rows on
or off for one candidate Decision assignment.

**Semantic Cell.** For one referenced card, a group of physical identities that
all give the same answers to the selected action's semantic predicates. HSM
can consider that group as one semantic branch instead of separately repeating
identical semantic reasoning for every identity. It then explores combinations
of these cells across referenced cards.

**Physical witness.** One complete assignment of represented Stable Cards to
specific identity values that satisfies all current constraints and admits a
distinct standard-deck copy-slot assignment. The witness DFS chooses the
narrowest ambiguous card, tries an identity, propagates constraints, and tests
copy feasibility. It stops once one complete witness is found for the candidate
Semantic Cell combination.

**Cardinality propagation.** Repeated tightening of minimum/maximum count
rules. In the current literal rows, each physical identity has its standard
deck-copy maximum: once that maximum number of copies is already definite
among the member cards, the identity is removed from other possible members.
Current source scans every logical Cardinality row on each pass and repeats
until domains stop changing, become inconsistent, or reach the fixed pass
ceiling.

**Exact deck-copy matching.** A bipartite matching between represented cards
and the 50 concrete copy slots in a standard Hanabi deck. Duplicate identities
therefore have the correct multiplicity. The current matcher repeatedly finds
augmenting paths to build one complete assignment, then computes alternating
reachability to retain every card–identity edge that can belong to any complete
assignment. A complete support solve has the reviewed scalar bound
`O(C⁴+C³+C²*I)`; it is not the subset-DP matcher described in one stale
reference document.

**Hierarchy fold.** The final reduction. Within one verified interpretation,
any applicable Violation wins and suppresses Follow; otherwise any applicable
Follow produces Follow. Across all verified Decision/Semantic interpretations,
final Follow is an AND—the action must Follow in every retained
interpretation—while final Violation is an OR. If no interpretation is
retained, both returned Booleans are false. Sources:
`src/obl/obl_train/conventions/h_group/solver/hierarchy.py:reduce_hierarchy`,
lines 22–41;
`src/obl/obl_train/conventions/h_group/solver/fold.py:fold_selected_semantic_cell`,
lines 56–91; and
`src/obl/obl_train/conventions/h_group/solver/solve.py:classify_action_plan`,
lines 719–749.

Term ownership is indexed in §14. The exact solver mechanics are expanded in
§7.6–§7.8 and their bounds in §8.7–§9.3.

### 4.3 Why the current structure carries severe runtime risk

The expensive part is not one single loop. It is that several kinds of work
repeat and then nest:

```text
rebuild fixed observer/plan structures
+ solve B+1 chronological Knowledge Frames
+ rebuild meanings for up to B old actions
+ Mistaken Action passes
     * eligible historical exact solves
         * Decision assignments
             * Semantic Cell combinations
                 * physical witness attempts
                     * Cardinality propagation and deck-copy matching
+ one final current exact solve with the same nested search spine
```

Some axes are logical (`B`, relevant `E`, referenced `R`); others retain their
full compiled capacity (`A_b`, `H`, `L`, `D`, `G`, and nested plan payloads).
The archive survives, but most derived work does not. That combination creates
three distinct risks:

- substantial fixed work even with no history;
- repeated reconstruction as `B` grows; and
- combinatorial work inside each historical or current exact solve.

Turn 0 makes the severe **no-history symptom** concrete. With `B=0`, it has no
accepted historical compiler body, no Mistaken Action pass, and no historical
exact solve, yet the instrumented profiler bracket took 10.923 seconds. Its
remaining logical work still includes fixed observer preparation, a full plan,
one current chronological Knowledge solve, fixed history-shaped control, two
Source-graph builds, current compilation, the potentially combinatorial final
exact search, and callback/scheduling effects. The supplied timing does not
attribute the duration to fixed preparation, current search, or any other
member of that remaining set.

Turn 1 does not establish an exponential-by-turn curve. It has no delivered
completion event, and the whole 300-second command limit includes all earlier
phases. Source shows that additional history-dependent multipliers become
possible once `B>0`; it does not show which of them occurred or dominated in
that unfinished bracket.

### 4.4 The implementation is not uniformly naive

The current engine already applies serious exact-search techniques:

- dependency closure limits search to Decisions relevant to the selected
  action;
- narrower Decision domains are ordered first;
- Semantic Cells collapse identities that are equivalent for the selected
  predicates;
- physical witness search uses a minimum-remaining-values choice;
- Cardinality and Mistaken Action reasoning use monotone fixed points and early
  termination;
- copy feasibility uses one complete augmenting-path matching plus shared
  alternating reachability rather than rematching every candidate edge; and
- witness search stops at its first physically valid complete assignment.

Those techniques prune or share work, but they sit inside a pipeline that
reconstructs large state and can multiply several remaining search dimensions.
The source therefore supports neither “the whole solver is algorithmically
naive” nor “the existing advanced algorithms make it fast.” It supports a more
specific diagnosis: exactness is implemented with meaningful pruning and
sharing, while the complete selected-action composition still has large fixed,
repeated, and nested worst-case work whose measured ownership is unresolved.

## 5. Complexity vocabulary and interpretation

### 5.1 What “Big-O” means in this fixed-shape JAX program

For any one compiled topology, all Hanabi limits and all proof-derived table
capacities are compile-time constants. In the strict mathematical sense, a
complete selected-action evaluation is therefore bounded `O(1)`: even the
search trees have finite static depth and finite-width domains. That statement
is true but practically misleading. It hides enormous fixed arrays, repeated
prefix work, and finite combinatorial products.

This audit instead uses a **scalar-work model**: capacities are treated as
variables, and an elementwise operation over an `x × y` JAX array is counted as
`O(x*y)` scalar work. The model exposes how work scales if a logical prefix or
capacity grows. It is not a wall-clock model. XLA can vectorize, fuse, reorder,
eliminate, or materialize operations; accelerators can execute many counted
scalar operations together; control-flow branches can interact with SIMD
batches. Only runtime traces and executable/buffer measurements can convert
these bounds into elapsed-time attribution.

The comments in §7 use “full” or “fixed” for a capacity-wide axis and “logical”
for a runtime `.count`/valid prefix. A source-level fixed-shape value is not
automatically a physically materialized device buffer.

### 5.2 Primary variables

| Symbol | Meaning |
| --- | --- |
| `B` | Number of prior accepted actions at the selected Replay Boundary. In selected evaluation, `B = request.target_boundary`. |
| `H` | Topology-specific maximum historical transition slots. `H = 72` in the five-player profiler; the checked-in two-player topology reaches 89. Historical scans commonly visit all `H` slots while only `B` are valid. |
| `C` | Stable Card capacity, 50. It is also the number of standard-deck copy slots. |
| `I` | Physical Card Identity count, 25. |
| `p(B)` | Actual Mistaken Action loop-body count. `0 <= p(B) <= B + 1`; it is zero when the initial historical-violation-possible test is false. |
| `E` | Number of relevant semantic Decisions in one exact solve, distinct from the full Decision capacity. |
| `d[i]` | Runtime domain width of relevant Decision `i`; each is at most 32 because domains are `uint32` bitsets. |
| `R` | Number of distinct Stable Cards referenced by the selected Semantic Partition. |
| `q[i]` | Number of predicate-equivalent Semantic Cells for referenced card `i` under one particular Decision leaf's base Knowledge solution; `q[i] <= I = 25` and can differ across Decision leaves. |

### 5.3 Fixed axes and plan-table variables required by current source

The primary variables cannot honestly express every complete-table pass, so the
following additional quantities are used.

| Symbol | Meaning |
| --- | --- |
| `A_b` | Global Replay Boundary capacity, `MAX_BOUNDARIES = 90`. It is separate from topology `H + 1`. |
| `T` | Global archive transition capacity, `MAX_TRANSITIONS = 89`. It is separate from five-player `H = 72`. |
| `P` | Number of players in the topology. |
| `P_cap` | Global fixed player axis, `MAX_PLAYERS = 5`. Several archive, projection, and solver arrays retain this width even when live `P = 2`. |
| `K_h` | Global HSM Hand Slot width, `MAX_HAND_SIZE = 5`; five-player live hands have four cards, but many arrays retain width five. |
| `F` | Full Knowledge Frame table rows. |
| `D` | Full Decision table rows. `D` is not `E`; the solver sorts all `D` rows. |
| `G` | Full Guard table rows. |
| `L` | Original full Action License table rows scanned before selection/compaction. |
| `L_s` | Fixed compact selected-action Action License capacity used after compaction. |
| `IR`, `IR_cap` | Logical Identity Restriction `.count` and its full table capacity. Compilation examines `F*C` opportunities; Knowledge preparation visits `IR` rows. |
| `Z`, `Z_cap` | Logical Cardinality row count and full table capacity. For the current literal compiler, `Z = (B+1)*I`; compilation constructs capacity-wide arrays, while propagation loops to `Z`. |
| `S_src` | Canonical Source table capacity. Lowercase `s` below denotes its logical `.count`. |
| `V`, `V_cap` | Logical Provenance `.count` and full Provenance capacity; each row has at most `a_prov = 4` parent slots. |
| `N_conn`, `Conn_cap` | Logical and fixed Play Connection rows. |
| `N_pre`, `Pre_cap` | Logical and fixed Play Prerequisite rows. |
| `N_wit`, `Wit_cap` | Logical and fixed Witness rows. |
| `R_rel` | `MAX_REPLAY_RELATIONSHIPS`, the fixed compact relationship capacity used by a Source-graph view. |
| `M_seed` | Flattened fixed references scanned once to seed selected-action relevance: Decisions, Guards, Sources, Provenance, compact licenses and their nested Source widths, restrictions, cardinalities, Connections, Prerequisites, and Witnesses. One explicit scalar model is `Theta(D + G + S_src + V_cap + L_s*K_h + IR_cap + Z_cap + Conn_cap + Pre_cap + Wit_cap)`. |
| `M_close` | Flattened fixed entries processed by each repeated relevance-closure pass: Source-to-Provenance references, Provenance parents/Guards/Sources, Guard-to-Source references, and their full-mask comparisons. One explicit model is `Theta(S_src + V_cap*a_prov + V_cap + G)`. This is deliberately distinct from the one-time `M_seed`. |
| `M_arch` | Total scalar entries copied/masked while constructing the fixed Observer Replay Projection. This names heterogeneous archive fields that cannot be expressed by `B` alone. |
| `M_plan` | Total scalar entries across the constructed 17-table plan value, including nested member/reference/predicate payload axes. |
| `M_sgp` | Scalar entries processed by one `project_source_graph_boundary` call over full Source-lane, card, player, prerequisite, and candidate axes. |
| `M_geo` | Scalar work of one `effective_geometry_from_projection` call. A representative bound is `O(H*(f_src + K_h + C + P_cap))`; it is paired with each chronological projection and the final target projection, but not the initial storage-seed projection. |
| `M_sg0` | Scalar entries in the fixed empty Source facts and all boundary-projection storage constructed at the start of one Source-graph build. |
| `M_src` | Scalar work of preparing/compiling one chronological Source transition's clue context and convention lanes, excluding its boundary-projection call. |
| `W_view` | Scalar work of one fixed-shape Source-graph view: `O(H*f_src*K_h + R_rel*(C+K_h) + H*C)`, covering the selected boundary payload, compact replay prerequisites/obligations, and ready-Source reduction. |
| `M_key` | Flattened table/reference entries scanned to construct canonical Decision ordering keys. |
| `M_clue`, `M_pd` | Fixed-axis scalar work of one masked clue-compiler call and one play/discard-compiler call respectively; `M_pd` includes its sibling-clue reducer unless explicitly separated. These aggregate the concrete card/player/hand/relation/table axes enumerated in §7. |
| `M_sib` | Fixed card/player/hand/relationship scalar work for one sibling clue considered by `direct_qualifying_clue_remains`; one reducer executes exactly `10*(P-1)` such iterations. |
| `U`, `U_cap` | Logical selected Semantic Partition predicate rows and its constructed fixed capacity. `U` is not determined by `R` or the `q[i]`. |
| `PS_cap` | Full Physical Predicate Set rows. Each row has `a_clause` clause slots and `a_atom` atom slots per clause. Current widths are five clauses and twenty atoms. |
| `Phi`, `Phi_cap` | Logical Predicate Formula `.count` and full Formula capacity. Formula reference discovery scans the full capacity; every truth call also zero-initializes full `Phi_cap` output vectors before evaluating the logical `Phi` prefix. Current source has no writer for a live Predicate Formula row, so the audited path retains `Phi=0` even though `Phi_cap=400` and generic fixed-capacity consumers remain. |
| `f_src`, `k_src`, `e_src` | Source graph focus lanes, node kinds, and edge families: respectively 5, 6, and 6 in current source. |
| `N_cls` | Number of H-Group classifier rows reduced by the hierarchy. It is fixed by the rule vocabulary. |

Where a bound uses lowercase `g`, `s`, or `v`, those are the current logical
Guard, Source, or Provenance counts. They satisfy `g <= G`, `s <= S_src`, and
`v <= V_cap`. The relevance closure's pass bound is `g + s + v + 1`, while
each pass processes `M_close` fixed entries after the distinct one-time
`M_seed` scan.

### 5.4 Search-count vocabulary

For relevant Decisions in actual traversal order:

```text
N_D = 1 + sum(i=1..E, product(j=1..i, d[j]))
J_D = product(i=1..E, d[i])
```

`N_D` is a loose upper bound on Decision-tree prefix/choice events; constant
backtracking events can add another constant factor. `J_D` bounds complete
Decision assignments. Pruning can make both much smaller.

For referenced cards in Semantic Cell traversal order under one particular
Decision leaf:

```text
N_Q_prefix = 1 + sum(i=1..R, product(j=1..i, q[j]))
Q          = product(i=1..R, q[i]) <= I^R
N_Q_event  = 1, when R = 0
             1 + 2*sum(i=1..R-1, product(j=1..i, q[j])) + Q,
                 when R >= 1
```

`N_Q_prefix` is the ordinary prefix-tree size, `Q` bounds complete Semantic
Cell combinations for one Decision leaf, and `N_Q_event` also counts the one
exhausted-cursor/backtrack body for each internal prefix. Thus
`N_Q_event < 2*N_Q_prefix = O(N_Q_prefix)` for `R >= 1` (and both equal one
when `R = 0`), but the literal event count can exceed `N_Q_prefix`. When
`R >= 1`, the implementation computes a `U`-row cell refinement even on an
exhausted event, so event and leaf counts are both needed. At `R=0`, the sole
empty-partition body bypasses that per-card refinement.
When a Decision search has several leaves, `q[i]`, `Q`, and `N_Q_event` are
leaf-local because each traversal starts from that leaf's base Knowledge domains.

For the MRV physical-witness search, a deliberately loose finite bound is:

```text
N_W <= 1 + sum(i=1..C, I^i) = O(I^C)
```

The search stops at the first witness and prunes each child with propagation
and matching; `O(I^C)` is a pessimistic theoretical ceiling, not a measured
event count and not evidence that the observed Turn 0 used that many nodes.

## 6. Complete selected-action execution map

This section records current call order and ownership without yet assigning
asymptotic cost. Sections 7–9 add pseudocode and scalar-work analysis.

### 6.1 Supported operation boundary

The common semantic call is:

```text
evaluate_selected_action(HGroupLaneState, selected_action_id,
                         num_players, mcvp_enabled)
    -> FollowViolation(follows, violates)
```

`HGroupLaneState` contains exactly one field, `archive`, and `FollowViolation`
contains exactly two fields, `follows` and `violates`. The semantic operation
therefore receives the persistent archive—physical chronology, accepted
transitions, Grounded Repairs, remembered evidence, and literal clue
evidence—and returns two detached Booleans; no profiler evidence or solver
continuation crosses this interface.
Sources: `src/obl/obl_train/conventions/h_group/replay/__init__.py:HGroupLaneState`,
lines 44–53; `src/obl/obl_train/conventions/h_group/projections/selected.py:FollowViolation`,
lines 36–46, and `evaluate_selected_action`, lines 125–149;
`src/obl/obl_train/conventions/h_group/replay/state.py:HSMArchiveState`, lines
197–300.

### 6.2 Selected Rollout Timing: process entry and supervision

The installed process path is:

```text
pyproject console script: hsm-profiler
  -> profiler.command.main
  -> parse_profile_args
  -> command._run_timing
  -> supervise_profile_worker
  -> isolated `python -m ...profiler.worker` child
  -> worker.main
  -> worker._run_timing_worker
  -> execute_selected_rollout
```

The important execution facts are:

1. `hsm-profiler` resolves to
   `obl.obl_train.conventions.h_group.profiler.command:main`.
   Source: `pyproject.toml`, line 62.
2. `command.main` samples `command_started = monotonic()` before it parses the
   arguments. Unless Boundary Catalogue Inspection was selected, the parsed
   workload is Selected Rollout Timing. Sources:
   `src/obl/obl_train/conventions/h_group/profiler/command.py:main`, lines
   122–129;
   `src/obl/obl_train/conventions/h_group/profiler/configuration.py:parse_profile_args`,
   lines 286–326.
3. `_run_timing` constructs a timing progress plan and gives
   `supervise_profile_worker` the original `command_started` timestamp. Source:
   `src/obl/obl_train/conventions/h_group/profiler/command.py:_run_timing`, lines
   82–119.
4. `SelectedRolloutTimingConfig` fixes this workload to one through ten trusted
   games, five players, Run Seed zero, first Game Index zero, and the named
   Preset Game Corpus. Source:
   `src/obl/obl_train/conventions/h_group/profiler/timing_configuration.py:SelectedRolloutTimingConfig`,
   lines 13–43.
5. The supervisor reuses `command_started` as its monitoring baseline, spawns
   one isolated worker process, reads protocol/progress frames, samples the
   process tree, and compares total elapsed time with the whole-command
   deadline. Sources:
   `src/obl/obl_train/conventions/h_group/profiler/supervision.py:supervise_profile_worker`,
   lines 585–684; `_monitor_worker`, lines 354–447, especially lines 394–415.
6. The worker command uses the same Python interpreter and invokes
   `obl.obl_train.conventions.h_group.profiler.worker` as a module. The child
   decodes and revalidates the closed workload request before entering
   `_run_timing_worker`. Sources:
   `src/obl/obl_train/conventions/h_group/profiler/worker.py:worker_command`,
   lines 185–195; `main`, lines 294–317.
7. `_run_timing_worker` emits the startup phase before its timing-workload lazy
   imports, loads the trusted games, runs the selected rollout, builds the
   timing-owned success payload, and emits one terminal result. Source:
   `src/obl/obl_train/conventions/h_group/profiler/worker.py:_run_timing_worker`,
   lines 253–291.

The timeout is therefore not a per-turn timer. It includes parent argument
parsing and setup, worker launch and imports, trusted-corpus loading,
preparation, lowering, compilation, executable invocation, synchronization,
and all execution that occurs before the ceiling. Cleanup follows detection of
the ceiling. A turn that starts but never emits its paired stop event has no
completed authoritative duration or `TimedTurnMeasurement`; the collector has
only the open start record until the worker stops.

### 6.3 Rollout construction, lowering, compilation, and invocation

`execute_selected_rollout` performs the following Python-orchestrated
lifecycle:

```text
validate workload and require the CPU backend
emit PREPARATION
rectangularize recorded action histories to [game, 72]
construct five-player JAXMARL Hanabi authority
construct stateless CanonicalReplay owner
direct-reset every selected Game Seed with vmap
initialize one HGroupLaneState per authority lane with vmap
construct one TimedTurnCollector
jax.jit(one fixed-width rollout function)
lower once
compile once
invoke the compiled executable once
synchronize the complete result and ordered effects
snapshot and validate the completed callback records
```

Sources: `src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_rectangular_actions`,
lines 94–107; `_initialize_carry`, lines 110–141;
`execute_selected_rollout`, lines 667–723.

The rollout function returned by `_make_rollout` is one
`jax.lax.while_loop`. Its condition continues while the scalar turn is below
`MAX_TRANSITIONS = 72` and at least one lane remains active. It is not a Python
loop that compiles each turn separately. Source:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_make_rollout`,
lines 286–373.

`execute_compiled_rollout` makes the lifecycle ordering explicit:

```text
emit LOWERING    -> jitted_rollout.lower(initial_tree)
emit COMPILATION -> lowered.compile()
emit EXECUTION   -> executable(initial_tree)       # exactly one invocation
                     jax.block_until_ready(final_tree)
                     jax.effects_barrier()
                     collector.snapshot()
```

Source: `src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:execute_compiled_rollout`,
lines 38–102. Thus the complete selected rollout is lowered once and compiled
once. Every reported turn executes as an iteration inside that one compiled
`lax.while_loop`; the source does not recompile once per turn.

These lifecycle boundaries identify host API calls and protocol events, not
exclusive completion windows for all backend work. Preparation includes eager
JAX operations without an intervening `block_until_ready`, and the first
explicit complete-result synchronization follows the executable invocation.
Static source therefore cannot prove that every asynchronously dispatched
operation completes within the displayed row that initiated it, or that no
implicit runtime initialization occurs outside the explicit
`lowered.compile()` interval. Sources:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_initialize_carry`,
lines 110–141, and `execute_selected_rollout`, lines 695–718;
`src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:execute_compiled_rollout`,
lines 78–91.

There is no warm-up invocation in this workload. Turn 0 is the first timed
iteration of the one executable invocation. Later turns reuse the same
compiled executable but have different archive/history inputs and are not
independent repeated “warm latency” samples of an unchanged input.

### 6.4 One compiled profiler loop iteration

For one scalar Timed Turn, the compiled body executes in this order:

```text
read each lane's recorded action for the scalar turn
prevalidate actor, roster mapping, action range, authority legality, chronology
derive execution_active = active AND prevalid
if any lane is execution-active:
    run the callback-controlled selected-action bracket
else:
    return inert Follow/Violation values
attempt authority and CanonicalReplay advancement across the safe fixed width
adopt attempted state only for execution-active lanes
record validation, terminal, action, Follow, and Violation evidence
freeze completed lanes; advance the scalar loop turn
```

Source:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_make_rollout.body`,
lines 302–366.
`_prevalidate_actions` fixed-width `vmap`s the checks in
`src/obl/obl_train/conventions/h_group/profiler/transition.py:validate_transition`,
which validates physical actor,
roster mapping, action range, raw authority legality, and authority/archive
chronology. Sources:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_prevalidate_actions`,
lines 188–212;
`src/obl/obl_train/conventions/h_group/profiler/transition.py:validate_transition`,
lines 65–112.

Action lookup and this prevalidation occur before the Timed Turn bracket.
Authority/replay advancement and carry bookkeeping occur after it.

### 6.5 Exact Timed Turn bracket

`bracket_selected_action` installs one ordered start `io_callback`. The Boolean
returned by that callback is the runtime predicate of a `jax.lax.cond`; the
permitted branch contains the complete batch classifier followed by one
ordered stop callback, while the denied branch contains neither classifier nor
stop. Source:
`src/obl/obl_train/conventions/h_group/profiler/rollout_callbacks.py:bracket_selected_action`,
lines 18–94.

The collector establishes the timestamp boundaries precisely:

- `TimedTurnCollector.start` validates the contiguous turn and active mask,
  publishes the start event through its event sink, and only then samples and
  stores the authoritative start clock. `start_callback` returns `True` as the
  execution permit. Source:
  `src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnCollector.start`,
  lines 85–130, and `start_callback`, lines 131–139.
- `TimedTurnCollector.stop` samples the stop clock immediately on entry, then
  validates/closes the pair, stores the integer duration, and publishes the
  completion event. `stop_callback` subsequently returns the action and
  classification arrays to JAX. Source:
  `src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnCollector.stop`,
  lines 141–170, and `stop_callback`, lines 171–181.

Accordingly, the `lax.cond` logically and statically encloses the following
HSM-on work in one authoritative Timed Turn:

- returning the start permit to the staged computation;
- selecting the callback-controlled conditional branch;
- inactive-lane safe-input substitution performed by the HSM-on classifier;
- the logical fixed-width vmapped `evaluate_selected_action` semantics for all
  lanes; and
- device/host/callback scheduling between the two worker clock samples.

It excludes:

- recorded-action lookup and transition prevalidation;
- publication and validation performed before the start timestamp;
- stop-record validation, completion publication, and stop-callback return
  after the stop timestamp;
- Game Authority and `CanonicalReplay` advancement;
- next-carry construction, final synchronization, callback snapshot,
  terminal validation, and report construction.

The measurement is therefore the instrumented, host-observed duration of one
complete bracketed vmapped batch, not pure HSM kernel time and not a separate
per-game duration. Repository descriptions call this a concurrent batch
makespan, but source inspection does not establish physical concurrency: XLA
may vectorize, fuse, sequence, hoist, eliminate, or otherwise transform pure
operations. The callbacks prove host timestamp ordering and logical branch
placement, not physical placement or materialization of every pure
suboperation between those callbacks.

For HSM-on, `_classify_hsm_on` replaces inactive fixed-width inputs with the
first active lane and action, then `jax.vmap`s the exact
`evaluate_selected_action` operation across the complete requested width.
Sources:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_representative_tree`,
lines 144–153; `_classify_hsm_on`, lines 156–173. For HSM-off,
`_classify_hsm_off` returns
same-shaped inert false values while the surrounding callbacks, execution
permit, conditional, loop, synchronization, and advancement machinery remain.
Source:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_classify_hsm_off`,
lines 176–185. It is
therefore an instrumentation-floor control, not an exact subtractable estimate
of uninstrumented semantic-engine time.

### 6.6 Meaning of the displayed progress rows

The human labels are defined in
`src/obl/obl_train/conventions/h_group/profiler/progress.py`, lines 19–29.
Lifecycle rows use supervisor-observed protocol-event intervals: startup
through compilation end at the next applied phase event, while the execution
row ends when the first Timed Turn start event is applied. A completed Timed
Turn row instead receives the worker's exact `duration_ns`. Source:
`src/obl/obl_train/conventions/h_group/profiler/progress.py:ProfilerProgress.observe`,
lines 421–443.

| Displayed row | What current source makes it represent | Important exclusion or caveat |
| --- | --- | --- |
| `Starting the game` | From `command_started`, sampled before argument parsing, until the supervisor observes `PREPARATION`; this includes parent setup, worker launch/config decoding, timing-module imports, and trusted-game loading. | The worker's `STARTUP` event does not restart the already-active startup row. |
| `Preparing the game state` | From `PREPARATION` until `LOWERING`: action rectangularization, environment/replay construction, direct reset, lane/carry initialization, collector construction, and creation of the jitted callable. | It excludes the explicit `.lower(...)` host call. Because eager JAX work is not synchronized here, this row is not proof that every initiated backend operation completed inside it. |
| `Preparing executable game logic` | The `.lower(initial_tree)` interval. | It is lowering/tracing, not executable runtime. |
| `Compiling the game logic` | The explicit `lowered.compile()` host interval. | It is outside every Timed Turn; source alone does not rule out other runtime initialization elsewhere. |
| `Executing requested games` | From the `EXECUTION` phase event immediately before the single executable invocation until the first Timed Turn start event is observed. It includes initial dispatch and work before the first bracket, including the first loop condition/action/prevalidation. | It is **not** full-game execution time or a pure dispatch measurement: the supervisor-observed interval also contains protocol receipt/observation latency. After the first start event, this lifecycle row is complete even though the game continues. |
| `Turn X` | Exact worker-clock interval from the paired start/stop callbacks for the complete fixed-width selected-action vmapped bracket, with inactive inputs substituted. | It excludes the advancement and between-turn work listed above. It does not prove physical lane concurrency. An open turn without a stop has no authoritative duration. |

On failure, progress marks an open Timed Turn as failed without manufacturing a
duration. Sources:
`src/obl/obl_train/conventions/h_group/profiler/progress.py:ProfilerProgress.terminate`, lines
462–482; `_LineAdapter.failed`, lines 366–371. Therefore a Turn 1 that emitted
its start event but never its stop event cannot be assigned an exact elapsed
time from the progress output.

### 6.7 Selected semantic operation: complete source call path

Inside the HSM-on bracket, this is the logical per-lane semantic path of the
single fixed-width `vmap`. It does not mean Python independently invokes or
traces the function once per lane:

```text
evaluate_selected_action
  -> CanonicalReplay.selected_evaluation_request
  -> CanonicalReplay.prepare
       -> prepare_observer_boundary
            -> build_observer_projection
            -> _prepare_projected_boundary
  -> _evaluate_selected_action
       -> compile_chronological_knowledge
            -> compile_action_local_plan
            -> solve current Knowledge Frame
            -> solve represented historical actor Knowledge Frames
       -> interpret_accepted_actions
            -> install_clue_sources
            -> compile_source_graph                         # first build
            -> fixed-slot scan over historical roots
                 -> compile_clue_action_plan
                 -> append_play_discard_action_plan
       -> _classify_action_plan
            -> resolve_mistaken_actions
                 -> repeated _evaluate_historical_roots
                      -> solve_historical_action_plan
            -> prepare_current_action
                 -> compile_source_graph                    # second build
                 -> source_graph_view
                 -> is_early_game
            -> compile_current_action_plan
                 -> compile_clue_action_plan
                 -> append_play_discard_action_plan
            -> classify_action_plan
                 -> _prepare_action_plan
                 -> _enumerate_narrow_action
                      -> relevance closure and Decision ordering
                      -> Decision DFS
                      -> Knowledge Frame and Semantic Cell traversal
                      -> Action License and hierarchy fold
  -> stop_gradient(FollowViolation)
```

#### Request and observer replay preparation

`evaluate_selected_action` takes the target boundary from
`lane.archive.transition_count`, takes the acting perspective from
`archive.current_player[target_boundary]`, builds a selected evaluation
request, prepares the observer-relative boundary, invokes the semantic body,
and applies `jax.lax.stop_gradient` to the narrow result. Source:
`src/obl/obl_train/conventions/h_group/projections/selected.py:evaluate_selected_action`,
lines 125–149.

`CanonicalReplay.prepare` delegates to `prepare_observer_boundary`, which first
builds an Observer Replay Projection and then prepares actor-relative current
and historical rows. `_prepare_projected_boundary` `vmap`s `prepare_actor`
over the global `MAX_BOUNDARIES` axis; runtime validity masks rows after the
requested target. Sources:
`src/obl/obl_train/conventions/h_group/replay/__init__.py:CanonicalReplay.prepare`,
lines 195–202;
`src/obl/obl_train/conventions/h_group/replay/preparation.py:prepare_observer_boundary`,
lines 138–153; `_prepare_projected_boundary`, lines 196–378, especially lines
216–331.

#### Literal plan and historical interpretation

`_evaluate_selected_action` calls `compile_chronological_knowledge`, then
`interpret_accepted_actions`, then `_classify_action_plan`. Source:
`src/obl/obl_train/conventions/h_group/projections/selected.py:_evaluate_selected_action`,
lines 99–122.

`compile_chronological_knowledge` constructs and compiles the literal/grounded
`ActionLocalPlan`, initializes the solver state, solves the current actor's
Knowledge Frame, and projects represented historical actor hands. Its scalar
valid-prefix mapping deliberately solves only the represented root prefix
rather than `vmap`ing matching over padded boundary rows. Sources:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_chronological_knowledge`,
lines 161–314; `_map_valid_prefix`, lines 118–136;
`src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:compile_action_local_plan`,
lines 162–267.

`interpret_accepted_actions` installs accepted clue Sources, performs the first
Source-graph construction, and scans its fixed historical-root capacity. For
each valid accepted root, the branch invokes both `compile_clue_action_plan`
and `append_play_discard_action_plan`; action masks and emitted-row validity
determine which semantic rows survive. Sources:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:interpret_accepted_actions`,
lines 317–436, especially lines 338–422;
`src/obl/obl_train/conventions/h_group/rules/clues/action_plan.py:compile_clue_action_plan`,
lines 252–280;
`src/obl/obl_train/conventions/h_group/rules/play_discard/plan.py:append_play_discard_action_plan`,
lines 179–284.

#### Mistaken Action resolution and current action

`_classify_action_plan` resolves the historical Mistaken Action fixed point,
prepares the final current Source view, compiles the one selected current
action, and exact-solves it. Source:
`src/obl/obl_train/conventions/h_group/projections/selected.py:_classify_action_plan`,
lines 49–96.

`resolve_mistaken_actions` keeps the accepted plan, historical roots, and first
Source graph immutable. The only accumulated semantic retraction state in its
`jax.lax.while_loop` is the monotonically growing set of disabled convention
Sources; iteration, proof, work, capacity, and change bookkeeping also vary.
Each pass invokes `_evaluate_historical_roots`, which fixed-capacity scans the
historical roots and calls
`solve_historical_action_plan` for each valid one. Sources:
`src/obl/obl_train/conventions/h_group/history/fixed_point.py:_evaluate_historical_roots`,
lines 242–333; `resolve_mistaken_actions`, lines 336–469.

After that loop completes, `prepare_current_action` performs the second
Source-graph construction with the final disabled-Source mask, builds the
current Source view, and computes current Early Game state. The Source graph is
therefore built twice in one selected-action evaluation, but it is not rebuilt
inside each fixed-point pass. Source:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:prepare_current_action`,
lines 439–483.

`compile_current_action_plan` invokes both the current clue compiler and the
current play/discard compiler. Source:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_current_action_plan`,
lines 486–533.

#### Narrow exact solver

Both historical proof and current classification use the same narrow exact
enumeration spine. `classify_action_plan` and
`solve_historical_action_plan` first call `_prepare_action_plan`, which applies
the disabled-Source mask and scans/compacts the selected root/action's Action
Licenses. Both then call `_enumerate_narrow_action`. Sources:
`src/obl/obl_train/conventions/h_group/solver/solve.py:_prepare_action_plan`,
lines 452–497; `solve_historical_action_plan`, lines 670–708;
`classify_action_plan`, lines 719–749.

`_enumerate_narrow_action` performs the selected action's dependency/relevance
calculation, sorts the complete Decision axis using domain width and canonical
keys, restores the root solver state, compiles the selected Semantic Partition,
and runs the selected Decision search. At each consistent Decision leaf,
`traverse_semantic_cells` solves the Knowledge Frame, enumerates distinct
Semantic Cells, solves each constrained cell, verifies that a joint physical
witness exists, and folds verified cells into Follow/Violation hierarchy truth.
Sources:
`src/obl/obl_train/conventions/h_group/solver/solve.py:_enumerate_narrow_action`,
lines 567–659;
`src/obl/obl_train/conventions/h_group/solver/decisions.py:relevant_decisions_for_action`,
lines 264–286;
`run_selected_decision_search`, lines 589–652;
`src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:compile_selected_semantic_partition`,
lines 320–373;
`traverse_semantic_cells`, lines 469–660.

Knowledge solving prepares frame domains, runs cardinality propagation, and
enforces exact standard-deck-copy feasibility. Semantic Cell verification also
calls `has_feasible_frame_candidate`, whose MRV-style branch-and-propagate DFS
reruns cardinality propagation and complete-copy matching for each tried card
identity. Sources:
`src/obl/obl_train/conventions/h_group/solver/knowledge.py:solve_knowledge_frame`,
lines 34–85;
`has_feasible_frame_candidate`, lines 294–487;
`src/obl/obl_train/conventions/h_group/solver/cardinality.py:propagate_cardinalities`,
lines 20–116;
`src/obl/obl_train/conventions/h_group/solver/matching.py:_complete_copy_assignment`,
lines 150–190, and
`enforce_copy_feasibility`, lines 203–288.

Finally, `fold_selected_semantic_cell` activates selected Action Licenses,
reduces rule hierarchy, and folds existential/universal truth across verified
cells. Sources:
`src/obl/obl_train/conventions/h_group/solver/fold.py:fold_selected_semantic_cell`,
lines 56–91;
`src/obl/obl_train/conventions/h_group/solver/activation.py:activate_selected_action_licenses`,
lines 421–507;
`src/obl/obl_train/conventions/h_group/solver/hierarchy.py:reduce_hierarchy`,
lines 22–41.

The selected runtime passes `shape.caches.knowledge` into historical and
current exact solves. `_action_runtime_shape` constructs `CacheShape()` with
zero-width defaults, so selected-runtime knowledge-cache capacity is currently
zero. Sources:
`src/obl/obl_train/conventions/h_group/solver/capacities.py:CacheShape`, lines
80–90;
`_action_runtime_shape`, lines 225–249;
`src/obl/obl_train/conventions/h_group/projections/selected.py:_classify_action_plan`,
lines 80–92;
`src/obl/obl_train/conventions/h_group/history/fixed_point.py:_evaluate_historical_roots`,
lines 268–303.

### 6.8 Profiler authority and replay advancement after the bracket

`_advance_lanes` replaces inactive inputs with a representative active lane,
fixed-width `vmap`s `accept_transition`, and then adopts attempted state only
for execution-active lanes. Source:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_advance_lanes`,
lines 215–269.

`accept_transition` validates again and, for an accepted action, splits the RNG,
calls raw JAXMARL `environment.step_env`, calls `CanonicalReplay.advance`, and
constructs chronology/terminal consistency evidence. Sources:
`src/obl/obl_train/conventions/h_group/profiler/transition.py:accept_transition`,
lines 181–245;
`src/obl/obl_train/conventions/h_group/replay/__init__.py:CanonicalReplay.advance`,
lines 125–137;
`src/obl/obl_train/conventions/h_group/replay/normalization.py:JAXMARLHSMAdapter.record_action_archive`,
lines 108–138;
`src/obl/obl_train/conventions/h_group/replay/archive.py:ArchiveReplay.record_transition`,
lines 335–362.

Because `_advance_lanes` consumes the action returned by the stop callback, the
action-dependent transition and retained advancement result are downstream of
that callback in staged dataflow. This establishes logical ordering, not that
XLA cannot hoist or overlap every action-independent subexpression. The
interval between one Turn's completion and the next Turn's start logically
contains authority/archive advancement, carry updates, the next loop condition
and action fetch, and next-turn prevalidation. Those gaps are outside every
authoritative Timed Turn and, after the first Turn starts, do not have a
separate lifecycle progress row.

### 6.9 Production selected-action training composition

The checked-in canonical HSM training route uses a different composition from
the profiler. `make_train` recognizes `VERIFIER_TYPE: h-group`, creates the raw
JAXMARL authority, resolves `HGroupRuntime`, wraps the authority with
`HGroupWrapper`, and then adds `ConventionRewardLogWrapper`. Sources:
`src/obl/obl_train/train.py:make_train`, lines 85–127;
`src/obl/obl_train/conventions/h_group/training.py:HGroupRuntime.wrap_environment`,
lines 55–60;
`src/obl/obl_train/wrappers.py:ConventionRewardLogWrapper`, lines 62–112.

The corresponding lane state nesting is:

```text
LogEnvState
  -> env_state: HGroupWrapperState
       -> env_state: raw JAXMARL Hanabi authority state
       -> hsm_lane: HGroupLaneState
            -> archive: HSMArchiveState
```

This is why `production_step` reaches raw authority state through
`env_state.env_state.env_state`. Sources:
`src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapperState`, lines
19–24; `src/obl/obl_train/production_step.py:production_step`, lines 100–114.

The checked-in `ippo_maxent_hsm_rcpo.yaml` selects two-player Hanabi,
`NUM_ENVS: 1024`, `NUM_STEPS: 128`, `TOTAL_TIMESTEPS: 1e10`, `OBL: false`, and
the H-Group route. These are checked-in configuration facts, not universal HSM
constants. Source:
`src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, lines 5–10, 39–48, and
66–70.

Production transform nesting is:

```text
Python outer update loop
  -> pmap(update_agents) over devices
       -> @jax.jit update_agents
            -> lax.scan over NUM_UPDATES_PER_INNER_LOOP
                 -> lax.scan over NUM_STEPS rollout turns
                      -> production_step
                           -> vmap(env.step) over NUM_ENVS environment lanes
                                -> @jax.jit ConventionRewardLogWrapper.step
                                     -> HGroupWrapper.step
                                          -> evaluate_selected_action
```

The owners are:

- `update_agents` is decorated with `@jax.jit`; its inner `_env_step` calls
  `production_step`, and the rollout `lax.scan` has `NUM_STEPS` iterations.
  Source: `src/obl/obl_train/train.py:update_agents`, lines 391–443.
- `update_agents` itself scans `_update_step` for
  `NUM_UPDATES_PER_INNER_LOOP`. Source:
  `src/obl/obl_train/train.py`, lines 1108–1114.
- `train` constructs `jax.pmap(update_agents, axis_name="devices")`. When
  `DEBUG` is false, it invokes that callable from the Python outer update loop
  and explicitly synchronizes the returned state only after the complete
  pmapped call. The checked-in configuration has `DEBUG: false`. Sources:
  `src/obl/obl_train/train.py:train`, lines 1116–1147;
  `src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, line 64.
- `production_step` `vmap`s `env.step` over `NUM_ENVS` keys, states, and action
  dictionaries. Source:
  `src/obl/obl_train/production_step.py:production_step`, lines 213–227.
- `ConventionRewardLogWrapper.step` is itself decorated with
  `@partial(jax.jit, static_argnums=(0,))`. Source:
  `src/obl/obl_train/wrappers.py:ConventionRewardLogWrapper.step`, lines 81–94.

This diagram is logical transform/call composition. It does not assert that
each nested JIT becomes a separately dispatched physical executable after JAX
and XLA compose the enclosing transforms.

With the checked-in numerical configuration, source-derived integer values are
`NUM_UPDATES = 76,293`, `NUM_OUTER_UPDATES = 76`, and
`NUM_UPDATES_PER_INNER_LOOP = 1,003`. One `pmapped_update` therefore contains,
per device, the logical composition
`1,003 × 128 × 1,024 = 131,465,216` selected-action lane evaluations. This is a
logical invocation count, not a claim that JAX executes them serially.
`vmap`, `scan`, JIT, and `pmap` determine actual scheduling. `NUM_ACTORS` is
2,048 because it is player-agent entries times environments, but
`HGroupWrapper.step` evaluates one selected current actor per environment lane,
not one HSM action for each actor entry. Source-derived quantities are defined
in `src/obl/obl_train/train.py:make_train`, lines 163–175.

At the source-level semantic/dataflow layer, one production lane enters
`HGroupWrapper.step` in this order:

1. Determine the acting Seat ID and Roster Player and select that player's
   Canonical Action ID from the per-agent action dictionary.
2. Call `evaluate_selected_action` against the pre-transition `hsm_lane`.
3. Advance raw JAXMARL authority with `_env.step_env`.
4. Construct an advanced archive value by appending the selected accepted
   action to `CanonicalReplay`.
5. On terminal, reset raw authority and return a freshly initialized Archive
   Generation rather than retaining that constructed advanced archive;
   otherwise retain the advanced authority and archive.
6. Project detached HSM Follow/Violation only onto acting-player information.

Source: `src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapper.step`,
lines 63–148; `_constraint_info`, lines 158–185;
`_h_group_step_info`, lines 188–210.

This order establishes pre-transition semantics. The classification result is
not a data dependency of raw `step_env` or replay advancement, so source alone
does not prove serial elapsed-time composition or physical materialization of
the unused terminal `advanced_lane`; XLA may schedule independent pure work
differently.

Production does not contain the profiler's per-selected-action start/stop
callback bracket or callback-controlled timing `lax.cond`. Training contains
other metric/logging callbacks at coarser boundaries, so it would be inaccurate
to say it contains no callbacks at all. Sources:
`src/obl/obl_train/train.py`, lines 459–465 and line 1104. The main loop's
explicit complete-result synchronization occurs after a complete
`pmapped_update`, not after each selected action; coarser staged metric
callbacks still interact with the host within that call
(`src/obl/obl_train/train.py`, lines 1142–1147).

The PPO epoch/minibatch scans after trajectory collection operate on the
retained trajectories and do not call the environment or HSM. Source:
`src/obl/obl_train/train.py`, lines 1043–1066. The checked-in HSM configuration
sets `OBL: false`,
so its optional fictitious-rollout path is statically excluded for that
configuration; this does not describe configurations that enable OBL.

## 7. Full algorithmic pseudocode

The pseudocode below describes the selected-action path, not Boundary Catalogue
Inspection. It deliberately exposes fixed-capacity loops that ordinary
algorithm sketches often hide. Names in `UPPER_SNAKE_CASE` are explanatory
pseudocode; names in `lower_snake_case` generally correspond to current Python
functions. A JAX `vmap`, `scan`, `fori_loop`, `while_loop`, or array primitive
describes staged logical semantics; it does not assert a particular physical
XLA schedule.

### 7.1 Complete selected-action evaluation

```text
EVALUATE_SELECTED_ACTION(lane, selected_action_id, num_players, mcvp_enabled):
    boundary_index = lane.archive.transition_count
    observer = lane.archive.current_player[boundary_index]
    request = CanonicalReplay.selected_evaluation_request(
        archive=lane.archive,
        boundary=boundary_index,
        perspective_player=observer,
        mcvp_enabled=mcvp_enabled,
    )
    # O(1) scalar-work indexing: this reads one boundary and one acting player;
    # it does not copy or scan the archive here.
    # Source: src/obl/obl_train/conventions/h_group/projections/selected.py:
    #         evaluate_selected_action, lines 125–140.

    prepared_boundary = PREPARE_OBSERVER_BOUNDARY(lane.archive, request)
    # O(M_arch + A_b*P_cap*C
    #   + A_b*(C*I + C*K_h + P_cap*K_h*I + P_cap*K_h + C + I) + C*I):
    # projection masks/copies fixed archive fields and constructs the complete
    # boundary/player/card history; then all A_b actor rows perform their own
    # card/identity/hand work. P_cap=5 is fixed even when live P=2.
    # Source: src/obl/obl_train/conventions/h_group/projections/selected.py:
    #         evaluate_selected_action, lines 141–142.

    shape = selected_runtime_shape(num_players)
    # O(1) in the scalar-work model: this resolves cached Python metadata;
    # static capacities affect every later term but are not scanned here.
    # The topology and all plan capacities are static for this executable.
    # Source: src/obl/obl_train/conventions/h_group/solver/capacities.py:
    #         selected_runtime_shape, lines 252–255.

    chronological = COMPILE_CHRONOLOGICAL_KNOWLEDGE(
        prepared_boundary, request, shape
    )
    # W_chron(B), derived in §8: fixed plan work plus B+1 literal Knowledge solves.
    history = INTERPRET_ACCEPTED_ACTIONS(
        prepared_boundary, chronological, request
    )
    # W_history(B), derived in §8: first Source graph plus an H-slot scan with at
    # most B active compiler bodies and the sum of their growing Early Game prefixes.
    result = CLASSIFY_SELECTED_ACTION(
        prepared_boundary,
        request,
        chronological,
        history,
        selected_action_id,
        shape,
    )
    # W_fp(B) + W_current_prepare_compile(B) + X_current(B), derived in §8:
    # p(B) historical fixed-point passes, where 0 <= p(B) <= B+1, plus the
    # second Source graph, current compilers, and one current exact solve.
    # Source: src/obl/obl_train/conventions/h_group/projections/selected.py:
    #         _evaluate_selected_action, lines 99–122.

    return stop_gradient(result)
    # O(1) result-width work: two Boolean leaves are detached. This does not
    # retroactively remove any semantic computation that produced them.
    # Only Follow and Violation survive this interface.
    # Source: src/obl/obl_train/conventions/h_group/projections/selected.py:
    #         evaluate_selected_action, lines 143–149.
```

### 7.2 Observer-relative replay preparation

```text
PREPARE_OBSERVER_BOUNDARY(archive, request):
    projection = BUILD_OBSERVER_PROJECTION(archive, request)
    # O(M_arch + A_b*P_cap*C): full archive/projection fields and historical
    # boundary/player/card domains are transformed; this is not O(B).
    return PREPARE_PROJECTED_BOUNDARY(projection, request)
    # O(A_b*(C*I + C*K_h + P_cap*K_h*I + P_cap*K_h + C + I) + C*I):
    # all A_b actor rows execute the inner work below; no player×card pass occurs
    # inside each actor row.
    # Source: src/obl/obl_train/conventions/h_group/replay/preparation.py:
    #         prepare_observer_boundary, lines 138–153.

BUILD_OBSERVER_PROJECTION(archive, request):
    observer_domains = observer_identity_domains(
        archive,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
    )
    # O(C): one observer's packed domain is gathered for every Stable Card.

    grounded_domains =
        GroundedRepairAllowedMasks
        AND NOT GroundedRepairExcludedMasks

    outer_memory_or_literal =
        remembered outer-observer domains when present,
        otherwise literal clue domains
    outer_memory_or_literal &= grounded_domains
    # O(A_b*C): remembered/literal and Grounded arrays retain boundary × card
    # axes in this construction.

    for every fixed global Replay Boundary × player × Stable Card entry:
        if the historical actor could see that card:
            use the selected outer observer's evidence-bounded domain
        else:
            use that actor's own literal domain
        intersect the result with Grounded Repairs
    # Inner entry work O(1); A_b*P_cap*C entries make the loop
    # O(A_b*P_cap*C). P_cap is the global width five, not live player count P.
    # These are full fixed global axes, including padded rows; they are not a
    # loop over only B logical historical actions.

    clear every checkpoint and transition suffix later than evidence_boundary
    # O(M_arch): masking touches the scalar entries of every returned fixed
    # checkpoint/transition field, not only its logical B-row prefix.

    return privacy-safe ObserverReplayProjection(
        public chronology,
        evidence-bounded card domains,
        observer-safe historical domains,
        literal clues and gotten state,
        Grounded Repairs,
    )
    # Archive omniscient identity truth is not copied into this projection.
    # Source: src/obl/obl_train/conventions/h_group/replay/projection.py:
    #         build_observer_projection, lines 228–358.

PREPARE_PROJECTED_BOUNDARY(projection, request):
    boundary_axis = 0 .. MAX_BOUNDARIES - 1
    # O(A_b) to form the full boundary axis.
    # MAX_BOUNDARIES is the global fixed capacity 90, not profiler H=72.

    actor_rows = vmap(PREPARE_ACTOR_ROW, boundary_axis)
    # Inner PREPARE_ACTOR_ROW is
    # O(C*I + C*K_h + P_cap*K_h*I + P_cap*K_h + C + I); the full fixed vmap
    # multiplies this by A_b. The separate A_b*P_cap*C historical-domain pass
    # occurred in BUILD_OBSERVER_PROJECTION, not inside this vmap.
    # Every one of the 90 structural rows is mapped. Rows after the requested
    # target are made invalid by masks rather than removed from the axis.

    target_row = actor_rows[request.target_boundary]
    # O(1) row selection; it does not change that every actor row was prepared.
    return PreparedReplayBoundary(
        replay=projection,
        actors=actor_rows,
        active=(target actor == observer) AND target is nonterminal,
        current hand and literal-gotten geometry from target_row,
        candidate identity masks from target_row,
        playable/trash identity membership from target_row,
        remaining copy counts from target_row,
        fixed_evidence_feasible=all born-card domains are nonempty,
    )
    # O(C*I) for the final all-card/nonempty membership reduction, plus O(C+I+K_h)
    # to assemble target fields; it is lower-order than the full actor vmap.
    # Source: src/obl/obl_train/conventions/h_group/replay/preparation.py:
    #         _prepare_projected_boundary, lines 196–378.

PREPARE_ACTOR_ROW(boundary):
    valid = boundary <= request.target_boundary
    actor = projection.current_player[boundary]
    hand = projection.hand_card_ids[boundary, actor]
    # O(P_cap*K_h + K_h): public player hands retain the global five-player axis,
    # while the acting hand is one fixed K_h row.

    derive the actor's evidence-bounded all-C-card identity domains
    derive the selected outer observer's all-C-card identity domains
    derive literal owner domains for every Stable Card
    # O(C) for each all-card gather/domain selection above.
    gather actor-hand candidate masks and literal-gotten flags
    # O(K_h).
    compute remaining standard-deck identity counts using C × I membership work
    and C × K_h actor-hand membership work
    # O(C*I + C*K_h): every Stable Card is tested against identity and hand axes.
    compute public unplayed counts
    # O(I).
    classify playable identities and known Trash identities
    # O(I + P_cap*K_h*I): unreachable identities use I work; known duplicate
    # evidence compares every player/hand-slot/identity combination.

    return all fixed-shape actor-relative hand, card, and identity arrays,
           masked invalid when boundary is after the target
    # The enclosing vmap performs this for all MAX_BOUNDARIES=90 rows. The
    # final fixed-evidence feasibility reduction also evaluates C × I domain
    # membership entries. Combined inner work is
    # O(C*I + C*K_h + P_cap*K_h*I + P_cap*K_h + C + I).
    # Source: src/obl/obl_train/conventions/h_group/replay/preparation.py:
    #         _prepare_projected_boundary.prepare_actor, lines 220–313.
    #         src/obl/obl_train/conventions/h_group/replay/copy_evidence.py:
    #         known_duplicate_identity_mask, lines 62–107.
```

### 7.3 Literal plan and chronological Knowledge Frames

```text
COMPILE_CHRONOLOGICAL_KNOWLEDGE(boundary, request, shape):
    plan = COMPILE_ACTION_LOCAL_PLAN(boundary.replay, request, shape)
    # O(M_plan + F*C + IR_cap + D + Z_cap*C): construct all plan values, inspect
    # every Frame×Card restriction opportunity, and fill capacity-wide axes.
    # This constructs the complete fixed-capacity 17-table plan skeleton and
    # fills its literal Knowledge Frames, Identity Restrictions, identity
    # Decisions, and standard-copy Cardinalities.

    solver_state = initialize_solver_state(plan)
    # O(D+G): scan all Decision domains for consistency and classify every Guard.
    current_frame = KnowledgeFrame(
        boundary=request.target_boundary,
        observer=boundary.actor,
        kind=CURRENT_ACTOR,
    )
    current_solution = SOLVE_KNOWLEDGE_FRAME(plan, current_frame, solver_state)
    # W_KS_direct(B), derived below: domain preparation + Cardinality fixed point +
    # complete exact-copy matching. It is not O(1) in the scalar-work model.
    current_hand_candidate_masks =
        current_solution.identity_domains[current hand Stable Card IDs]
    # O(K_h) gather.

    represented_boundaries = 0 .. H
    represented_valid = represented_boundaries <= request.target_boundary
    construct fixed-shape output values for all H + 1 represented boundaries
    # O(H*K_h) for the fixed hand-shaped output values and O(H) prefix masks.

    for root_id in 0 .. sum(represented_valid) - 1:
        root_boundary = represented_boundaries[root_id]
        root_actor = boundary.actors.actor[root_boundary]

        if root is the already solved current boundary and current actor:
            reuse current_hand_candidate_masks
            # O(K_h) for the one current row; no second Knowledge solve.
        else:
            historical_frame = KnowledgeFrame(
                boundary=root_boundary,
                observer=root_actor,
                kind=CURRENT_ACTOR,
            )
            historical_solution = SOLVE_KNOWLEDGE_FRAME(
                plan, historical_frame, solver_state
            )
            # W_KS_direct(B) for each historical root.
            store that historical actor's exact-supported hand domains
            # O(K_h) per root.

    # The loop runs over B+1 valid rows: one reuse branch plus B historical
    # solves. Combined: O(B*K_h + B*W_KS_direct(B)); with the current solve above,
    # chronological Knowledge performs exactly B+1 Knowledge solves.

    return ChronologicalKnowledgeCompilation(
        plan=plan,
        actor_candidate_identity_masks=stored current/historical hand domains,
        solver_state=solver_state,
        current hand metadata and candidate masks,
    )
    # The scalar valid-prefix loop is intentional: padded historical rows do not
    # execute matching. There are B historical solves plus one current solve.
    # Source: src/obl/obl_train/conventions/h_group/history/interpretation.py:
    #         _map_valid_prefix, lines 118–136;
    #         compile_chronological_knowledge, lines 161–314.

COMPILE_ACTION_LOCAL_PLAN(projection, request, shape):
    plan = EMPTY_ACTION_LOCAL_PLAN(shape)
    # O(M_plan): every scalar field of the logical 17-table plan value is
    # constructed, including nested C/K_h/clause/atom payloads.
    # Construct the logical fixed-shape values for all 17 tables. Source-level
    # construction does not prove that XLA physically materializes every array:
    # Decisions; Guards; Knowledge Frames; Identity Restrictions;
    # Cardinalities; Focused Interpretations; Play Connections;
    # Play Prerequisites; Witnesses; Obligations; Progress; Action Licenses;
    # Sources; Provenance; Output Contributions; Physical Predicate Sets;
    # Predicate Formulas.
    # Source: src/obl/obl_train/conventions/h_group/solver/plan.py:
    #         ActionLocalPlan, lines 27–67;
    #         src/obl/obl_train/conventions/h_group/solver/plan_storage.py:
    #         _empty_tables, lines 58–271.

    across the full Knowledge Frame capacity F:
        compute each row's boundary/player/kind coordinate
        mark only the prefix through target_boundary valid
    # O(F): full capacity values are computed even though only a prefix is valid.

    consider every fixed F × C Knowledge-Frame/Stable-Card opportunity
    compact valid frame-local Identity Restrictions into their fixed capacity
    # O(F*C + IR_cap): inspect F*C opportunities; fixed-size compaction/gathers
    # produce IR_cap rows. The inner opportunity test is O(1).

    across the full Decision capacity D:
        compute a row value and mark only the born-card prefix valid
    # O(D+C): compute all D row values plus the C-card born-by-evidence mask.

    across the full Cardinality capacity:
        compute boundary/identity coordinates
        mark only the logical (B + 1) × I prefix valid
        broadcast a C-member-card row for every capacity row
        set valid rows' maxima to standard-deck copy multiplicities
    # O(Z_cap*C + C): the capacity-wide outer axis has Z_cap rows and each row
    # carries C member slots; logical Z=(B+1)*I affects validity, not this fill.

    return the literal/grounded plan
    # Source: src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:
    #         _compile_knowledge_frames, lines 76–101;
    #         _compile_copy_cardinalities, lines 104–159;
    #         compile_action_local_plan, lines 162–267.
```

### 7.4 First Source graph and accepted historical meanings

```text
INTERPRET_ACCEPTED_ACTIONS(boundary, chronological, request):
    B = request.target_boundary
    accepted_capacity = H
    accepted_boundary[root] = root for root in 0 .. H - 1
    accepted_valid[root] = root < B
    accepted_actor[root] = replay.current_player[root]
    accepted_action[root] = replay.transition_action_id[root]
    # O(H): all root descriptor/mask arrays use the fixed H-slot axis.

    plan, source_by_transition, sources_fit = INSTALL_CLUE_SOURCES(
        chronological.plan, replay, B, transition_capacity=H
    )
    # O(H + S_src + T): fixed transition scan, Source compaction, and global
    # reverse-index construction.
    # Accepted historical clue transitions are compacted into canonical Source
    # rows and indexed back by transition.

    first_source_graph = COMPILE_SOURCE_GRAPH(
        boundary,
        target_boundary=B,
        disabled_sources=empty,
        source_by_transition=source_by_transition,
        transition_capacity=H,
    )
    # W_sg(B) = O(M_sg0 + (H+1)*C + (B+2)*M_sgp + (B+1)*M_geo
    #             + B*M_src + H*f_src*(k_src+e_src)); derivation is inline below.

    for root_id in fixed scan 0 .. H - 1:
        root_boundary = accepted_boundary[root_id]
        root_valid =
            accepted_valid[root_id]
            AND actor/action IDs are valid
            AND action is not No-op

        if root_valid:
            root_request = request with target_boundary=root_boundary
            action_boundary = actor-relative prepared row at root_boundary
            source_view = SOURCE_GRAPH_VIEW(first_source_graph, root_boundary)
            # Flatten the full H × 5 Source-lane axes, compact supported
            # connections/obligations into MAX_REPLAY_RELATIONSHIPS, pack
            # prerequisite/candidate hand slots, and derive ready-play Sources.
            # W_view = O(H*f_src*K_h + R_rel*(C+K_h) + H*C): select the complete
            # nested target-boundary payload, construct fixed compact relationship
            # prerequisites/obligations, and derive per-card ready Sources.
            # Source: src/obl/obl_train/conventions/h_group/history/source_view.py:
            #         source_graph_view, lines 53–288.

            plan = COMPILE_CLUE_ACTION_PLAN(
                action_boundary,
                root_request,
                plan,
                historical actor,
                source_view,
                source_by_transition,
                accepted_action[root_id],
            )
            # O(M_clue) per valid root. This cost is paid even for a non-clue
            # action because the masked compiler pipeline is still invoked.

            early_game = IS_EARLY_GAME(
                boundary,
                root_boundary,
                chronological.actor_candidate_identity_masks,
            )
            # For root r: O(r*K_h*I). The inner inspected-discard work expands
            # K_h hand slots over I identities; the outer prefix has r transitions.

            plan = COMPILE_PLAY_DISCARD_ACTION_PLAN(
                plan,
                action_boundary,
                root_request,
                source_view.relationships,
                chronological.actor_candidate_identity_masks[root_id],
                early_game,
                accepted_action[root_id],
            )
            # O(M_pd) per valid root, including 10*(P-1) sibling clue-context and
            # relationship reductions even when this root action is itself a clue.

            combine every compiler and relationship capacity proof
            # O(1) Boolean combination after the compiler-produced proofs.

    # Fixed outer scan overhead is O(H). At most B valid root bodies contribute
    # O(B*(W_view + M_clue + M_pd)). Actor/action-range and No-op checks can make
    # the actual valid count smaller than B. Early Game adds
    # K_h*I*sum(r=0..B-1, r) = K_h*I*B*(B-1)/2 = O(B^2*K_h*I).

    return PreparedHistory(
        plan=plan,
        historical_roots=all fixed H root descriptors plus valid mask,
        source_graph=first_source_graph,
        source_by_transition=source_by_transition,
        disabled_sources=empty,
        within_capacity=combined proof,
    )
    # Both clue and play/discard compiler routes are invoked for every valid
    # historical root; internal action masks determine which rows are active.
    # Source: src/obl/obl_train/conventions/h_group/history/interpretation.py:
    #         interpret_accepted_actions, lines 317–436.

INSTALL_CLUE_SOURCES(plan, replay, B, transition_capacity=H):
    scan the fixed transition prefix for accepted color/rank clues before B
    # O(H): every topology history slot is tested; only B can be logically prior.
    compact those clues into the full canonical Source capacity
    # O(H+S_src): identify clue slots and construct the fixed Source output prefix.
    build source_by_transition across global T=MAX_TRANSITIONS=89
    # O(T+S_src): initialize T entries and scatter canonical Source rows.
    # H is the selected topology's history bound; T is the separate global
    # archive transition axis. They are not interchangeable.
    return updated plan, reverse index, and capacity proof
    # Source: src/obl/obl_train/conventions/h_group/history/source_graph.py:
    #         install_clue_sources, lines 48–98.

COMPILE_SOURCE_GRAPH(boundary, target_boundary, disabled_sources,
                     source_by_transition, transition_capacity):
    construct fixed-shape chronological Source facts and boundary-projection
    values; physical XLA materialization is not established by source
    # O(M_sg0): construct the complete empty Source-lane facts and broadcast
    # fixed storage for every boundary projection before logical prefix work.
    precompute successful plays as a full (H + 1) × C boundary-prefix table and
    collect literal evidence through the target
    # O((H+1)*C): each boundary/card successful-play prefix entry is constructed.

    seed boundary-projection storage with one initial
    project_source_graph_boundary call over every H × 5 Source lane
    # O(M_sgp): one complete fixed-axis projection before the chronological loop.

    for source_boundary in 0 .. target_boundary - 1:
        project the full padded H × 5 Source-lane arrays at this boundary
        derive effective gotten cards, effective identity domains,
        and blocked Finesse owners
        # O(M_sgp + M_geo) per chronological boundary: one complete projection
        # plus effective-geometry reductions across fixed Source/card/player axes.

        source_in_range = transition's canonical Source ID is valid
        active_source = this transition is a prior clue
                        AND NOT (source_in_range AND Source is disabled)
        # A prior clue without an in-range canonical Source is still active in
        # this graph calculation; this expression mirrors current source.

        prepare clue context for this accepted transition
        if active_source:
            construct its convention Source lanes:
                possible focused identities
                Play Connections and prerequisites
                Direct Play and Good Touch meanings
                obligation and justification facts
        else:
            store empty Source lanes
        # O(M_src) upper bound for context and convention-lane construction in
        # one loop body; active_source selects one branch at runtime.

    # The outer loop has B iterations, so loop work is
    # O(B*(M_sgp+M_geo+M_src)), not O(H*(...)) for a target prefix B.

    project the full padded H × 5 lanes at the final target boundary once more
    derive its effective geometry once more
    # O(M_sgp+M_geo): the final target pair is separate from the B loop calls.
    derive chronological focus/effective-geometry arrays
    flatten H × 5 focus lanes into six typed dependency-node kinds and six
    directed edge families; prerequisite and candidate payloads retain their
    fixed hand-slot widths
    # O(H*f_src*(k_src+e_src)): flatten six node kinds and six edge families.
    return immutable ChronologicalSourceGraph
    # At source level there are B+2 projection calls per graph build: one storage
    # seed, B chronological loop calls, and one final target call. Effective
    # geometry runs B+1 times: once per chronological iteration and once at target.
    # Source: src/obl/obl_train/conventions/h_group/history/source_graph.py:
    #         compile_source_graph, lines 324–552;
    #         _compile_source_node, lines 258–321;
    #         _dependency_rows, lines 178–255.

IS_EARLY_GAME(boundary, target, exact_historical_hand_domains):
    early_game = true
    for transition in 0 .. target - 1:
        # Outer loop has target iterations.
        if early_game AND transition is a discard:
            reconstruct that actor's pre-action hand from its prepared row
            across K_h=MAX_HAND_SIZE hand slots × I identities, classify slots
            whose every exact-supported identity is Trash
            # O(K_h*I) inner work for an inspected discard.
            reconstruct ordinary chop after ignoring gotten/known-Trash cards
            if the discarded card was that chop and was not known Trash:
                early_game = false
        # Non-discard or already-false iterations retain O(1) masked control work;
        # a loose per-call upper is O(target*K_h*I).
    return early_game
    # Historical root r costs O(r*K_h*I). Across B roots:
    # sum(r=0..B-1, r*K_h*I) = K_h*I*B*(B-1)/2 = O(B^2*K_h*I).
    # This scans a growing historical prefix independently for each root.
    # Source: src/obl/obl_train/conventions/h_group/rules/play_discard/early_game.py:
    #         is_early_game, lines 37–127.
```

### 7.5 Mistaken Action fixed point and current-action compilation

```text
CLASSIFY_SELECTED_ACTION(boundary, request, chronological, history,
                         selected_action_id, shape):
    resolution, discarded_work, discarded_fixed_point_capacity =
        RESOLVE_MISTAKEN_ACTIONS(request, history, shape)
    # W_fp(B) = O(L + S_src + 2*H*N_cls + T*N_cls
    #             + p(B)*(H*F + B*X_hist(B) + H*N_cls + W_retract)),
    # with 0 <= p(B) <= B+1. Fixed setup/publication remains when p(B)=0.
    # Current selected classification keeps only the resolution; it discards
    # this fixed-point work ledger and returned capacity Boolean.

    prepared_current = PREPARE_CURRENT_ACTION(
        boundary,
        chronological,
        request,
        history,
        resolution.disabled_sources,
    )
    # O(W_sg(B) + W_view + B*K_h*I): second Source graph, one fixed-shape
    # Source view, and one current Early Game prefix.

    finalized_history = COMPILE_CURRENT_ACTION_PLAN(
        boundary,
        chronological,
        request,
        prepared_current,
        selected_action_id,
    )
    # O(M_clue+M_pd): both masked compiler routes run once for the current action.

    ontic_frame = KnowledgeFrame(
        boundary=request.target_boundary,
        observer=request.perspective_player,
        kind=ONTIC,
    )
    follows, violates = EXACT_SOLVE(
        finalized_history.plan,
        frame_id=ontic_frame,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=resolution.disabled_sources,
        selected-runtime static capacities,
    )
    # X_current(B), derived in §8: one complete current narrow exact solve.
    # finalized_history.within_capacity—including accepted/current compiler and
    # Source-view proofs—is not consulted by current selected classification.
    return FollowViolation(follows, violates)
    # Source: src/obl/obl_train/conventions/h_group/projections/selected.py:
    #         _classify_action_plan, lines 49–96.

RESOLVE_MISTAKEN_ACTIONS(request, history, shape):
    scan the complete Action License table for any positive historical
    Violation license before the current target boundary
    # O(L): this initial possibility test examines every original license row.
    # history.within_capacity from accepted-action compilation and the first
    # Source view is not conjoined into this loop's capacity state.

    disabled_sources = empty
    changed = historical_violation_possible
    within_capacity = true
    pass_limit = min(B + 1, H + 1)
    # O(S_src+H*N_cls) to construct fixed empty Source/proof arrays; the scalar
    # pass bound itself is O(1) to compute and is at most B+1.
    # If historical_violation_possible is false, the loop starts inactive and
    # executes zero bodies. Post-loop stability and empty-proof publication
    # still execute; there is no early return.

    while pass_number < pass_limit AND changed AND within_capacity:
        satisfiable = false[H]
        universally_violating = false[H]
        universal_rule_violations = false[H, number_of_classifiers]
        # O(H*N_cls) fixed structural initialization per pass.

        for root_id in fixed loop 0 .. H - 1:
            scan all F rows of the complete Knowledge Frame table for the root's
            ONTIC frame, even for a padded/invalid root slot
            # O(F) per root; all H roots therefore pay O(H*F) before exact solves.

            if this is a valid accepted historical root and its frame exists:
                exact = EXACT_SOLVE_HISTORICAL(
                    history.plan,
                    frame_id,
                    root_boundary,
                    historical_action_id,
                    disabled_sources,
                    selected-runtime static capacities,
                )
                # X_hist(B) per valid root. At most B roots are valid per pass,
                # giving B*X_hist(B) inside one pass.
                store satisfiability and universal violation proof for root_id
                # O(N_cls) per valid root, lower-order beside the exact solve.

        # One pass visits H root slots and invokes at most B historical exact
        # solves: O(H*F + B*X_hist(B) + H*N_cls).

        proven_roots = roots that are valid, prior to the target, action-valid,
                       within this pass's exact-solver capacity proof,
                       satisfiable, and universally violate the final hierarchy
                       under this pass's Source set
        # O(H): one Boolean proof test per fixed root.

        directly_retracted_nodes = convention/derived-belief Source nodes
                                   owned by proven transitions
        dependent_nodes = propagate retraction through the immutable acyclic
                          Source dependency graph for six fixed passes, each
                          scanning the complete node/edge arrays
        # O(H*f_src*(k_src+e_src)): six is a fixed pass count, while each pass
        # scans every Source-graph node and edge slot.
        scatter affected nodes through global T=89 transition storage
        # O(H*f_src*k_src + T): inspect nodes and reduce into the T-axis buffer.
        map affected transitions across the canonical Source axis and admit
        only valid, nonliteral Source rows
        # O(T+S_src): transition scatter plus canonical Source mapping.

        changed = newly_disabled_sources differs from disabled_sources
        disabled_sources |= newly_disabled_sources
        within_capacity &= all exact/capacity proofs for this pass
        pass_number += 1
        # O(S_src) for changed/growth comparisons and updates, already included
        # in W_retract = O(H*f_src*(k_src+e_src)+T+S_src).

    # The outer loop executes p(B) bodies. Combined fixed-point body cost:
    # O(p(B)*(H*F + B*X_hist(B) + H*N_cls + W_retract)).
    # Historical exact-solve invocations are at most B*p(B), and
    # B*p(B) <= B*(B+1) = O(B^2).

    require that the bounded terminal state is stable for capacity success
    # O(1): the terminal capacity update tests the scalar `changed`; the full
    # S_src disabled-mask comparison already occurred inside each executed pass.
    construct Mistaken Action rows from the final proof snapshot by scanning and
    scattering the fixed H-root, T-transition, and classifier axes
    # O(H*N_cls + T*N_cls): fixed root proofs are scattered into public T rows.
    return final Mistaken Actions, disabled Sources, work, and capacity status
    # The accepted plan and first Source graph stay immutable inside this loop;
    # compile_source_graph is not called in a fixed-point pass.
    # Source: src/obl/obl_train/conventions/h_group/history/fixed_point.py:
    #         _dependent_source_nodes, lines 159–208;
    #         _disable_proven_sources, lines 211–239;
    #         _evaluate_historical_roots, lines 242–333;
    #         resolve_mistaken_actions, lines 336–469.

PREPARE_CURRENT_ACTION(boundary, chronological, request, history,
                       disabled_sources):
    second_source_graph = COMPILE_SOURCE_GRAPH(
        boundary,
        target_boundary=request.target_boundary,
        disabled_sources=disabled_sources,
        source_by_transition=history.source_by_transition,
        transition_capacity=H,
    )
    # W_sg(B): the complete Source graph is rebuilt once with final retractions.
    current_source_view = SOURCE_GRAPH_VIEW(
        second_source_graph, current target boundary
    )
    # W_view = O(H*f_src*K_h + R_rel*(C+K_h) + H*C), for the same fixed view work
    # as a historical root.
    # Flatten H × 5 Source lanes, compact connections and obligations into
    # MAX_REPLAY_RELATIONSHIPS, pack prerequisite/candidate hand slots, and
    # derive ready-play Sources, just as for every historical root view.
    # Source: src/obl/obl_train/conventions/h_group/history/source_view.py:
    #         source_graph_view, lines 53–288.
    current_early_game = IS_EARLY_GAME(
        boundary,
        request.target_boundary,
        chronological.actor_candidate_identity_masks,
    )
    # O(B*K_h*I): one B-transition prefix, separate from the historical sum.
    return history with second_source_graph and disabled_sources,
           current_source_view,
           current_early_game
    # This is the second and final Source-graph build in one selected evaluation.
    # Source: src/obl/obl_train/conventions/h_group/history/interpretation.py:
    #         prepare_current_action, lines 439–483.

COMPILE_CURRENT_ACTION_PLAN(boundary, chronological, request,
                            prepared_current, selected_action_id):
    plan = COMPILE_CLUE_ACTION_PLAN(
        boundary,
        request,
        prepared_current.history.plan,
        current actor,
        prepared_current.source_view,
        prepared_current.history.source_by_transition,
        selected_action_id,
    )
    # O(M_clue), unconditionally invoked for the selected action.

    plan = COMPILE_PLAY_DISCARD_ACTION_PLAN(
        plan,
        boundary,
        request,
        prepared_current.source_view.relationships,
        chronological.current candidate masks,
        prepared_current.early_game,
        selected_action_id,
    )
    # O(M_pd), including the sibling-clue reducer, unconditionally invoked.

    return prepared history with plan and combined capacity proof
    # Both compiler routes are invoked for the sole current selected action.
    # Source: src/obl/obl_train/conventions/h_group/history/interpretation.py:
    #         compile_current_action_plan, lines 486–533.

COMPILE_CLUE_ACTION_PLAN(..., action_id):
    prepare action-local clue context from the observer-safe boundary
    # Included in O(M_clue): fixed C/P/K_h/identity geometry is prepared once.
    run the masked clue compiler pipeline for every call, including non-clue
    actions; clue validity controls which emitted rows survive
    project Play Connections and derive Direct Play and known-Trash facts
    compile physical semantic variants and peer meanings
    append Focused Action Licenses, Good Touch, Save Principle, Tempo,
    optional MCVP, clue-branch Guards, relationship rows, direct outputs,
    Decisions, Provenance, Physical Predicate Sets/references, and
    Follow/Violation licenses
    # O(M_clue): M_clue is the flattened fixed table/card/relation work named in
    # §5; action validity masks rows but does not remove this source-level route.
    return updated plan and all compiler capacity proofs
    # Source: src/obl/obl_train/conventions/h_group/rules/clues/action_plan.py:
    #         compile_clue_action_plan, lines 252–280;
    #         _append_action_local_clue, lines 59–249.

COMPILE_PLAY_DISCARD_ACTION_PLAN(plan, boundary, request, source_relationships,
                                 candidate_masks, early_game, action_id):
    decode action as play, discard, or neither
    # O(1).
    classify current Prompt/Finesse/Play-response relationships
    # O(R_rel*C*I + R_rel*C + K_h): ready-play classification expands every
    # compact relationship's C-card prerequisite mask across I identities;
    # effective-gotten adds an R_rel×C comparison and the final acting-hand
    # projection adds a separate K_h gather.
    # This work is included in M_pd.
    # Source: src/obl/obl_train/conventions/h_group/rules/relationships/responses.py:
    #         _ready_play_slot, lines 36–81; classify_current_relationships,
    #         lines 85–150.

    clue_remains = DIRECT_QUALIFYING_CLUE_REMAINS(
        boundary, request, durable obligations
    )
    # Let M_sib be one sibling clue's fixed context/relationship work. Including
    # once-per-call setup, this call is
    # O(R_rel*(C+P_cap) + 10*(P-1)*M_sib).
    # This reducer is called unconditionally by this route, including when the
    # selected action is itself a clue and play/discard outputs are masked.

    classify Play Response, Prompt Response, Finesse Response,
             Early Game, and Trash-Before-Chop facts
    append their Follow/Violation Action Licenses
    append historical Save-response violation licenses
    # O(M_pd) combined: classification, fixed table scans, license emission,
    # Save-response scan, and the sibling reduction above.
    return updated plan and capacity proof
    # Source: src/obl/obl_train/conventions/h_group/rules/play_discard/plan.py:
    #         append_play_discard_action_plan, lines 179–284.

DIRECT_QUALIFYING_CLUE_REMAINS(boundary, request, obligations):
    derive effective-gotten cards and blocked Finesse owners
    # O(R_rel*(C+P_cap)): effective-gotten compares every relationship with the
    # C-card axis; blocked-owner projection retains the global P_cap axis. The
    # candidate-card lookup itself is one indexed gather per relationship.
    # Source: src/obl/obl_train/conventions/h_group/rules/relationships/obligations.py:
    #         effective_gotten, lines 36–61; unresolved_finesse_owner_mask,
    #         lines 64–76.
    clue_start = 2 * hand_size

    for sibling_action_id in clue_start .. request.noop_action_id - 1:
        prepare that one sibling clue's context
        check information-token, touch, and authority-legality conditions
        derive possible focus, Play Connection, Direct Play, and Save meanings
        mark it qualifying when it is direct, non-Tempo, and has a focus
        # O(M_sib) inner work across fixed card/player/hand/relationship axes.

    # The outer loop runs exactly 10*(P-1) times. Including setup, combined work
    # is O(R_rel*(C+P_cap) + 10*(P-1)*M_sib), not an exact solve and not a
    # sibling action catalogue.

    return whether any sibling qualifying clue exists
    # The exact range length is 10 × (P - 1): 40 in the five-player profiler
    # and 10 in checked-in two-player training. Each iteration constructs clue
    # context and relationship geometry over fixed card/player/hand axes.
    # It reduces to one Boolean; it does not exact-solve a sibling catalogue.
    # Source: src/obl/obl_train/conventions/h_group/rules/clues/availability.py:
    #         direct_qualifying_clue_remains, lines 28–157.
```

### 7.6 One narrow exact solve

`EXACT_SOLVE_HISTORICAL` and the current `EXACT_SOLVE` use the same
`_prepare_action_plan` and `_enumerate_narrow_action` spine. They project
different narrow results from the final fold; historical solving additionally
returns `_prepare_action_plan`'s capacity Boolean, while current classification
discards it.

```text
EXACT_SOLVE(plan, frame_id, root_boundary, selected_action_id,
            disabled_sources, static capacities):
    selected_plan, within_capacity = PREPARE_SELECTED_ACTION_PLAN(
        plan,
        root_boundary,
        selected_action_id,
        disabled_sources,
        static license and predicate capacities,
    )
    # O(S_src + L + L_s*K_h): activate all Sources, scan original licenses,
    # and construct every nested field of the compact selected license table.

    fold, work = ENUMERATE_NARROW_ACTION(
        selected_plan,
        frame_id,
        selected_action_id,
        knowledge_cache_capacity=0,
    )
    # O(W_relevance + W_order + D+G+W_part+N_cls
    #   + N_D*(D+G+32) + J_D*W_sem_max(B)), derived in §8.9. This contains
    # the Decision/Semantic/witness search, not merely one Knowledge Frame solve.

    valid = fold.count > 0
    return valid AND fold.final_follow,
           valid AND fold.final_violation
    # O(1): reduce the already-computed fixed-width fold to two Booleans.
    # The selected operation discards work counters and the
    # PREPARE_SELECTED_ACTION_PLAN capacity Boolean.
    # Source: src/obl/obl_train/conventions/h_group/solver/solve.py:
    #         classify_action_plan, lines 719–749.

EXACT_SOLVE_HISTORICAL(...):
    selected_plan, within_capacity = PREPARE_SELECTED_ACTION_PLAN(...)
    fold, work = ENUMERATE_NARROW_ACTION(..., knowledge_cache_capacity=0)
    # Same O(S_src+L+L_s*K_h + W_relevance+W_order+D+G+W_part+N_cls
    #   + N_D*(D+G+32) + J_D*W_sem_max(B)) spine as the current solve.
    return satisfiable=(fold.count > 0),
           universal per-rule and final Violation proof,
           work and capacity status
    # Source: src/obl/obl_train/conventions/h_group/solver/solve.py:
    #         solve_historical_action_plan, lines 670–708.

PREPARE_SELECTED_ACTION_PLAN(plan, root_boundary, selected_action_id,
                             disabled_sources, static capacities):
    for every row in the full Source table:
        retain literal Sources
        retain nonliteral Sources only when they occur before root_boundary
        and are not disabled
    # O(S_src): one activation predicate per full Source row.

    for every row in the original full Action License table of capacity L:
        selected[row] = row is valid
                        AND row.root_boundary == root_boundary
                        AND row.action_id == selected_action_id
    # O(L): every original license row is tested, irrespective of selected count.

    count all selected rows and validate physical-predicate widths
    # O(L): the count and stored predicate-count width checks scan one scalar
    # field per original row; they do not traverse each predicate payload here.
    compact the selected rows into the fixed narrow license capacity L_s
    # O(L+L_s*K_h): nonzero selection scans L; every scalar/nested compact field
    # is gathered for L_s rows. Combined preparation is
    # O(S_src + L + L_s*K_h).
    # All later exact-solver license work uses L_s, not original L.
    return plan with activated Sources and compacted Action Licenses,
           capacity proof
    # Source: src/obl/obl_train/conventions/h_group/solver/solve.py:
    #         _prepare_action_plan, lines 452–497;
    #         src/obl/obl_train/conventions/h_group/solver/action_licenses.py:
    #         compact_action_licenses, lines 99–190.

ENUMERATE_NARROW_ACTION(plan, frame_id, selected_action_id,
                        knowledge_cache_capacity):
    relevant_mask = RELEVANT_DECISIONS_FOR_ACTION(
        plan, selected_action_id, frame_id
    )
    # O(F + L_s + M_seed + (g+s+v+1)*M_close + G + V_cap + D): one-time
    # reference seeding is distinct from repeated Source/Provenance/Guard closure;
    # early stability can execute fewer than the displayed pass bound.

    compute Decision domain widths across the full Decision axis
    # O(D): one popcount/domain-width operation per full Decision row.
    construct canonical keys by scanning/scattering Sources, Guards, compact
    L_s licenses, Focused Interpretations, Connections, Prerequisites,
    Witnesses, and Identity Restrictions back onto the full Decision axis
    # O(M_key): all ordering-owner reference entries are scanned/scattered.

    for every row in the full Decision table:
        mask irrelevant rows with a sentinel
    # O(D).

    decision_ids = lexicographically sort the complete fixed Decision axis,
                   with domain width first and irrelevant rows last
    # O(D*log D) in a comparison-sort scalar model. The actual XLA sort backend
    # is implementation-dependent; this is not a wall-clock assertion.
    E = count(valid Decision rows selected by relevant_mask)
    # O(D) reduction; only E rows later define search depth.

    root_solver_state = retain the plan's full Decision-domain vector,
                        recompute every Guard, and scan every Decision for
                        consistency
    # O(D+G).
    semantic_partition = COMPILE_SELECTED_SEMANTIC_PARTITION(
        plan, selected_action_id
    )
    # W_part = O(L_s*K_h + Phi_cap + PS_cap*a_clause*a_atom + U_cap).
    # semantic_partition.within_capacity is produced but is not consulted by
    # the narrow selected enumerator.
    fold = empty selected-world fold
    work/cache = empty request-local KnowledgeWorkCache(capacity=0)
    # O(N_cls) for the fold and O(1) zero-row cache payload, excluding future
    # O(D+C) key construction on each cache-wrapper request.

    return DECISION_DFS(
        plan,
        root_solver_state,
        decision_ids,
        E,
        fold and work,
        on_leaf = TRAVERSE_SEMANTIC_CELLS,
    )
    # O(N_D*(D+G+32) + J_D*W_sem_max(B)): N_D search events rebuild fixed state;
    # at most J_D complete assignments invoke Semantic Cell handling, charged at
    # the maximum per-leaf Semantic cost for this exact solve.
    # Source: src/obl/obl_train/conventions/h_group/solver/solve.py:
    #         _enumerate_narrow_action, lines 567–659.
    # Source for canonical key scans:
    #         src/obl/obl_train/conventions/h_group/solver/decision_order.py:
    #         canonical_decision_keys, lines 10–115.

RELEVANT_DECISIONS_FOR_ACTION(plan, selected_action_id, frame_id):
    mark the selected Knowledge Frame and compacted selected Action Licenses
    # O(F+L_s): form active masks on both complete axes.
    scan complete fixed reference arrays from Identity Restrictions,
         Cardinalities, relationships, Witnesses, compact L_s Action Licenses,
         Sources, Guards, and Provenance, including required-Source and
         Provenance-parent slots
    # O(M_seed): one complete initial reference collection. Restriction,
    # Cardinality, relationship, Witness, and license references are not rescanned
    # by every closure pass.

    logical_iteration_bound =
        guard.count + source.count + provenance.count + 1
    # O(1) to form; at most g+s+v+1 closure bodies.

    repeat a monotone full-reference dependency pass until no mask changes
    or logical_iteration_bound is reached:
        Source -> Provenance
        Provenance -> parent Provenance, Guard, and Source
        Guard -> Source
        # One pass processes M_close flattened fixed Source/Provenance/Guard
        # entries and complete-mask comparisons. The logical iteration bound is
        # not the same thing as fixed table width.
        # Inner pass O(M_close); outer bound g+s+v+1; combined worst case
        # O(M_close*(g+s+v+1)).

    add Decisions referenced by active Guards and Provenance
    # O(G+V_cap+D): scan references and mask the full Decision axis.
    return valid relevant Decision mask over the full Decision table
    # Total O(F+L_s+M_seed+(g+s+v+1)*M_close+G+V_cap+D).
    # Source: src/obl/obl_train/conventions/h_group/solver/decisions.py:
    #         _scoped_relevant_decisions, lines 55–261;
    #         relevant_decisions_for_action, lines 264–286.
```

### 7.7 Decision search and Semantic Cell traversal

```text
DECISION_DFS(plan, root_state, sorted_decision_ids, E, aggregate, on_leaf):
    if E == 0:
        return on_leaf(root_state, aggregate)
        # One W_sem_leaf(B, root) call; there is no Decision-tree multiplier.

    initialize fixed-depth cursor, trail domains, and current Solver State
    # O(D): cursor/trail/domain vectors use the full Decision capacity.

    while root search is active:
        decision_id = sorted_decision_ids[current_depth]
        find the next set bit in that Decision's at-most-32-value domain
        # O(32) per event: source constructs/tests the complete 32-bit value axis.

        if a value remains:
            save cursor and trail domain for this depth
            child = NARROW_DECISION(current_state, decision_id, chosen_bit)
            # NARROW_DECISION updates one row in the current full Decision-domain
            # vector, then recomputes every Guard status and scans all Decision
            # rows for consistency. It does not reset other domains to originals.
            # O(D+G) per choice: D-row consistency plus all G Guard statuses.

            if this is the final relevant Decision:
                aggregate = on_leaf(child, aggregate)
                # Source invokes the leaf reducer even for an inconsistent final
                # choice. The base Knowledge wrapper runs; consistency later
                # makes the result unsatisfiable and prevents verified cells.
                # One leaf-local W_sem_leaf(B, ell) per complete assignment, at
                # most J_D times; leaf domains can give different Semantic costs.
            else if child is consistent:
                descend to the next Decision depth with the child state
        else:
            if at root:
                mark the search complete
            else:
                restore the parent's trailed Decision domain
                rebuild the parent's complete Solver State and Guard statuses
                continue at the parent's next value
                # O(D+G) per non-root backtrack event.

    return aggregate
    # N_D = 1 + sum_i product_{j<=i} d[j] bounds prefix/choice events up to a
    # constant backtrack factor; J_D=product_i d[i] bounds leaf calls. Combined:
    # O(N_D*(D+G+32) + J_D*W_sem_max(B)). Since d[i]<=32, N_D is O(32^E)
    # loosely. W_sem_max(B) is the maximum of the leaf-local
    # W_sem_leaf(B, ell) costs.
    # Source: src/obl/obl_train/conventions/h_group/solver/decisions.py:
    #         _advance_sequential_search, lines 390–568;
    #         run_selected_decision_search, lines 589–652;
    #         src/obl/obl_train/conventions/h_group/solver/state.py:
    #         restore_solver_state, lines 90–110;
    #         narrow_decision, lines 113–137.

COMPILE_SELECTED_SEMANTIC_PARTITION(plan, selected_action_id):
    scan all L_s compact Action Licenses × their fixed predicate width for
    direct physical predicates
    # O(L_s*K_h).
    walk the full Predicate Formula capacity in reverse to discover referenced
    Physical Predicate Sets
    # O(Phi_cap + L_s): every Formula slot is visited even if the logical prefix
    # or selected formula set is smaller.
    expand referenced sets across full set × clause × atom payload axes
    # O(PS_cap*a_clause*a_atom).
    flatten relevant predicate atoms into U logical rows within constructed
    capacity U_cap, each containing
        (Stable Card ID, Identity Mask)
    compact them into a fixed SemanticPartition
    # O(U_cap): count/compact/mask the full constructed partition axis.
    return partition, logical count U, and capacity proof
    # Source: src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:
    #         compile_selected_semantic_partition, lines 320–373.

TRAVERSE_SEMANTIC_CELLS(plan, frame_id, decision_state,
                        semantic_partition, fold, work):
    base_solution, work = SOLVE_KNOWLEDGE_FRAME_CACHED(
        plan, frame_id, decision_state, work
    )
    # W_KS_cached(B): zero cache rows force full D+C key work and a full Knowledge
    # solve on every Decision leaf, including inconsistent final leaves.
    # Selected runtime cache width is zero, so this call cannot hit a retained
    # frame-cache row even though it uses the cache-shaped wrapper.

    scan every one of the U_cap constructed partition rows and scatter membership
    over all C Stable Cards
    # O(U_cap+C): scan/compact partition rows and construct the C-card membership.
    referenced_cards = compact distinct valid Stable Cards named by U rows
    R = number of referenced_cards

    if base_solution is unsatisfiable:
        return unchanged fold and work
        # O(1) control after W_KS_cached(B); no Semantic Cell DFS for this leaf.

    if R == 0:
        verify the single unpartitioned candidate below
        # Exactly one complete combination, Q=1, with no multi-card traversal.
    else:
        perform depth-first traversal over referenced_cards:
            card = referenced_cards[depth]

            on every search event:
                test whether this card has an unvisited feasible identity
                choose the argmax representative identity value
                # O(I) per event for the fixed identity bit axis.
                cell = scan all U logical partition rows to compute the maximal
                       subset for which every predicate has the same truth
                # The U-row cell computation occurs even on the exhausted event
                # that subsequently backtracks with no remaining identity.
                # O(U) per event. With N_Q_event traversal bodies, combined
                # cursor/cell work is O(N_Q_event*(I+U)). This includes exhausted
                # cursor/backtrack bodies, not only chosen Semantic Cells.

                if an identity remains:
                    mark every identity in that cell visited together
                    if this is the final referenced card:
                        VERIFY_SEMANTIC_CELL(representative assignment)
                        # One verification per complete cell combination; at most
                        # Q=product_i q[i] <= I^R calls.
                    else:
                        descend to the next referenced card
                else:
                    backtrack

    return fold and work after every distinct Semantic Cell combination
    # W_sem_leaf(B, ell) = O(W_KS_cached(B) + U_cap + C
    #   + N_Q_event[ell]*(I+U)
    #   + Q[ell]*(U + W_KS_cached(B) + W_witness(B) + W_fold)).
    # Source: src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:
    #         _semantic_cell_for_card, lines 389–421;
    #         traverse_semantic_cells, lines 469–660.

VERIFY_SEMANTIC_CELL(representative_assignment):
    physical_cell_domains = start from base_solution.identity_domains
    # O(C) to seed/carry the full Stable Card domain vector.
    for every one of the U logical rows in the selected Semantic Partition:
        on that row's Stable Card, retain either the predicate mask or its
        complement according to the representative assignment
    # O(U): one partition refinement per logical predicate row.

    constrained_solution, work = SOLVE_KNOWLEDGE_FRAME_CACHED(
        plan,
        frame_id,
        decision_state,
        work,
        assumed_identity_domains=physical_cell_domains,
    )
    # W_KS_cached(B): zero cache capacity forces D+C key work and a constrained
    # full solve.

    verified = decision_state is consistent
               AND constrained_solution is satisfiable
               AND FIND_ONE_PHYSICAL_WITNESS(
                       plan, frame_id, decision_state, constrained_solution
                   )
    # W_witness(B) worst case. The function call is evaluated unconditionally
    # before bitwise Boolean conjunction; an unsatisfiable solution initializes
    # the witness loop as done, so it executes zero search bodies.

    if verified:
        fold = FOLD_SELECTED_SEMANTIC_CELL(
            fold,
            plan,
            frame_id,
            decision_state,
            constrained_solution.identity_domains,
            selected_action_id,
        )
        # W_fold per verified cell.
    return fold and updated work
    # Source: src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:
    #         _physical_semantic_partition, lines 424–466;
    #         traverse_semantic_cells.retain_candidate, lines 516–560.
```

### 7.8 Knowledge solving, witness search, cardinalities, and copy matching

```text
SOLVE_KNOWLEDGE_FRAME(plan, frame_id, decision_state, optional assumptions):
    domains, card_valid, nonempty = PREPARE_KNOWLEDGE_DOMAINS(
        plan, frame_id, decision_state, optional assumptions
    )
    # W_domains, derived below: restrictions, Provenance/predicate truth,
    # relationship-table passes, and the Connection package fixed point.
    domains, cardinalities_consistent = PROPAGATE_CARDINALITIES(
        plan, frame_id, domains, decision_state
    )
    # W_card(B) <= O(Z*C^2*I) = O((B+1)*C^2*I^2), because Z=(B+1)*I.
    copy_solution = ENFORCE_EXACT_COPY_FEASIBILITY(domains, card_valid)
    # W_match = O(C^4 + C^3 + C^2*I). Under standard-deck geometry I<=C this is
    # dominated by C^4, but the full multivariate expression is retained.
    return copy_solution with satisfiable &=
        decision_state.consistent AND nonempty AND cardinalities_consistent
    # W_KS_direct(B) = O(W_domains + W_card(B) + W_match).
    # Source: src/obl/obl_train/conventions/h_group/solver/knowledge.py:
    #         solve_knowledge_frame, lines 34–85.

SOLVE_KNOWLEDGE_FRAME_CACHED(...):
    construct a key from frame, all Decision domains, consistency,
                         assumed_card_id, assumed_identity_mask,
                         and all-card assumed identity domains
    # O(D+C): hash the full Decision-domain and assumed-card vectors.
    look up a complete frame result
    # O(cache_capacity*(D+C)) generally; selected cache capacity is zero, so no
    # retained rows are compared and a hit is impossible.
    if hit:
        return it
    else:
        prepare Knowledge domains
        look up the cardinality fixed point
        # The miss path constructs a second D+C cardinality-cache key. This is
        # another constant copy of O(D+C), not a different asymptotic factor.
        on a miss, propagate cardinalities
        enforce exact copy feasibility
        publish complete answers when cache capacity permits
        return result and work counters
        # On every selected-runtime miss:
        # W_KS_cached(B) = O(D+C+W_domains+W_card(B)+W_match).
        # Zero capacity removes row comparisons/hits, not either full key hash.
    # In the selected runtime, both frame and cardinality cache axes have zero
    # rows, so lookups cannot hit and stores cannot retain a result.
    # Source: src/obl/obl_train/conventions/h_group/solver/knowledge.py:
    #         solve_knowledge_frame_cached, lines 88–291;
    #         src/obl/obl_train/conventions/h_group/solver/capacities.py:
    #         CacheShape, lines 80–90 and 225–249.

PREPARE_KNOWLEDGE_DOMAINS(plan, frame_id, decision_state, assumptions):
    initialize every Stable Card domain to all I identities
    initialize every Stable Card as absent from this frame
    # O(C): identities are packed bits, so initialization is one scalar per card.

    for row in 0 .. identity_restrictions.count - 1:
        test frame, validity, Guard, Source, and card ownership
        when the row applies, intersect that card with the row's mask and mark
        the card present
        # O(1) explicit scalar work per row; IR logical rows give O(IR).

    intersect optional one-card and all-card assumed domains
    # O(C): the all-card assumption vector is always combined across C entries.

    evaluate logical Provenance rows in topological order, including parent,
    Guard, Source, and frame-boundary predicates
    # O(V_cap + V*a_prov): initialize the full mask and inspect up to four
    # parents for each of V logical rows.
    evaluate the full Physical Predicate Set payload once for Connection
    conjunctions, then evaluate the full payload again inside formula truth
    because this path supplies no precomputed set truth; evaluate every logical
    Predicate Formula row in topological order
    # O(2*PS_cap*a_clause*a_atom + Phi_cap + Phi): full set payload twice; Formula
    # truth zero-initializes full Phi_cap outputs, then evaluates Phi logical rows.
    prepare full Play Connection/Prerequisite activation and owned-slot payloads
    # O(Pre_cap + Conn_cap*K_h): all prerequisite rows and fixed owned slots are
    # processed before the later logical relation loops.
    scan logical Play Connection, Play Prerequisite, and Witness rows and apply
    their active identity relations
    # O(N_conn + N_pre + N_wit), after full activation arrays are prepared.
    construct full-capacity Connection × Connection same-package grouping
    # O(Conn_cap^2 + Conn_cap*K_h*C): pairwise grouping plus prerequisite/card
    # support payload construction.

    propagate equivalent disjunctive Play Connection package groups for at most
    C × I passes:
        in each pass visit every logical Connection group candidate
        compare group support across Connection and Stable Card axes
        # Inner group O(Conn_cap*C); one pass O(N_conn*Conn_cap*C);
        # at most C*I passes combine to O(N_conn*Conn_cap*C^2*I).

    return domains, card-valid mask, and whether every valid domain is nonempty
    # W_domains = O(C + IR + V_cap + V*a_prov
    #   + 2*PS_cap*a_clause*a_atom + Phi_cap+Phi + Pre_cap+Conn_cap*K_h
    #   + N_conn+N_pre+N_wit
    #   + Conn_cap^2 + Conn_cap*K_h*C + N_conn*Conn_cap*C^2*I).
    # Source: src/obl/obl_train/conventions/h_group/solver/propagation.py:
    #         _play_connection_package_relations, lines 65–184;
    #         _apply_identity_relations, lines 236–481;
    #         prepare_knowledge_frame_domains, lines 484–551.

PROPAGATE_CARDINALITIES(plan, frame_id, domains, decision_state):
    changed = true
    consistent = true
    pass_number = 0

    while pass_number < C * I AND changed AND consistent:
        # Outer loop executes r_card <= C*I passes.
        start_domains = domains

        for row in 0 .. plan.cardinalities.count - 1:
            unconditionally gather and scan all C member-card slots
            possible = members whose domains intersect row.identity_mask
            definite = members whose domains are subsets of that mask
            compute whether row validity, frame, Guard, and Source make it apply
            unconditionally execute the C-member update loop, masking effects
            # O(C) inner row work: two C-member reductions plus a C-member update.

            if the row applies:
                fail if definite_count > maximum or possible_count < minimum
                if definite_count == maximum:
                    remove this mask from every other possible member
                if possible_count == minimum:
                    require this mask for every possible member

        # Z logical rows × O(C) inner work = O(Z*C) for one complete pass.

        changed = domains differ from start_domains
        consistent &= every entry in start_domains is nonempty
        # O(C) per pass, absorbed by O(Z*C) when Z>=1.
        # Current source checks the pre-pass matrix. A domain first emptied by
        # this pass is therefore noticed on the following changed pass.
        pass_number += 1

    return domains, consistent, number of passes
    # Worst case O((C*I)*(Z*C)) = O(Z*C^2*I). Current Z=(B+1)*I, so this is
    # O((B+1)*C^2*I^2). This is a loose pass-bound result, not measured work.
    # Source: src/obl/obl_train/conventions/h_group/solver/cardinality.py:
    #         propagate_cardinalities, lines 20–116.

ENFORCE_EXACT_COPY_FEASIBILITY(identity_domains, card_valid):
    matching, satisfiable, compatible = COMPLETE_COPY_ASSIGNMENT(
        identity_domains, card_valid
    )
    # O(C^4): derived in COMPLETE_COPY_ASSIGNMENT below.

    construct copy-slot alternating edges from the complete matching
    reachability = alternating edges plus identity relation
    # O(C^2): construct full slot×slot matrices.
    for pivot in 0 .. C - 1:
        update the complete C × C reachability matrix through this pivot
        # Floyd–Warshall-style transitive closure.
        # Inner pivot O(C^2); C pivots combine to O(C^3).

    retain each card-to-copy-slot edge exactly when it can occur in a complete
    assignment through a free-slot path or an alternating repair cycle
    merge supported copy slots back into supported physical-identity masks
    # O(C^2 + C^2*I): slot support and card×identity×slot reduction.
    return satisfiability and exactly supported card/identity domains
    # Total O(C^4 + C^3 + C^2*I); its complete-assignment feasibility component
    # is O(C^4), not O(C^3).
    # Source: src/obl/obl_train/conventions/h_group/solver/matching.py:
    #         enforce_copy_feasibility, lines 203–288.

COMPLETE_COPY_ASSIGNMENT(identity_domains, card_valid):
    expand each physical identity into its standard-deck copy slots
    compatible[card, slot] = card's domain contains slot's identity
    # O(C^2): C cards × C standard-copy slots.
    matching = all copy slots unmatched

    for card in 0 .. C - 1:
        if card is valid:
            matching, found = AUGMENT_MATCHING(compatible, matching, card)
            # O(C^3) per valid card in the loose fixed-axis model below.
            satisfiable &= found

    # Outer loop has C card slots. C × O(C^3) = O(C^4), plus O(C^2)
    # compatibility construction. Invalid cards select an inert branch, but the
    # worst case has all C cards valid.

    return matching, satisfiable, compatible
    # Source: src/obl/obl_train/conventions/h_group/solver/matching.py:
    #         _complete_copy_assignment, lines 150–190.

AUGMENT_MATCHING(compatible, matching, start_card):
    initialize alternating-path BFS frontier at start_card
    # O(C) initialization.

    for breadth_layer in 0 .. C - 1:
        inspect the full card × copy-slot compatibility matrix from the frontier
        # O(C^2) per breadth layer.
        record newly reached slots and displaced cards
        retain the first reachable free slot, if one exists

    # C layers × O(C^2) edge work = O(C^3).

    for reverse_path_step in 0 .. C - 1:
        follow recorded parent links and flip the augmenting path
        # O(1) per step; C steps add O(C), lower than the BFS.

    return updated matching and whether a free slot was reached
    # One augmentation is O(C^3), not the complete-assignment matcher's O(C^4).
    # Source: src/obl/obl_train/conventions/h_group/solver/matching.py:
    #         _augment_matching, lines 41–147.

FIND_ONE_PHYSICAL_WITNESS(plan, frame_id, decision_state,
                          constrained_solution):
    push constrained exact-supported domains at witness depth 0
    # O(C^2) initialization: the bounded stack owns C+1 depth rows, each with
    # C card domains; the branch-card and remaining-value stacks add O(C).

    while no witness found and root search not exhausted:
        when entering a node:
            count identities in every valid card domain
            choose the narrowest domain having more than one identity (MRV)
            # O(C): packed population counts, ambiguity tests, and argmin scan
            # every Stable Card slot. This is minimum-remaining-values ordering.
            if no card is ambiguous:
                return true
                # O(1) after the O(C) node-entry scan; this is the first witness.

        otherwise try the next identity of the chosen card:
            fix that card to one identity
            # O(I+C): choose one of I identity bits and construct the C-card
            # child/propagation vectors.
            rerun PROPAGATE_CARDINALITIES
            # W_card(B) <= O(Z*C^2*I) for this attempted branch.
            rerun COMPLETE_COPY_ASSIGNMENT feasibility
            # O(C^4): this calls the complete-copy-assignment feasibility
            # matcher but not the additional O(C^3) alternating-reachability
            # support closure.

            if the child is feasible and nonempty:
                push it and choose the next MRV card
            else:
                reject it and try the next identity
            # O(C) state-stack updates; lower order than propagation/matching.

        backtrack when a node exhausts its identities
        # O(1) scalar index/control update for one exhausted depth.

    return false when the root exhausts
    # The search stops at the first complete physical witness; it does not
    # enumerate all complete physical assignments.
    # With N_W <= 1 + sum(i=1..C, I^i), node/edge events are O(N_W) up to a
    # constant factor. A loose worst-case scalar bound is therefore
    # W_witness(B) = O(C^2 + N_W*(C + I + W_card(B) + C^4)) =
    # O(I^C*((B+1)*C^2*I^2 + C^4)) after substituting the loose current bounds.
    # This is a finite pessimistic ceiling, not a measured event count or a
    # claim that Turn 0 traversed the complete tree.
    # Source: src/obl/obl_train/conventions/h_group/solver/knowledge.py:
    #         has_feasible_frame_candidate, lines 294–487.

FOLD_SELECTED_SEMANTIC_CELL(fold, plan, frame_id, decision_state,
                            supported_domains, selected_action_id):
    evaluate all Physical Predicate Set rows across their fixed clause/atom
    payloads
    # O(PS_cap*a_clause*a_atom): every set/clause/atom slot is evaluated.
    evaluate logical Predicate Formula rows in topological order
    # O(Phi_cap+Phi): zero-initialize full possible/proven outputs, then perform
    # one constant-arity evaluation for every logical Formula row; physical-set
    # truth is reused here rather than recomputed.
    process the full compact L_s Action License axis and each row's fixed
    required-Source/direct-predicate/predicate-set widths against:
        Guards, Sources, required Sources, Decisions,
        physical predicates, predicate sets, and formulas
    # O(L_s*K_h): the compact solver table has L_s fixed rows and each nested
    # prerequisite/predicate/reference width is at most K_h in this path.
    scatter positive and negative Follow/Violation facts by classifier
    # O(L_s+N_cls): two full-license scatters for each of two license kinds,
    # plus fixed classifier result axes; the L_s term is already within
    # O(L_s*K_h) when K_h>=1.
    apply Violation-over-Follow hierarchy precedence
    # O(N_cls): reduce the full classifier axis.
    fold this verified cell into existential/universal selected truth
    # O(N_cls): update the retained classifier mask and scalar final facts.
    return updated fold
    # W_fold = O(PS_cap*a_clause*a_atom + Phi_cap+Phi + L_s*K_h + N_cls).
    # Source: src/obl/obl_train/conventions/h_group/solver/activation.py:
    #         activate_selected_action_licenses, lines 421–507;
    #         src/obl/obl_train/conventions/h_group/solver/predicates.py:
    #         physical_predicate_set_truth, lines 141–192;
    #         predicate_formula_truth, lines 208–309;
    #         src/obl/obl_train/conventions/h_group/solver/hierarchy.py:
    #         reduce_hierarchy, lines 22–41;
    #         src/obl/obl_train/conventions/h_group/solver/fold.py:
    #         fold_selected_semantic_cell, lines 56–91.
```

## 8. Per-step scalar-work complexity

This section collects the local bounds derived inline in §7. Every expression is
scalar-work Big-O under §5's vocabulary, not a prediction of elapsed JAX/XLA
time. Terms are deliberately left unsimplified when that preserves an important
distinction between fixed capacity, logical prefix, and search multiplicity.

### 8.1 Observer projection and fixed-width preparation

Let one prepared actor-row cost be:

```text
W_actor = O(C*I + C*K_h + P_cap*K_h*I + P_cap*K_h + C + I)
```

The all-boundary actor `vmap` has exactly `A_b = 90` fixed mapped rows,
irrespective of `B`, so its scalar work is `O(A_b*W_actor)`. The separate observer-projection
construction creates the historical boundary × fixed-player × card domain at
`O(A_b*P_cap*C)` and masks/copies heterogeneous fixed archive fields represented
by `M_arch`. The final evidence-feasibility reduction adds `O(C*I)`. Therefore:

```text
W_obs = O(M_arch
          + A_b*P_cap*C
          + A_b*(C*I + C*K_h + P_cap*K_h*I
                 + P_cap*K_h + C + I)
          + C*I)
```

This is fixed-width preparation, not a scan of only `B` prior actions. The live
two-player training topology still uses `P_cap = 5` in the archive and these
projection arrays. Sources:
`src/obl/obl_train/conventions/h_group/replay/projection.py:build_observer_projection`,
lines 228–358;
`src/obl/obl_train/conventions/h_group/replay/preparation.py:_prepare_projected_boundary`,
lines 196–378; and
`src/obl/obl_train/conventions/h_group/replay/copy_evidence.py:known_duplicate_identity_mask`,
lines 62–107.

### 8.2 Literal plan construction and chronological Knowledge

The literal compiler first constructs the complete 17-table value, represented
by `M_plan`. It then explicitly processes `F*C` Frame/card restriction
opportunities, constructs a fixed `IR_cap` result, builds the full `D` Decision
axis, and broadcasts `C` member slots across `Z_cap` Cardinality rows:

```text
W_plan = O(M_plan + F*C + IR_cap + D + Z_cap*C)
```

The root Solver State costs `O(D+G)`. Chronological output storage has the
fixed `H+1` boundary axis, while its `_map_valid_prefix` solver loop has exactly
`B+1` represented boundaries. The already-computed current row is reused in
that loop, so the complete operation performs exactly one current direct
Knowledge solve plus `B` historical direct solves: exactly `B+1` direct solves,
not `H+1` solves. Thus:

```text
W_chron(B) = W_plan
             + O(D + G + H*K_h + B*K_h)
             + (B+1)*W_KS_direct(B)
```

`W_KS_direct(B)` is derived in §8.7. This invocation count is a source-established
fact; the cost of individual solves can differ by frame values even though the
same upper expression applies. Sources:
`src/obl/obl_train/conventions/h_group/solver/plan_compilation.py`, lines
76–267, and
`src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_chronological_knowledge`,
lines 161–314.

### 8.3 First Source graph and the fixed `H`-slot historical scan

Installing clue Sources and the transition reverse index costs:

```text
W_install_sources = O(H + S_src + T)
```

One Source-graph build has `B+2` complete boundary-projection calls: one storage
seed, `B` chronological iterations, and one final target projection. Effective
geometry is derived for the `B` chronological iterations and final target, so
it runs `B+1` times. The chronological body also pays `M_src` at each of its
`B` iterations. The successful-play prefix and final dependency arrays retain
fixed topology axes:

```text
W_sg(B) = O(M_sg0
            + (H+1)*C
            + (B+2)*M_sgp
            + (B+1)*M_geo
            + B*M_src
            + H*f_src*(k_src+e_src))
```

The accepted-action interpreter then executes a fixed `H`-slot `lax.scan`.
Every slot pays fixed control/mask overhead, but at most `B` roots enter the
compiler branch. Each valid body pays one `W_view`, one masked clue compiler,
one masked play/discard compiler, and an Early Game prefix scan. Consequently:

```text
W_history(B) = O(H + S_src + T
                 + W_sg(B)
                 + B*(W_view + M_clue + M_pd)
                 + K_h*I*B*(B-1)/2)
```

The distinction is:

```text
fixed scan slots                 = H
maximum active compiler bodies  = B
```

It is not valid to replace the `H` structural scan with `B`, nor to charge an
exact solve to this history-compilation scan. The Action family does not skip a
compiler route: both clue and play/discard compiler pipelines are invoked for
each valid root, with masks controlling emitted rows. Sources:
`src/obl/obl_train/conventions/h_group/history/source_graph.py:install_clue_sources`,
lines 48–98, and `compile_source_graph`, lines 324–552;
`src/obl/obl_train/conventions/h_group/history/interpretation.py:interpret_accepted_actions`,
lines 317–436.

### 8.4 Early Game triangular prefix work and sibling clues

For historical root `r`, `is_early_game` scans transitions `0..r-1`. In the
loose path where every inspected iteration performs discard classification,
one transition expands `K_h` hand slots over `I` identities:

```text
one historical root r  = O(r*K_h*I)
```

Across roots `r = 0..B-1`:

```text
sum(r=0..B-1, r*K_h*I)
  = K_h*I * sum(r=0..B-1, r)
  = K_h*I * B*(B-1)/2
  = O(B^2*K_h*I)
```

The current action separately scans one prefix of length `B`, adding
`O(B*K_h*I)`. These are upper bounds: non-discard iterations and a previously
cleared Early Game flag take cheaper masked branches. Source:
`src/obl/obl_train/conventions/h_group/rules/play_discard/early_game.py:is_early_game`,
lines 37–127.

Each play/discard compiler route also calls `direct_qualifying_clue_remains`.
Its once-per-call setup is `O(R_rel*(C+P_cap))`; its loop has exactly
`10*(P-1)` sibling clue IDs and costs `M_sib` per candidate:

```text
W_siblings = O(R_rel*(C+P_cap) + 10*(P-1)*M_sib)
```

This is fixed sibling-clue semantic/context work. It is not a sibling exact
solve and does not enumerate an all-action catalogue. Source:
`src/obl/obl_train/conventions/h_group/rules/clues/availability.py:direct_qualifying_clue_remains`,
lines 28–157.

### 8.5 Mistaken Action fixed point

The initial historical-Violation-possible test scans all `L` original Action
Licenses. Fixed setup allocates Source/proof axes even if the loop never starts,
and final publication scans the fixed root/classifier and global transition
axes. Let:

```text
W_retract = O(H*f_src*(k_src+e_src) + T + S_src)
```

One executed pass has:

```text
fixed Frame lookup across all root slots       O(H*F)
at most B historical exact solves              O(B*X_hist(B))
fixed proof arrays/storage                      O(H*N_cls)
Source dependency propagation/retraction        O(W_retract)
```

Therefore, for the actual loop-body count `p(B)`:

```text
W_fp(B) = O(L
            + S_src
            + 2*H*N_cls
            + T*N_cls
            + p(B)*(H*F
                    + B*X_hist(B)
                    + H*N_cls
                    + W_retract))
```

The loop can execute zero bodies. Source proves:

```text
0 <= p(B) <= B+1
historical exact-solve invocations <= B*p(B)
                                     <= B*(B+1)
                                     = O(B^2)
```

`B*p(B)` is a maximum invocation count, not a claim that every pass actually
solves all `B` roots: historical-root validity and ONTIC-frame existence gate
individual invocations. A failed capacity proof affects pass/result state and
can prevent a later outer pass; it does not suppress the already-gated solve in
the current root body. Conversely, the fixed `H*F`, proof, and retraction
overhead remains in every pass even when fewer roots are solved. The Source
graph is not rebuilt within a pass; the immutable first graph supplies the
dependency edges throughout the fixed point. Sources:
`src/obl/obl_train/conventions/h_group/history/fixed_point.py:_evaluate_historical_roots`,
lines 242–333; `_dependent_source_nodes`, lines 159–208;
`_disable_proven_sources`, lines 211–239; and `resolve_mistaken_actions`, lines
336–469.

### 8.6 Current-action preparation outside the fixed point

After the fixed point terminates, current preparation rebuilds the complete
Source graph once with the final disabled-Source mask, selects one fixed-shape
Source view, scans the current `B`-transition Early Game prefix, and invokes
both current compiler routes:

```text
W_current_prepare_compile(B)
  = O(W_sg(B)
      + W_view
      + B*K_h*I
      + M_clue
      + M_pd)
```

This is the second Source-graph construction in a selected-action evaluation.
There are exactly two builds in the source-level call path—one before accepted
historical meanings and one after Mistaken Action resolution—not one build per
fixed-point pass. Sources:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:prepare_current_action`,
lines 439–483, and `compile_current_action_plan`, lines 486–533.

### 8.7 One Knowledge Frame solve

Knowledge-domain preparation has the following loose scalar upper bound:

```text
W_domains = O(C
              + IR
              + V_cap + V*a_prov
              + 2*PS_cap*a_clause*a_atom
              + Phi_cap + Phi
              + Pre_cap + Conn_cap*K_h
              + N_conn + N_pre + N_wit
              + Conn_cap^2
              + Conn_cap*K_h*C
              + N_conn*Conn_cap*C^2*I)
```

The final term comes from at most `C*I` Connection-package fixed-point passes;
each pass visits `N_conn` logical group candidates and compares a
`Conn_cap*C` support payload. The Formula term includes full `Phi_cap`
zero-initialization as well as the logical `Phi` traversal. These are upper
bounds over current fixed-shaped relation implementations, not proof that each
term becomes a separately materialized kernel. Source:
`src/obl/obl_train/conventions/h_group/solver/propagation.py:_play_connection_package_relations`,
lines 65–184; `_apply_identity_relations`, lines 236–481; and
`prepare_knowledge_frame_domains`, lines 484–551.

For Cardinality propagation, one logical row scans and potentially updates all
`C` member slots, so one pass costs `O(Z*C)`. The bounded fixed point performs
at most `C*I` passes:

```text
W_card(B) <= O((C*I)*(Z*C))
           = O(Z*C^2*I)
```

The current literal compiler gives `Z = (B+1)*I`, hence:

```text
W_card(B) <= O((B+1)*C^2*I^2)
```

This is a loose pass ceiling; early stability or inconsistency reduces the
actual pass count. Source:
`src/obl/obl_train/conventions/h_group/solver/cardinality.py:propagate_cardinalities`,
lines 20–116.

The exact-copy matcher has a separate derivation that must not be collapsed to
`O(C^3)`:

```text
one augmenting-path call:
    C breadth layers * O(C^2) full edge work per layer = O(C^3)

complete assignment:
    up to C valid-card augmentations * O(C^3)          = O(C^4)

exact support after one complete match:
    C reachability pivots * O(C^2) matrix update       = O(C^3)
    card/copy/identity support reduction               = O(C^2*I)
```

Therefore:

```text
W_match = O(C^4 + C^3 + C^2*I)
```

With standard-deck geometry `I <= C`, `C^4` dominates, but the multivariate
expression is retained. Sources:
`src/obl/obl_train/conventions/h_group/solver/matching.py:_augment_matching`,
lines 41–147; `_complete_copy_assignment`, lines 150–190; and
`enforce_copy_feasibility`, lines 203–288.

A direct chronological solve and a selected exact-solver cache-wrapper request
therefore differ:

```text
W_KS_direct(B)
  = O(W_domains + W_card(B) + W_match)

W_KS_cached(B)
  = O(D + C + W_domains + W_card(B) + W_match)
```

The selected cache capacity is zero, so every cached request misses. Zero rows
remove retained-row comparisons and hits, but they do not remove the full
Decision/card key hashing performed by both the frame and Cardinality cache
keys. Sources:
`src/obl/obl_train/conventions/h_group/solver/knowledge.py:solve_knowledge_frame`,
lines 34–85, and `solve_knowledge_frame_cached`, lines 88–291;
`src/obl/obl_train/conventions/h_group/solver/cache.py`, lines 612–621.

### 8.8 Physical witness search

The witness search allocates a `(C+1) × C` bounded domain stack, so setup is
`O(C^2)`. It branches on the narrowest ambiguous card. At one identity attempt
it performs `O(C+I)` control/vector work, reruns `W_card(B)`, and runs complete
assignment feasibility at `O(C^4)`. It does not run the additional exact-support
reachability closure inside each witness branch.

For the deliberately loose attempted-child/tree-size scale
`N_W <= 1 + sum(i=1..C, I^i) = O(I^C)`, the total enter, choice, exhausted,
and backtrack loop-body count is `O(N_W)`. Therefore:

```text
W_witness(B)
  = O(C^2 + N_W*(C + I + W_card(B) + C^4))

  <= O(I^C*((B+1)*C^2*I^2 + C^4))
```

The search stops on the first complete singleton witness and prunes infeasible
children. This ceiling does not establish the number of witness events used by
any measured turn. Source:
`src/obl/obl_train/conventions/h_group/solver/knowledge.py:has_feasible_frame_candidate`,
lines 294–487.

### 8.9 Relevance, ordering, Semantic Cells, and one exact solve

Before search, one exact solve activates all Source rows, scans the original
full license table, and constructs the compact selected table:

```text
W_selected_plan = O(S_src + L + L_s*K_h)
```

Selected relevance has a one-time seed scan and a different repeated closure
pass:

```text
W_relevance = O(F + L_s
                  + M_seed
                  + (g+s+v+1)*M_close
                  + G + V_cap + D)
```

Canonical ordering computes widths/keys and sorts every one of the `D` Decision
rows, not only the `E` relevant rows:

```text
W_order = O(D + M_key + D*log(D))
```

The comparison-sort expression is a scalar model; XLA's actual sort lowering
is backend-dependent. Root Solver State construction adds `O(D+G)`. The
selected Semantic Partition costs:

```text
W_part = O(L_s*K_h
           + Phi_cap
           + PS_cap*a_clause*a_atom
           + U_cap)
```

For one Decision leaf `ell`, Semantic Cell work is:

```text
W_sem_leaf(B, ell) = O(W_KS_cached(B)
                        + U_cap + C
                        + N_Q_event[ell]*(I+U)
                        + Q[ell]*(U
                                  + W_KS_cached(B)
                                  + W_witness(B)
                                  + W_fold))

W_fold = O(PS_cap*a_clause*a_atom
           + Phi_cap + Phi
           + L_s*K_h
           + N_cls)
```

`N_Q_event[ell]` counts choice and exhausted/backtrack bodies for that leaf;
`Q[ell]` bounds its complete Semantic Cell combinations. A base cached Knowledge
solve occurs once per Decision leaf. Each complete cell performs a constrained
cached solve and an unconditionally staged witness call; only verified cells
perform `W_fold`. The formula charges the verified upper path for all `Q[ell]`
combinations. Define the uniform per-solve bound:

```text
W_sem_max(B) = max over reached Decision leaves ell of W_sem_leaf(B, ell)
```

If the Decision search makes no Semantic leaf call, its semantic contribution is
zero by convention.

Decision traversal then contributes:

```text
W_decision_semantic(B)
  = O(N_D*(D+G+32) + J_D*W_sem_max(B))
```

`N_D` is a prefix-event upper scale up to a constant backtrack factor;
`J_D` bounds complete Decision assignments. Combining the non-search and search
parts gives one narrow exact solve:

```text
X(B) = O(W_selected_plan
         + W_relevance
         + W_order
         + D + G
         + W_part
         + N_cls
         + N_D*(D+G+32)
         + J_D*W_sem_max(B))
```

Historical and current solves share this structural expression, but their
selected action, root boundary, active Sources, relevant `E`, domain widths,
Semantic Partition, and pruning outcomes can differ. The report therefore uses
`X_hist(B)` as a per-historical-solve upper and `X_current(B)` for the final
selected solve rather than claiming equal measured durations. Sources:
`src/obl/obl_train/conventions/h_group/solver/solve.py:_prepare_action_plan`,
lines 452–497, and `_enumerate_narrow_action`, lines 567–659;
`src/obl/obl_train/conventions/h_group/solver/decisions.py`, lines 55–286 and
390–652;
`src/obl/obl_train/conventions/h_group/solver/semantic_cells.py`, lines
320–660; and
`src/obl/obl_train/conventions/h_group/solver/fold.py:fold_selected_semantic_cell`,
lines 56–91.

## 9. Combined and nested complexity derivations

The local terms in §8 combine in two materially different ways. Preparation,
plan construction, chronological solving, history compilation, current
compilation, and the final exact solve are additive stages. Inside historical
and current exact solving, search dimensions multiply.

### 9.1 Search counts for one exact solve

For `E` relevant Decisions with runtime domain widths `d[i]`, the complete
Decision-leaf ceiling is:

```text
J_D = product(i=1..E, d[i])
```

The ordinary prefix-event scale is:

```text
N_D = 1 + sum(i=1..E, product(j=1..i, d[j]))
```

Backtracking contributes only a constant-factor number of additional events,
so Decision cursor/Guard work is `O(N_D*(D+G+32))`. Since `d[i] <= 32`:

```text
J_D <= 32^E
N_D  = O(32^E)              # deliberately loose when domains/pruning are small
```

For `R` referenced cards under one particular Decision leaf `ell`, let
`q[ell,i]` be that leaf's Semantic Cells for card `i`. Complete combinations are:

```text
Q[ell] = product(i=1..R, q[ell,i]) <= I^R
```

The ordinary prefix size and literal loop-body event count are:

```text
N_Q_prefix[ell] = 1 + sum(i=1..R, product(j=1..i, q[ell,j]))

N_Q_event[ell] = 1, when R = 0
                 1 + 2*sum(i=1..R-1, product(j=1..i, q[ell,j])) + Q[ell],
                     when R >= 1
```

Thus `N_Q_event[ell] = O(N_Q_prefix[ell]) = O(I^R)`. `Q[ell]` counts complete
cell combinations; `N_Q_event[ell]` additionally charges exhausted-cursor/backtrack
bodies when `R >= 1`; those bodies still compute the selected card's
`U`-predicate cell. At `R = 0`, the sole empty-partition body directly retains
one candidate without calling the per-card cell routine.

For the physical witness search, use the attempted-child/tree-size scale:

```text
N_W <= 1 + sum(i=1..C, I^i) = O(I^C)
```

This is not a literal `while_loop` body count: entering nodes and exhausted/
backtrack bodies add a constant-factor number of events, so total loop events
are `O(N_W)`. It is a worst-case finite tree ceiling. The implementation uses
MRV branching, propagates every child, rejects infeasible children, and stops on
the first witness, so actual work can be far smaller. Sources for these three
traversals:
`src/obl/obl_train/conventions/h_group/solver/decisions.py:_advance_sequential_search`,
lines 390–568;
`src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:traverse_semantic_cells`,
lines 469–660; and
`src/obl/obl_train/conventions/h_group/solver/knowledge.py:has_feasible_frame_candidate`,
lines 294–487.

### 9.2 Expanded cost of one exact solve

Define the non-Decision-search front of one exact solve as:

```text
W_exact_front = W_selected_plan
                + W_relevance
                + W_order
                + O(D+G+W_part+N_cls)
```

Then the exact-solve expression from §8.9 is:

```text
X(B) = O(W_exact_front
         + N_D*(D+G+32)
         + J_D*W_sem_max(B))
```

For a uniform exact-solve bound, define:

```text
Q_max         = max over Semantic leaf calls ell of Q[ell]
N_Q_event_max = max over Semantic leaf calls ell of N_Q_event[ell]
W_sem_max(B)  = max over those calls of W_sem_leaf(B, ell)
```

If the Decision search makes no Semantic leaf call, these maxima contribute
zero by convention. Expanding the uniform upper bound:

```text
X(B) = O(
    W_exact_front
    + N_D*(D+G+32)
    + J_D*(
        W_KS_cached(B)
        + U_cap + C
        + N_Q_event_max*(I+U)
        + Q_max*(
            U
            + W_KS_cached(B)
            + W_witness(B)
            + W_fold
        )
      )
)
```

And the physical-witness term contains:

```text
W_witness(B)
  = O(C^2 + N_W*(C+I+W_card(B)+C^4))
```

Therefore the especially multiplicative loose path inside one exact solve is:

```text
complete Decision assignments
× maximum complete Semantic Cell combinations per Decision leaf
× physical witness attempted-child/tree scale
× propagation/matching work per attempt

O(J_D * Q_max * N_W * (W_card(B) + C^4))  # loose upper path
```

The full expression must retain the additive base Knowledge solve, traversal
events, fixed-capacity scans, and fold work; the displayed product isolates only
the deepest candidate-verification path. It is not an exact operation count,
because feasibility and consistency pruning can stop branches before later
levels.

### 9.3 Multiplication through the Mistaken Action fixed point

Let `h_t` be the number of valid historical roots whose ONTIC frame exists in
fixed-point pass `t`. The source-level number of historical exact-solve calls is:

```text
n_hist = sum(t=1..p(B), h_t)

0 <= h_t <= B
0 <= n_hist <= B*p(B) <= B*(B+1)
```

This makes the complete nested risk structure:

```text
Mistaken Action passes
× historical actions solved in each pass
× complete Decision assignments
× complete Semantic Cell combinations
× physical witness attempts
× propagation/matching cost per attempt
```

Because each historical root and pass can have different active Sources,
Decision domains, partitions, and pruning, there is no single literal shared
`J_D`, `Q`, or witness count. When `n_hist > 0`, define `J_D^max` as the maximum
complete-Decision ceiling across invoked historical solves. Define `Q^max` as
the maximum complete-cell ceiling across their Semantic leaf calls, or zero if
there is no such call. Define `N_W^max` as the maximum attempted-child/tree-size
ceiling across their completed cells, or zero if there is no such cell. The
deepest historical envelope is first bounded by the actual invocation count:

```text
O(n_hist
  * J_D^max
  * Q^max
  * N_W^max
  * (W_card(B) + C^4))

<= O(B*p(B)
     * J_D^max
     * Q^max
     * N_W^max
     * (W_card(B) + C^4))
```

When the nested Semantic/witness call set is nonempty, let `E_max` be the maximum
number of relevant Decisions among invoked historical solves and let `R_max` be
the maximum number of referenced Semantic Partition cards among them. Using
only finite domain ceilings gives the still looser symbolic form:

```text
O(B*p(B) * 32^E_max * I^R_max * I^C
  * ((B+1)*C^2*I^2 + C^4))
```

These are theoretical upper envelopes. They are not measured multiplicities,
not evidence that any observed turn exhausted these trees, and not a claim that
elapsed time grows exponentially with turn number. When `n_hist=0`, the deepest
historical contribution is identically zero even if `B*p(B)>0`; when its nested
Semantic/witness call set is empty, the corresponding maximum/contribution is
zero and `E_max`/`R_max` need not be used.

### 9.4 Complete selected-action turn

The cleanest complete accounting is the source-call decomposition:

```text
W_turn(B) = W_obs
            + W_chron(B)
            + W_history(B)
            + W_fp(B)
            + W_current_prepare_compile(B)
            + X_current(B)
            + O(1)
```

Substituting the reviewed local terms while preserving their ownership:

```text
W_turn(B) =
    W_obs

    + W_plan
    + O(D+G+H*K_h+B*K_h)
    + (B+1)*W_KS_direct(B)

    + O(H+S_src+T)
    + W_sg(B)                                      # first Source graph
    + O(B*(W_view+M_clue+M_pd)
        + K_h*I*B*(B-1)/2)

    + O(L+S_src+2*H*N_cls+T*N_cls)
    + O(p(B)*(H*F+H*N_cls+W_retract))
    + O(B*p(B)*X_hist(B))

    + W_sg(B)                                      # second Source graph
    + O(W_view+B*K_h*I+M_clue+M_pd)

    + X_current(B)
```

Equivalently, the two graph builds, historical/current views and compilers, and
Early Game prefixes can be displayed together:

```text
W_turn(B) =
    W_obs
    + W_plan
    + (B+1)*W_KS_direct(B)
    + 2*W_sg(B)
    + O((B+1)*(W_view+M_clue+M_pd))
    + O(K_h*I*B*(B+1)/2)
    + O(D+G+H*K_h+B*K_h+H+S_src+T)
    + O(L+S_src+2*H*N_cls+T*N_cls)
    + O(p(B)*(H*F+H*N_cls+W_retract))
    + O(B*p(B)*X_hist(B))
    + X_current(B)
```

The `B*p(B)*X_hist(B)` term isolates expensive historical exact solves; it does
not replace the fixed `H*F`, proof, and retraction work that every pass pays.
The formula also makes visible costs omitted by a history-only account: fixed
observer preparation, the literal plan, `B+1` chronological Knowledge solves,
two Source graphs, current compiler work, and one final current exact solve.

### 9.5 The special case `B = 0`

At Turn 0, `B = 0`. There are no accepted historical actions before the target,
the initial historical-Violation-possible predicate is false, and therefore:

```text
p(0) = 0
n_hist = 0
historical Early Game triangular work = 0
active historical compiler bodies = 0
```

Turn 0 still contains:

- the complete fixed observer projection/preparation;
- the complete literal 17-table plan;
- one direct current chronological Knowledge solve;
- Source installation and the fixed `H`-slot history scan;
- the first Source graph;
- fixed Mistaken Action setup/final publication even with zero loop bodies;
- the second Source graph;
- one current Source view and current Early Game call over an empty prefix;
- both current compiler routes, including sibling-clue work; and
- the final current exact solve with its Decision/Semantic/witness machinery.

Consequently, the supplied 10.923-second Turn 0 cannot be caused by historical
replay exact solves or Mistaken Action loop passes. Static source does not prove
which remaining semantic, fixed-shape, JAX, callback, or scheduling component
dominates that measurement.

## 10. Fixed-shape capacity and memory ledger

This section records static logical shapes in the current working tree. A
constructor-shaped array and its byte payload are source facts; physical device
allocation, liveness, aliasing, and peak memory are not. XLA may fuse a producer
into its consumer, eliminate dead padding, reuse buffers, or choose a
backend-specific layout.

### 10.1 Global replay limits and topology shapes

The replay layer uses global capacities independent of the live topology:

| Limit | Current value |
| --- | ---: |
| `MAX_PLAYERS = P_cap` | 5 |
| `MAX_HAND_SIZE = K_h` | 5 |
| `NUM_IDENTITIES = I` | 25 |
| `MAX_CARDS = C` | 50 |
| global `MAX_TRANSITIONS = T` | 89 |
| global `MAX_BOUNDARIES = A_b` | 90 |

Source: `src/obl/obl_train/conventions/h_group/replay/limits.py`, lines 5–12.

The two topologies directly relevant to the supplied profiler and checked-in
training configuration differ:

| Coordinate | Five-player profiler | Checked-in two-player training |
| --- | ---: | ---: |
| Live players, `P` | 5 | 2 |
| Live hand size | 4 | 5 |
| Canonical actions including No-op | 49 | 21 |
| Topology maximum transitions, `H` | 72 | 89 |
| Topology maximum boundaries | 73 | 90 |
| Selected Knowledge cache rows | 0 | 0 |
| Runtime-shape merge cache rows (unused by selected solve) | 0 | 0 |
| Compact exact-solve license capacity, `L_s` | 181 | 107 |
| Compact direct physical-predicate width | 4 | 5 |

`H=72` does not shrink the five-player archive's global 89-transition and
90-boundary axes. The compact license capacity is the static composed clue-rule
bound used by both historical and current selected exact solves; it is much
smaller than the original full `L` table only after the full table has been
scanned. Sources:
`src/obl/obl_train/conventions/h_group/solver/capacities.py`, lines 80–115 and
199–255;
`src/obl/obl_train/conventions/h_group/rules/clues/licenses.py:clue_action_license_capacity`,
lines 19–33, with component bounds in
`src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py`, lines 21–32;
`src/obl/obl_train/conventions/h_group/rules/clues/save_principle.py`, lines 20–29;
`src/obl/obl_train/conventions/h_group/rules/clues/physical.py`, line 19; and
`src/obl/obl_train/conventions/h_group/rules/clues/mcvp.py`, lines 16–19;
`src/obl/obl_train/conventions/h_group/projections/selected.py`, lines 80–92;
`src/obl/obl_train/conventions/h_group/profiler/timing_configuration.py`, lines
13–43; and
`src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, lines 5–10, 39–48, and
64–70.

### 10.2 Full 17-table plan capacities

The `PlanRelation` order and proof-derived row constants give the following
static table capacities:

| Plan table | Five-player rows | Two-player rows |
| --- | ---: | ---: |
| Decisions | 1,058 | 1,474 |
| Guards | 112 | 99 |
| Knowledge Frames | 1,460 | 720 |
| Identity Restrictions | 77,098 | 40,995 |
| Cardinalities | 1,825 | 2,250 |
| Focused Interpretations | 288 | 356 |
| Play Connections | 288 | 445 |
| Play Prerequisites | 1,152 | 1,780 |
| Witnesses | 576 | 890 |
| Obligations | 576 | 890 |
| Progress | 288 | 445 |
| Action Licenses | 19,862 | 14,625 |
| Sources | 72 | 89 |
| Provenance | 3,600 | 4,450 |
| Output Contributions | 2,785 | 3,084 |
| Physical Predicate Sets | 3,360 | 1,485 |
| Predicate Formulas | 400 | 400 |

These numbers do not uniformly favor the smaller live topology. Two-player
training has fewer full license, restriction, Frame, and physical-set rows, but
more Decisions, Cardinalities, Connections, Prerequisites, Witnesses,
Obligations, Sources, and Provenance rows than the five-player profiler.
Sources:
`src/obl/obl_train/conventions/h_group/solver/capacities.py:PlanRelation`, lines
15–34, and `_ACTION_LOCAL_COMPILER_ROWS`, lines 117–196.

Every table has a scalar `int32 count` and a full-capacity `valid` array. A
logical prefix changes masks and dynamic loop bounds; it does not change the
array shape. Source:
`src/obl/obl_train/conventions/h_group/solver/plan_storage.py:_base`, lines
42–48, and `_empty_tables`, lines 58–271; the five relationship tables use the
equivalent local `base` in
`src/obl/obl_train/conventions/h_group/rules/relationships/schema.py:empty_relationship_tables`,
lines 230–234.

### 10.3 Representative nested plan shapes

The row count alone hides large child axes. Representative constructor shapes
and explicit dtypes are:

| Table | Representative fields |
| --- | --- |
| Decisions | `valid[D] bool`; `kind[D] uint8`; `domain_size[D] uint8`; `domain_mask[D] uint32`; `source_id[D] int32` |
| Guards | `valid[G] bool`; Decision/Source IDs `[G] int32`; allowed masks `[G] uint32` |
| Knowledge Frames | `valid[F] bool`; kind `[F] uint8`; boundary `[F] int16`; observer `[F] int8`; Source ID `[F] int32` |
| Identity Restrictions | `valid[IR_cap] bool`; four reference arrays `[IR_cap] int32`; allowed masks `[IR_cap] uint32` |
| Cardinalities | scalar columns `[Z_cap]`; `member_card_ids[Z_cap,50] int32` |
| Action Licenses | scalar columns `[L]`; required Sources, direct cards/masks, and predicate-set references `[L,5]` |
| Sources | scalar validity/literal/boundary/transition/reference columns `[S_src]` |
| Provenance | scalar columns `[V_cap]`; `parent_ids[V_cap,4] int32` |
| Physical Predicate Sets | counts `[PS_cap]` and `[PS_cap,5]`; card IDs, masks, and polarity `[PS_cap,5,20]` |
| Predicate Formulas | scalar validity/kind and four reference arrays `[Phi_cap]` |

The global physical predicate payload is:

```text
a_clause = MAX_PHYSICAL_PREDICATE_CLAUSES = MAX_PLAYERS = 5
a_atom   = MAX_PHYSICAL_PREDICATE_ATOMS
         = (MAX_PLAYERS-1)*MAX_HAND_SIZE = 20
```

It retains `5 × 20` atom slots per Physical Predicate Set in both two-player
training and the four-card five-player profiler. Sources:
`src/obl/obl_train/conventions/h_group/solver/limits.py`, lines 5–9;
`src/obl/obl_train/conventions/h_group/solver/plan_storage.py`, lines 58–252;
and the schemas in
`src/obl/obl_train/conventions/h_group/solver/knowledge_schema.py`,
`src/obl/obl_train/conventions/h_group/solver/decision_schema.py`,
`src/obl/obl_train/conventions/h_group/solver/license_schema.py`,
`src/obl/obl_train/conventions/h_group/history/source_schema.py`, and
`src/obl/obl_train/conventions/h_group/solver/predicate_schema.py`.

Using the explicitly declared dtypes and counting one byte per Boolean/`int8`/
`uint8`, two per `int16`, and four per `int32`/`uint32`, selected representative
constructor payloads are:

| Table | Logical bytes per row | Five-player logical bytes | Two-player logical bytes |
| --- | ---: | ---: | ---: |
| Decisions | 11 | 11,642 | 16,218 |
| Guards | 13 | 1,460 | 1,291 |
| Knowledge Frames | 9 | 13,144 | 6,484 |
| Identity Restrictions | 21 | 1,619,062 | 860,899 |
| Cardinalities | 223 | 406,979 | 501,754 |
| Action Licenses | 127 | 2,522,478 | 1,857,379 |
| Sources | 10 | 724 | 894 |
| Provenance | 39 | 140,404 | 173,554 |
| Physical Predicate Sets | 925 | 3,108,004 | 1,373,629 |
| Predicate Formulas | 18 | 7,204 | 7,204 |

Each total includes that table's four-byte `count` scalar. This is a partial
logical plan-payload ledger, not a whole-plan total: the five relationship
tables, Focused Interpretations, Output Contributions, and other carried values
are additional. It is also not a physical-memory measurement.

Before enumeration, `_prepare_action_plan` scans the full `L` table and replaces
the plan's license value with `L_s=181` rows for five players or `L_s=107` for
two. In the five-player case, only the compact direct-card/mask width narrows
from five to live hand width four; required-Source and predicate-set child axes
remain width five. Sources:
`src/obl/obl_train/conventions/h_group/solver/solve.py:_prepare_action_plan`,
lines 452–497, and
`src/obl/obl_train/conventions/h_group/solver/action_licenses.py:compact_action_licenses`,
lines 99–190.

### 10.4 Observer-preparation and Source-graph transient shapes

Representative `PreparedActorBoundaries` shapes are:

```text
valid / actor                                      [90]
hand_card_ids_by_player / hand_valid_by_player     [90,5,5]
hand_card_ids / hand_valid                         [90,5]
candidate_identity_masks / literal_gotten          [90,5]
remaining / unplayed identity counts               [90,25]
identity_domains                                   [90,50]
outer_identity_domains                             [90,50]
literal_owner_identity_domains                     [90,50]
playable / Trash identity membership               [90,25]
```

The topology-specific Source graph retains globally nested axes:

```text
Convention Source active lanes                     [H,5]
focus identity masks                               [H,5]
prerequisite identities                            [H,5,5]
candidate card IDs                                 [H,5,5,5]
boundary connection support                        [H+1,H,5]
boundary candidate IDs by prerequisite             [H+1,H,5,5]
dependency node rows                               [H*5*6]
dependency edge rows                               [H*5*6]
```

For the largest displayed boundary candidate field, this is 131,400 `int8`
elements in five players (`73*72*5*5`) and 200,250 in two players
(`90*89*5*5`). The two-player graph is therefore larger for this field even
though it has fewer live players.

The physical witness DFS separately carries a bounded domain stack of shape
`[C+1,C] = [51,50] uint32`, plus depth-sized branch-card and remaining-value
arrays. Sources:
`src/obl/obl_train/conventions/h_group/replay/preparation.py:PreparedActorBoundaries`,
lines 32–92;
`src/obl/obl_train/conventions/h_group/history/source_types.py`, lines 13–103;
`src/obl/obl_train/conventions/h_group/history/source_advancement.py:empty_convention_source_nodes`,
lines 50–102;
`src/obl/obl_train/conventions/h_group/history/source_graph.py`, lines 178–255
and 459–552;
`src/obl/obl_train/conventions/h_group/rules/relationships/schema.py:SourceGraphBoundary`,
lines 421–455; and
`src/obl/obl_train/conventions/h_group/solver/knowledge.py:has_feasible_frame_candidate`,
lines 294–324.

### 10.5 Retained archive logical payload on the current JAXMARL route

The archive is the large semantic value that definitely survives across turns.
Its constructor uses the same global axes for every topology. The current
profiler/training normalization route supplies `uint8` hand and draw identities;
combining those route-specific input dtypes with the constructor's fixed shapes
and explicitly constructed field dtypes gives:

| Archive field group | Logical-byte arithmetic | Bytes per lane |
| --- | ---: | ---: |
| Seven topology/counter scalars | `uint32 + int8 + int8 + int16 + int8 + int8 + int8` | 11 |
| Nine one-byte boundary arrays | `9*90` | 810 |
| Hand Stable Card IDs | `90*5*5` | 2,250 |
| Four boundary/card geometry arrays | `4*90*50` | 18,000 |
| Birth registry, card identities, draw identities | `50*2 + 4*50` | 300 |
| Fireworks and discard counts | `90*5 + 90*25` | 2,700 |
| Eleven one-byte transition scalar arrays | `11*89` | 979 |
| Transition touch masks | `89*50` | 4,450 |
| Grounded validity plus two `uint32` masks | `90*50 + 2*90*50*4` | 40,500 |
| Remembered identity masks | `90*5*50*4` | 90,000 |
| Literal-gotten checkpoints | `90*50` | 4,500 |
| Literal identity domains | `90*5*50*4` | 90,000 |
| **Total logical archive payload** |  | **254,500** |

That is approximately 248.535 KiB per lane. The remembered and literal identity
domain tensors alone account for 180,000 bytes per lane. Logical replication at
the source batch widths gives:

| Composition | Archive logical payload only |
| --- | ---: |
| One-game profiler width | 254,500 bytes |
| Maximum ten-game profiler width | 2,545,000 bytes, about 2.427 MiB |
| Checked-in `NUM_ENVS=1024` per mapped device batch | 260,608,000 bytes, about 248.535 MiB |

These products do not include raw authority state, observations, PPO
trajectories, network/optimizer state, plan/search transients, or callback
buffers. The identity dtypes used by the current JAXMARL normalization route
are explicitly `uint8`. Sources:
`src/obl/obl_train/conventions/h_group/replay/archive.py:ArchiveReplay.initialize_archive`,
lines 144–272;
`src/obl/obl_train/conventions/h_group/replay/normalization.py:boundary_zero_from_jaxmarl_state`,
lines 47–85;
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_initialize_carry`,
lines 110–141; and
`src/obl/obl_train/train.py`, reset `vmap` at lines 356–361 and initialization
inside `pmap` at lines 1116–1122.

### 10.6 Logical-prefix versus full-capacity work

| Stage | Axis actually represented by current source |
| --- | --- |
| Observer projection | Suffix masking touches complete global 90-boundary and 89-transition arrays. |
| Actor preparation | `vmap` maps all 90 boundary rows; `boundary <= target` masks the suffix. |
| Knowledge Frame construction | Full `F` arrays; logical count `(B+1)*P*4`. |
| Identity Restriction discovery | Full `F*C` opportunities, compacted to fixed `IR_cap`. |
| Cardinality construction | Full `Z_cap` arrays and `[Z_cap,50]` members; logical count `(B+1)*I`. |
| Chronological Knowledge solving | Dynamic valid prefix `0..B`; output storage remains `H+1`. |
| Accepted-action compilation | Fixed `H`-slot scan; at most `B` valid compiler bodies. |
| Source-graph chronology | Dynamic `0..B-1` loop; graph values retain `H` and `H+1` axes. |
| Early Game | Dynamic `0..target-1` prefix; conditional discard work. |
| Sibling clues | All `10*(P-1)` clue IDs on every play/discard compiler call. |
| Mistaken Action roots | Every pass visits `H` roots and scans `F` Frames per root; only valid roots exact-solve. |
| Dependency retraction | Six propagation layers over full node/edge arrays. |
| License selection | Full `L` scan, then fixed compact `L_s` table. |
| Relevance | One full `M_seed` scan, then up to `g+s+v+1` full `M_close` passes. |
| Decision ordering | Full `D` sort; only `E` relevant rows enter DFS. |
| Cardinality propagation | Logical `Z` rows; every row scans all 50 member slots. |
| Witness search | Fixed `[51,50]` stack; dynamic bounded DFS. |
| Copy matching | Full 50-card and 50-copy-slot axes; validity masks suppress absent cards. |

### 10.7 What this ledger does not establish

The byte totals above are logical field payloads implied by source shapes and
dtypes. They do not prove that all arrays are physically materialized, reside
simultaneously, or are independently replicated at their apparent `vmap` width.
Nor do they establish peak temporary memory, buffer aliasing/donation, device
layout, host transfer volume, cache residency, or memory-bandwidth dominance.
Those properties require compiled executable and buffer-assignment evidence,
which is not present in this static audit. No memory figure in this section is
used as a causal explanation of the supplied runtime.

## 11. Recomputation and retained-state ledger

The current design retains physical replay history across turns, but not a
semantic continuation. This distinction is source-visible in the state schemas,
independent of whether XLA reuses executable code or buffers internally.

### 11.1 State that survives a nonterminal production turn

| Retained value | Current source fact |
| --- | --- |
| `HGroupLaneState.archive` | `HGroupLaneState` has exactly one field: `HSMArchiveState archive`. |
| Raw authority state | `HGroupWrapperState` carries the wrapped environment's raw state alongside `hsm_lane`. |
| Archive chronology | Generation/topology/counters, boundary checkpoints, Stable Card birth/location/identity chronology, public state, accepted actions/outcomes, Grounded Repairs, remembered domains, literal gotten, and literal clue domains. |
| Static wrapper configuration | The Python wrapper retains its environment/topology and `_mcvp_enabled`; these are configuration, not computed semantic state. |
| Static shape metadata | `_action_runtime_shape` has a Python `lru_cache(maxsize=4)` for immutable `RuntimeShape` metadata only. |

Sources:
`src/obl/obl_train/conventions/h_group/replay/__init__.py:HGroupLaneState`, lines
44–52, and `CanonicalReplay`, lines 87–99;
`src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapperState`, lines
19–24, and `HGroupWrapper.__init__`, lines 36–51;
`src/obl/obl_train/conventions/h_group/replay/state.py:HSMArchiveState`, lines
197–300; and
`src/obl/obl_train/conventions/h_group/solver/capacities.py:_action_runtime_shape`,
lines 225–249.

Neither `HGroupLaneState` nor `HGroupWrapperState` declares an HSM field for an
Observer Replay Projection, prepared boundary, compiled plan, Source graph,
disabled-Source fixed point, solver stack, or Knowledge answer. The wrapper's
raw `env_state` is typed `Any`, so the schema type alone cannot prove what an
arbitrary wrapped authority might contain; the current H-Group dataflow neither
passes nor returns these semantic intermediates through that opaque field. The
static `RuntimeShape` cache contains topology/history/table widths and zero-width
cache settings, not an archive-dependent plan or answer.

### 11.2 What is rebuilt for every selected action

| Value or operation | Rebuilt on each `evaluate_selected_action` call? | Survives into next call? |
| --- | :---: | :---: |
| Selected request coordinate | Yes, from current archive count/player | No |
| Observer Replay Projection | Yes | No |
| `PreparedReplayBoundary` and all 90 actor rows | Yes | No |
| Empty/literal 17-table `ActionLocalPlan` | Yes | No |
| Chronological Knowledge Frames and `B+1` direct solutions | Yes | No |
| Installed accepted clue Sources | Yes | No |
| First Source graph | Yes | No |
| Accepted historical clue/play/discard meanings | Yes | No |
| Mistaken Action fixed point and disabled-Source mask | Yes | No |
| Second Source graph | Yes | No |
| Current clue and play/discard meanings | Yes | No |
| Selected/historical compact license plan | Once per exact solve | No |
| Relevance closure and sorted Decision order | Once per exact solve | No |
| Decision/Semantic Cell/witness continuation | Fresh within each exact solve | No |
| Knowledge Frame and Cardinality cache value | Fresh zero-row structure per exact solve | No answer retained in the cache; transient solve values still feed their immediate consumers |
| Final `FollowViolation` | Yes | Returned for this action only |

The source-level rebuild chain is owned by:

- `src/obl/obl_train/conventions/h_group/projections/selected.py:evaluate_selected_action`,
  lines 125–149, and `_evaluate_selected_action`, lines 99–122;
- `src/obl/obl_train/conventions/h_group/replay/projection.py:build_observer_projection`,
  lines 228–358, and
  `src/obl/obl_train/conventions/h_group/replay/preparation.py:prepare_observer_boundary`,
  lines 138–153;
- `src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:compile_action_local_plan`,
  lines 162–267;
- `src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_chronological_knowledge`,
  lines 161–314; `interpret_accepted_actions`, lines 317–436;
  `prepare_current_action`, lines 439–483; and
  `compile_current_action_plan`, lines 486–533;
- `src/obl/obl_train/conventions/h_group/history/fixed_point.py:resolve_mistaken_actions`,
  lines 336–469; and
- `src/obl/obl_train/conventions/h_group/solver/solve.py:_prepare_action_plan`,
  lines 452–497; `_enumerate_narrow_action`, lines 567–659; and
  `classify_action_plan`, lines 719–749.

### 11.3 Reuse inside one selected-action call

The absence of cross-turn semantic state does not mean every intermediate is
immediately discarded. Within one call:

- The prepared observer boundary feeds chronological compilation, every
  historical compiler body, current preparation, and current compilation.
- The literal plan is extended into accepted historical meanings rather than
  reconstructed separately for every historical root.
- The accepted plan, historical-root descriptors, and first Source graph remain
  immutable inputs to all Mistaken Action passes.
- The disabled-Source mask grows monotonically through the fixed point and its
  final value feeds the second Source graph and final exact solve.
- The second graph and current Source view feed both current compiler routes.
- Within one Decision leaf, `traverse_semantic_cells` computes one base Knowledge
  solution and reuses it to seed that leaf's Semantic Cell traversal. Each
  constrained solution is then consumed immediately by witness search and the
  verified-cell fold. This is value reuse, not retention in the zero-row cache.

This is call-local reuse only. None of these values is a field of the returned
lane state. Source for the leaf-local base/constrained solution flow:
`src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:traverse_semantic_cells`,
lines 469–660.

### 11.4 Exactly two Source-graph builds, not one per pass

`interpret_accepted_actions` calls `compile_source_graph` once before compiling
accepted historical meanings. `resolve_mistaken_actions` receives that graph as
an immutable input and does not call its compiler; each pass uses its dependency
nodes/edges while changing only proof/work state and the disabled-Source mask.
After convergence, `prepare_current_action` calls `compile_source_graph` once
more with the final mask.

Therefore the source path contains exactly two Source-graph compiler calls per
selected evaluation, regardless of whether `p(B)` is zero or greater than zero.
This is a source/dataflow fact, not proof that XLA materializes two independent
complete buffers or schedules every graph operation literally. Sources:
`src/obl/obl_train/conventions/h_group/history/interpretation.py:interpret_accepted_actions`,
lines 317–436, and `prepare_current_action`, lines 439–483;
`src/obl/obl_train/conventions/h_group/history/fixed_point.py`, lines 336–469.

### 11.5 Cache and solver-continuation scope

The selected runtime shape uses `CacheShape()` defaults:

```text
knowledge cache rows = 0
merge cache rows     = 0
```

`_enumerate_narrow_action` creates a fresh request-local `KnowledgeWorkCache`
for each historical or current exact solve. With zero rows, frame and
Cardinality cache lookups cannot hit and stores cannot retain a result. The
cache wrapper still constructs the full keys described in §8.7. Historical
roots do not share an answer cache with one another, and repeated fixed-point
passes do not resume a previous Decision, Semantic Cell, witness, Cardinality,
or matching search.

Sources:
`src/obl/obl_train/conventions/h_group/solver/capacities.py:CacheShape`, lines
80–90, and `_action_runtime_shape`, lines 225–249;
`src/obl/obl_train/conventions/h_group/solver/cache.py:KnowledgeWorkCache`, lines
100–139, `empty_knowledge_frame_cache`, lines 182–216,
`empty_cardinality_cache`, lines 381–406, and `empty_knowledge_work_cache`, lines
511–544;
`src/obl/obl_train/conventions/h_group/solver/solve.py:_enumerate_narrow_action`,
lines 567–659.

JAX executable caching is a different layer. The profiler lowers and compiles
one complete rollout executable, invokes it once, and executes turns as
iterations of that invocation's compiled `lax.while_loop`; it does not make one
executable call per turn. Production separately reuses its constructed pmapped
update across Python outer updates. Neither form of code reuse retains semantic
plan/search results in `HGroupLaneState`; conversely, a fresh profiler command
launches a fresh Python worker process.

### 11.6 Archive advancement and terminal reset

On a nonterminal production turn, `HGroupWrapper.step` classifies the selected
action against the pre-transition archive, advances raw authority, appends the
accepted action to a new immutable archive, and returns that advanced lane.
Source:
`src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapper.step`, lines
63–107, and
`src/obl/obl_train/conventions/h_group/replay/__init__.py:CanonicalReplay.advance`,
lines 125–137.

On `done["__all__"]`, the wrapper returns a newly reset authority state and a
newly initialized archive with the next Generation ID. The source constructs an
`advanced_lane` for the terminal action before the terminal `lax.cond`, but that
lane is not selected into the returned `HGroupWrapperState`. This is logical
source order; static inspection does not prove physical materialization of the
unused terminal value. Sources:
`src/obl/obl_train/conventions/h_group/wrapper.py`, lines 89–155.

The production wrapper does not call `CanonicalReplay.advance_with_reset`, whose
separate API can return both active and completed lanes. Production `info`
contains authority information, rewards, acting-player Follow/Violation, and a
generation-reset flag—not a completed archive, plan, graph, fixed-point result,
or solver continuation. Sources:
`src/obl/obl_train/conventions/h_group/replay/__init__.py:HGroupAdvanceResult`,
lines 55–67, and `advance_with_reset`, lines 139–175;
`src/obl/obl_train/conventions/h_group/wrapper.py:_h_group_step_info`, lines
188–210.

### 11.7 Older state/cache descriptions that are not current authority

Several older references describe removed intermediate designs:

- `docs/reference/h-group-issue-212-diagnostic-contraction.md` says live
  worker/session/transport caches and inspector state remained for issue 213.
  `docs/reference/h-group-issue-213-live-debug-contraction.md` records their
  subsequent deletion; current selected lane state contains only the archive.
- `docs/reference/h-group-issue-209-training-cutover-audit.md` and
  `h-group-issue-214-workflow-scenario-audit.md` name
  `evaluate_h_group_selected_action` and `SelectedActionSemantics`. Those names
  are absent from current production source; the current operation is
  `evaluate_selected_action` returning `FollowViolation`.
- ADR-0015's selected telemetry sidecar and ADR-0023's two-pathway architecture
  are explicitly superseded by ADR-0024, as already recorded in §2.2.

These historical statements are not evidence of a retained semantic cache or
sidecar in the audited working tree.

## 12. Profiler-versus-production interpretation

The profiler and production training call the same narrow semantic operation,
`evaluate_selected_action`, but surround it with different topology, batching,
control effects, compilation lifetimes, and synchronization. The supplied
10.923-second Turn 0 is therefore evidence that the shared semantic path is
problematic under the measured profiler composition; it is not a numerical
measurement of production lane latency or production batch throughput.

### 12.1 Side-by-side execution contract

| Dimension | Selected Rollout Timing profiler | Checked-in production training route |
| --- | --- | --- |
| Semantic operation | `evaluate_selected_action` | `evaluate_selected_action` |
| Backend | Rejects every backend except CPU | Uses all devices returned by `jax.device_count()` through `pmap`; source does not guarantee their hardware type |
| Hanabi topology | Five players | Two players in `ippo_maxent_hsm_rcpo.yaml` |
| Live hand width | Four cards | Five cards |
| Maximum historical transitions `H` | 72 | 89 |
| Canonical action count | 49 | 21 |
| Outer lane width | Requested game count, fixed from one through ten | `NUM_ENVS = 1024` per mapped device in the checked-in configuration |
| Lane lifetime | Trusted recorded games become inactive when complete | Environment lanes auto-reset into a new archive Generation at terminal |
| HSM batching | One fixed-width `vmap`; inactive lanes are replaced by the first active lane before mapping | `production_step` `vmap`s the wrapped environment step across all 1,024 lanes |
| Turn iteration | One compiled `lax.while_loop` over at most 72 recorded turns | A 128-step rollout `lax.scan`, nested inside a 1,003-update `lax.scan` |
| Device composition | No `pmap` | `pmap(update_agents)` across available devices |
| Per-action callbacks | Ordered start and stop `io_callback`s plus callback-return-controlled `lax.cond` | No profiler start/stop callbacks and no equivalent per-action control conditional |
| Callback-related progress | The start/stop collector methods synchronously publish progress frames through their event sink; these are not additional JAX callbacks | Coarse training metric `io_callback`s remain inside each update |
| Explicit compilation lifecycle | Fresh worker constructs JIT, lowers once, compiles once, invokes the entire rollout once | `pmapped_update` is constructed once per `train` call; there is no explicit lower/compile/warm-up sequence |
| Explicit synchronization | Full rollout result readiness and `jax.effects_barrier()` after its one invocation | `jax.block_until_ready(update_states)` makes the returned state ready after a complete pmapped outer update; there is no matching training `effects_barrier()` here |
| Reported unit | One host-observed fixed-width batch-turn makespan | Coarse complete-update wall time; no selected-action latency is emitted |
| Differentiation | Not a training graph | HSM Follow/Violation outputs are stopped-gradient; HSM remains forward-rollout work rather than PPO backpropagation work |

Profiler topology and backend are fixed in
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:execute_selected_rollout`,
lines 667–723. Production configuration is in
`src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, lines 5–10, 39–48,
and 64–70. The topology-specific action/history geometry and retained plan
capacities are recorded in
`src/obl/obl_train/conventions/h_group/solver/capacities.py`, lines 110–195.
Geometry is exposed by `standard_topology_shape`, lines 199–224, and complete
runtime shapes by `_action_runtime_shape` and `selected_runtime_shape`, lines
225–255; they are tabulated in §10.

Two-player production is not simply a uniformly smaller version of the
five-player profiler. It has fewer actions, but its longer five-card game has
`H = 89` rather than 72. Its retained capacities are higher for Decisions,
Cardinalities, Focused Interpretations, Connections, Prerequisites, Witnesses,
Obligations, Progress, Sources, Provenance, and Output Contributions; lower for
Guards, Frames, Identity Restrictions, Action Licenses, and Physical Predicate
Sets; and equal for Predicate Formulas. No scalar multiplier can convert the
five-player profiler result into a two-player production result.

### 12.2 Profiler batching and callback semantics

The requested game count fixes every profiler lane leading dimension for the
compiled executable. At a later turn, `_representative_tree` replaces each
inactive lane's complete input pytree with the first active lane, and
`_classify_hsm_on` similarly replaces its action before applying one
fixed-width `jax.vmap`. The input `execution_active` mask gates adoption of
attempted advancement, while `carry.active` gates stored classification
evidence; neither mask shrinks the compiled map width. Sources:
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_representative_tree`,
lines 144–153; `_classify_hsm_on`, lines 156–173; `_advance_lanes`, lines
215–269.

For each bracketed scalar rollout turn with at least one execution-active lane,
there is one start/stop pair, not one pair per lane. An iteration with no
execution-active lane takes the inert outer branch and emits no pair. The
collector records one `duration_ns` together with the tuple of active lane
indexes. The reported Turn is consequently the host-observed makespan of the
complete bracketed fixed-width mapping. It is not a vector of lane times, and
static source cannot say whether XLA executes lanes concurrently, serially, or
as fused vector operations. Source:
`src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnMeasurement`,
lines 45–51, and `TimedTurnCollector`, lines 64–192.

The start `io_callback` returns a scalar Boolean execution permit. That value
controls a `jax.lax.cond` whose permitted branch contains the HSM classifier
and ordered stop callback. The host interval therefore includes the return of
the start effect, conditional control, the work necessary to deliver the stop
effect, and intervening host/device scheduling. This control dependency is
part of the measurement contract and can perturb fusion, materialization, and
scheduling relative to an uninstrumented call. Source establishes the logical
dependency but not the magnitude or direction of that perturbation. Source:
`src/obl/obl_train/conventions/h_group/profiler/rollout_callbacks.py:bracket_selected_action`,
lines 18–94.

HSM-off retains the two callbacks, their ordered effects, the execution permit,
the conditional, the fixed loop, final synchronization, and downstream
advancement. Its classifier returns inert same-shaped Booleans without tracing
HSM. It is therefore an instrumentation-floor control. It is not an
uninstrumented training baseline and cannot be subtracted as though all
overheads combined linearly.

Each CLI invocation starts a new isolated Python worker, constructs a new
jitted rollout function, explicitly lowers and compiles it, invokes that
complete executable once, then synchronizes the result and ordered effects.
Every turn is inside that one invocation's compiled `lax.while_loop`; there is
no source-level per-turn compilation. The repository contains no profiler-side
persistent compilation-cache initialization, although external JAX environment
configuration is outside this source audit. Sources:
`src/obl/obl_train/conventions/h_group/profiler/worker.py:worker_command`, lines
185–195;
`src/obl/obl_train/conventions/h_group/profiler/supervision.py:_spawn_worker`,
lines 450–481;
`src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:execute_compiled_rollout`,
lines 38–102; and
`src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_make_rollout`,
lines 286–373.

### 12.3 Production transform nesting and workload multiplication

For the checked-in configuration, the production HSM appears inside this
logical transform stack:

```text
Python outer-update loop
  pmap across jax.device_count() devices
    jit update_agents
      scan 1,003 PPO updates
        scan 128 environment turns
          production_step
            vmap 1,024 environment lanes per device
              jit ConventionRewardLogWrapper.step
                HGroupWrapper.step
                  evaluate_selected_action once for the current actor
```

The derived checked-in values are:

```text
NUM_UPDATES                    = floor(10,000,000,000 / 128 / 1,024)
                               = 76,293
NUM_OUTER_UPDATES              = floor(76,293 / 1,000)
                               = 76
NUM_UPDATES_PER_INNER_LOOP     = floor(76,293 / 76)
                               = 1,003

logical selected evaluations per device per pmapped_update
    = 1,003 * 128 * 1,024
    = 131,465,216

executed update steps per device if all 76 outer iterations complete
    = 76 * 1,003
    = 76,228

logical selected evaluations per device across that complete outer loop
    = 76 * 131,465,216
    = 9,991,356,416
```

The first three values are exact source-derived configuration integers. The
nominal `NUM_UPDATES = 76,293` is not the number actually traversed by the two
nested update loops: integer division produces 76 outer iterations of 1,003
steps, or 76,228 executed update steps, leaving 65 nominal steps undispatched.
The per-call and full-loop selected-evaluation figures are exact logical counts
when `DEBUG` remains false and all configured iterations complete, not
serial-work or elapsed-time claims. `vmap` stages the 1,024 lanes as a batch,
`scan` stages temporal/update recurrence, and `pmap` replicates/distributes the
update over devices. Source does not state the resulting kernel count, fusion,
lane divergence, live-buffer peak, or runtime.
Sources:
`src/obl/obl_train/train.py:make_train`, lines 163–175;
`src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, lines 5–8 and 53;
`update_agents`, lines 391–443 and 1108–1114;
`train`, lines 1116–1147; and
`src/obl/obl_train/production_step.py:production_step`, lines 213–227.
The nested wrapper JIT is declared at
`src/obl/obl_train/wrappers.py:ConventionRewardLogWrapper.step`, lines 81–94;
the transform stack remains a logical source composition, not a claim about
separate physical executables after JAX/XLA composition.

`HGroupWrapper.step` classifies one current selected action per environment
lane before source-level authority/archive advancement. It does not classify
one action per flattened player actor; `NUM_ACTORS = P*NUM_ENVS` is the policy
batch axis, while the wrapper selects the one acting roster player for each
environment. Sources:
`src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapper.step`, lines
63–148;
`src/obl/obl_train/production_step.py:production_step`, lines 145–227.

Production has no `TimedTurnCollector`, no per-action timing callbacks, and no
callback-gated HSM `lax.cond`. The adaptive HSM configuration skips the legacy
trajectory-metrics callback, but `log_global_metrics` still uses an
`io_callback` once per `_update_step`, hence logically 1,003 times within one
complete per-device update scan. The outer Python loop's explicit array
synchronization, `jax.block_until_ready(update_states)`, occurs after the
entire pmapped update; source does not thereby characterize synchronization
induced by the internal callbacks. In particular, there is no training-side
`jax.effects_barrier()` at this boundary, so source does not prove that every
metric callback has completed when the returned state becomes ready. Those
coarse effects and that explicit state-readiness block must not be mistaken for
profiler-style per-selected-action timing.
Sources:
`src/obl/obl_train/train.py`, lines 459–465, 1098–1114, and 1142–1147.

`evaluate_selected_action` applies `jax.lax.stop_gradient` to Follow/Violation,
and replay advancement also returns detached state. The HSM's nested exact
search is therefore repeated forward rollout work; the PPO gradient machinery
does not differentiate through the semantic proof. Sources:
`src/obl/obl_train/conventions/h_group/projections/selected.py:evaluate_selected_action`,
lines 125–149;
`src/obl/obl_train/conventions/h_group/replay/__init__.py:CanonicalReplay.advance`,
lines 125–137.

### 12.4 Latency, makespan, and throughput are different quantities

The supplied one-game profiler command has fixed width one, so its completed
Turn 0 bracket contains one semantic lane, but it still includes the callback
and scheduling contract above. With several profiler games, one Turn duration
is a fixed-width batch makespan, including substituted inactive inputs; it is
not “time per game.”

Production instead needs to complete large batches. A 1,024-lane batch has at
least four distinct performance quantities:

- scalar latency for one selected action;
- batch makespan for the complete mapped step;
- throughput measured as completed selected actions per unit time; and
- end-to-end update time including policy inference, authority stepping,
  trajectory processing, PPO updates, callbacks, and synchronization.

These quantities are related by the realized JAX/XLA schedule, memory system,
and lane workloads; current source does not supply that relationship. In
particular, it is invalid either to multiply 10.923 seconds by 1,024 as though
production lanes were serial or to assume that 1,024 lanes cost exactly one
10.923-second profiler bracket as though mapping were free.

The profiler's `Executing requested games` row is only the lead-in to the first
Timed Turn, not a full rollout measurement. Conversely, production's printed
`Time for Update` surrounds a complete `pmapped_update` and returned-state
readiness block, not one HSM call or an effects barrier. The first production
call can also include tracing, compilation, and runtime initialization because
training has no explicit lower/compile/warm-up boundary; later same-shaped
outer calls reuse the constructed pmapped callable at the Python level. Static
source cannot turn either coarse host interval into isolated warm HSM
throughput.

## 13. Established findings and unresolved questions

This section is an evidence boundary. “Established” means current source fixes
the control flow, shape, or logical count. “Measured” means a clocked result is
present in the supplied output or an explicitly identified historical audit.
“Theoretical” means a derived scalar-work ceiling. “Hypothesis” means current
structure makes a mechanism plausible but no measurement attributes runtime to
it. “Absent evidence” means the audited record contains no value; it is not a
recommendation or work plan.

### 13.1 Established structural facts

| Established finding | Direct basis | What the finding does not prove |
| --- | --- | --- |
| The selected rollout is lowered once, compiled once, and invoked once; all turns run inside one compiled `lax.while_loop`. | `profiler/rollout_execution.py:execute_compiled_rollout`, lines 38–102; `profiler/selected_rollout.py:_make_rollout`, lines 286–373. | That the first runtime iteration has no runtime initialization, or that compilation is free in a later process. |
| The 300-second ceiling is command-wide and begins before argument parsing. | `profiler/command.py:main`, lines 122–129; `profiler/supervision.py:_monitor_worker`, lines 354–447. | An exact Turn 1 duration. |
| `Executing requested games` ends when the parent observes the first Turn start; it is not full-game time. | `profiler/progress.py:ProfilerProgress.observe`, lines 421–443; `_observe_lifecycle`, lines 484–495. | A pure dispatch duration. |
| A Timed Turn is one ordered-callback, fixed-width batch bracket. HSM-off preserves that instrumentation/control floor. | `profiler/rollout_callbacks.py:bracket_selected_action`, lines 18–94; `profiler/selected_rollout.py:_classify_hsm_off`, lines 176–185. | Pure HSM-kernel time or a subtractable callback cost. |
| Turn 0 has `B=0`, zero valid accepted historical actions, `p(0)=0`, and zero historical exact-solve invocations. | `history/interpretation.py:interpret_accepted_actions`, lines 317–436; `history/fixed_point.py:resolve_mistaken_actions`, lines 336–469. | That all fixed `H`-axis history-shaped work is eliminated by XLA. |
| Every selected action rebuilds its observer preparation, literal 17-table plan, chronological meanings, historical action meanings, Mistaken Action result, current plan, and exact-solver state. | `projections/selected.py`, lines 49–149; `history/interpretation.py`, lines 161–533; `solver/solve.py`, lines 452–749. | Which rebuilt value dominates runtime. |
| Chronological compilation makes exactly `B+1` direct Knowledge Frame solves: one current and `B` represented historical actor frames. | `history/interpretation.py:compile_chronological_knowledge`, lines 161–314. | Equal cost for all those solves. |
| The Source graph is compiled exactly twice per selected evaluation at source level and never by the Mistaken Action pass body. | `history/interpretation.py:interpret_accepted_actions`, lines 317–436, and `prepare_current_action`, lines 439–483; `history/fixed_point.py`, lines 336–469. | Two physically materialized buffers or two distinct kernels. |
| Historical interpretation scans all `H` slots but enters at most `B` valid compiler bodies; every valid body invokes both clue and play/discard compiler routes. | `history/interpretation.py:interpret_accepted_actions`, lines 317–436. | That every masked compiler route emits live plan rows or has equal physical cost. |
| One Mistaken Action pass scans fixed structural axes and invokes at most `B` historical exact solves. Across all passes, `n_hist <= B*p(B) <= B(B+1)`. | `history/fixed_point.py:_evaluate_historical_roots`, lines 242–333, and `resolve_mistaken_actions`, lines 336–469. | That every bound is reached, or that turn latency is exponential in `B`. |
| One exact solve scans the full original Action License table, computes relevance through full plan tables, and sorts all `D` Decision rows before searching only `E` relevant Decisions. | `solver/solve.py:_prepare_action_plan`, lines 452–497, and `_enumerate_narrow_action`, lines 567–659; `solver/decisions.py`, lines 55–286. | That any one front-end scan dominates the search. |
| Every reached Decision leaf performs one base Knowledge solve and enters Semantic Cell traversal. Each attempted complete cell performs a constrained solve and witness check; only a verified cell enters hierarchy folding. | `solver/semantic_cells.py:traverse_semantic_cells`, lines 469–660; `solver/fold.py`, lines 56–91. | The number of leaves/cells/witness attempts reached by the supplied Turn 0. |
| Complete deck-copy support uses augmenting paths plus fixed Floyd–Warshall-style alternating reachability, not subset dynamic programming. | `solver/matching.py:_augment_matching`, lines 41–147; `_complete_copy_assignment`, lines 150–190; `enforce_copy_feasibility`, lines 203–288. | Its measured share of elapsed time. |
| The implementation already contains dependency closure, minimum-domain-first Decision ordering, Semantic Cell equivalence partitioning, MRV witness branching, fixed-point pruning, and augmenting-path matching. | `solver/decisions.py`, lines 55–286 and 390–652; `solver/semantic_cells.py`, lines 320–660; `solver/knowledge.py`, lines 294–487; `solver/matching.py`, lines 41–288. | That these algorithms make the complete nested workload fast, or that the implementation is globally optimal. |
| Runtime-shape metadata sets both Knowledge and merge widths to zero. The selected/historical exact path receives only the Knowledge width; its frame/Cardinality caches build keys but cannot hit or retain answers at zero rows. Completed-residual merge caching belongs to the profiled catalogue path, not selected solving. | `solver/capacities.py:CacheShape`, lines 80–90, and `_action_runtime_shape`, lines 225–249; `solver/solve.py:_enumerate_narrow_action`, lines 567–659; `solver/knowledge.py`, lines 88–230. | That no transient solution value is reused inside one Decision leaf. |
| Cross-turn HSM state is the archive only. Prepared projections, plans, graphs, fixed-point state, solver continuations, and Knowledge answers are not returned in `HGroupLaneState`. | `replay/__init__.py:HGroupLaneState`, lines 44–52; `wrapper.py:HGroupWrapperState`, lines 19–24. | What buffers XLA may internally alias or reuse within one executable invocation. |
| The profiler is CPU-only, five-player, fixed-width, and callback-instrumented. Checked-in production is two-player and maps 1,024 lanes per device under nested scans and `pmap`, without per-action timing callbacks. | `profiler/selected_rollout.py`, lines 144–185 and 667–723; `production_step.py`, lines 213–227; `train.py`, lines 391–443 and 1108–1147. | Numerical production latency or throughput from the profiler number. |
| Under the checked-in configuration, one `pmapped_update` contains exactly 131,465,216 logical selected evaluations per device; a complete 76-call outer loop contains 9,991,356,416. | `train.py:make_train`, lines 163–175, and `train`, lines 1116–1147; configuration lines cited in §12.3. | Serial execution count, kernel count, or elapsed time. |
| Large fixed-shape logical values exist, including a 254,500-byte archive payload per current JAXMARL lane and multi-million-byte plan-table payloads before lane batching. | Current constructors and byte ledger in §10. | Simultaneous device residency, allocation peak, or memory-bound execution. |

Paths abbreviated in this table are relative to
`src/obl/obl_train/conventions/h_group/` unless they begin with `train.py` or
`production_step.py`, which are relative to `src/obl/obl_train/`.

### 13.2 Measured observations

| Measured observation | Provenance | Scope limit |
| --- | --- | --- |
| HSM-disabled: 53 completed brackets total 0.003665080 s, mean 69.152 µs; Turn 0 was 137.500 µs. | Supplied `uv run hsm-profiler --disable-hsm` output. | CPU, five-player, one-game instrumentation floor; not semantic time. |
| HSM-enabled lowering took 23.161 s and explicit compilation 35.345 s in the fresh command. | Supplied `uv run hsm-profiler --timeout-seconds 300` output. | One process and one executable coordinate; no warm compile-cache comparison. |
| HSM-enabled Turn 0 completed in 10.923 s. | Same supplied output. | One first-execution, CPU, five-player, width-one, callback-instrumented bracket at `B=0`; no internal attribution. |
| The parent received Turn 1 start but no completion before the command exceeded 300.000 s. | Same supplied output plus progress protocol semantics in §3 and §6. | No exact Turn 1 duration and no growth curve. |
| An older issue-209 audit reports that a tiny one-update H-Group smoke remained incomplete after two minutes and was interrupted. | `docs/reference/h-group-issue-209-training-cutover-audit.md`, “Structural acceptance.” | Historical snapshot and different selected-action training workflow seam; its exact semantic coordinate/environment is unrecorded, it was deliberately interrupted, and it is not a benchmark sample. |
| No tests, profiler runs, benchmarks, Python programs, or JAX executions were performed for this report. | Authoring record in §2.3. | All new findings in this report beyond the supplied/historical timings are static source facts or derivations. |

### 13.3 Loose theoretical bounds

| Theoretical statement | Derivation class | Evidence boundary |
| --- | --- | --- |
| With all retained topology limits fixed, strict asymptotic runtime is bounded `O(1)`. | Finite fixed-shape program. | Practically hides large capacities and finite combinatorial products. |
| Observer preparation is `W_obs = O(M_arch + A_b*P_cap*C + A_b*W_actor + C*I)`. | Scalar work over fixed archive/boundary/player/card axes; §8.1. | Not an XLA memory or wall-time model. |
| Chronological compilation makes exactly `B+1` direct Knowledge-solve calls. Its reviewed upper expression is `W_chron(B) = W_plan + O(D+G+H*K_h+B*K_h) + O((B+1)*W_KS_direct(B))`. | Exact invocation count with upper-bounded solve and surrounding costs; §8.2. | Individual solves can prune differently. |
| The loose all-inner-path Early Game contribution sums to `K_h*I*B(B-1)/2 = O(B²*K_h*I)`. | Exact triangular summation of a loose per-root ceiling; §8.4. | Actual masked/non-discard bodies can be cheaper. |
| Historical exact-solve invocations satisfy `0 <= n_hist <= B*p(B) <= B(B+1) = O(B²)`. | Source-level invocation ceiling; §8.5 and §9.3. | It is not an elapsed-time bound without `X_hist`, and can be zero. |
| Actual Decision leaves are at most `J_D = product(d[i]) <= 32^E`; prefix-event scale is `N_D = 1 + sum_i product_{j<=i} d[j] = O(32^E)`. | Finite tree ceiling; §9.1. | Consistency, Guard, and semantic pruning can remove most branches. |
| Per Decision leaf, actual complete Semantic Cell combinations are at most `Q = product(q[i]) <= I^R`; traversal bodies are `O(N_Q_prefix) = O(I^R)`. | Finite equivalence-cell tree ceiling; §5.4 and §9.1. | `q[i]` is leaf-local, and no supplied count exists. |
| Physical witness attempted-child/tree scale is `N_W = O(I^C)`; literal loop bodies are `O(N_W)`. | Deliberately pessimistic finite DFS ceiling; §8.8 and §9.1. | MRV, propagation, feasibility rejection, and first-witness stopping can make it far smaller. |
| Cardinality propagation is at most `O(Z*C²*I)`, and with current `Z=(B+1)I` becomes `O((B+1)*C²*I²)`. | Maximum `C*I` passes times `Z` logical rows times `C` members; §8.7. | Stability/inconsistency can stop early; XLA may vectorize the row/member work. |
| Complete exact-copy support is `O(C⁴ + C³ + C²*I)`, not merely `O(C³)`. | `C` BFS layers × `C²` edges × up to `C` augmentations, plus reachability/support; §8.7. | It is a scalar-work upper bound, not a measured matcher duration. |
| One exact solve is bounded by `X(B)` in §8.9: fixed table scans/order plus `N_D` Decision events and at most `J_D` Semantic traversals. | Additive front end plus nested search ceiling. | No claim that the observed turn reached the ceiling. |
| The deepest historical envelope is bounded by `O(n_hist*J_D^max*Q^max*N_W^max*(W_card(B)+C⁴))`, with zero contribution for empty nested call sets. | Product of actual historical invocation count and uniform per-level maxima; §9.3. | A loose worst-case path, not an exact count and not proof of exponential growth by turn. |
| A full selected turn is the additive decomposition `W_obs + W_chron + W_history + W_fp + W_current_prepare_compile + X_current + O(1)`. | Source-call ownership; §9.4. | It does not reveal which term controls elapsed time on a backend. |

### 13.4 Plausible but unproven runtime contributors

| Runtime hypothesis | Why current structure makes it plausible | Why it remains unproven |
| --- | --- | --- |
| Fixed preparation and full-capacity plan work materially contribute even at Turn 0. | Those stages remain when `B=0`, touch large fixed axes, and precede the current solve. | No stage-level timestamp or device trace separates them from search/callback work. |
| The current exact solve is the dominant Turn 0 contributor. | It can multiply Decision assignments, Semantic Cells, witness attempts, Cardinality passes, and matching. | The supplied run exposes none of `E`, `d[i]`, `q[i]`, witness nodes, pass counts, or internal durations. |
| Physical propagation/matching dominates some exact-solve leaves. | Knowledge and witness paths rerun Cardinality propagation and complete matching; matching has `C⁴` scalar work. | Fixed `C=50`, vectorization, pruning, and XLA lowering make scalar order alone insufficient for attribution. |
| Fixed-shape logical payloads create materialization or memory-pressure cost. | Archive and plan arrays have large nested shapes and are multiplied by map width. | Constructor byte sums are not XLA live-buffer, alias, temporary, bandwidth, or peak-RSS measurements. |
| Profiler callbacks/control gating materially distort the measured duration. | The start-return value controls the HSM branch and the stop is an ordered host effect. | No callback-free same-coordinate timing exists, and source cannot determine direction or magnitude. |
| Historical replay and Mistaken Action solving explain the unfinished Turn 1. | For `B>0`, history compilation and up to `B*p(B)` historical exact solves become possible. | Turn 1 has no completed duration or work ledger; Turn 0 proves only that history is not required for severe latency. |
| Multi-lane makespan follows the hardest lane because of batched control divergence. | One profiler duration covers the full fixed-width map, and production maps 1,024 heterogeneous archives. | The supplied profiler width is one; no heterogeneous-width latency/trace evidence is present. |
| Async dispatch or runtime initialization is charged to surprising lifecycle rows. | Preparation is not explicitly synchronized and Turn 0 is the first executable iteration. | The present host progress events do not expose backend timelines or initialization events. |
| Later production calls reuse a stable executable without recompilation. | Static topology/configuration/shapes and one constructed pmapped callable are stable within `train`. | No compile log or executable identity record is present; external cache/runtime settings are unrecorded. |

Two commonly suggested explanations are not supported hypotheses here. Current
source directly contradicts “the profiler recompiles once per turn,” and the
incomplete Turn 1 does not establish “runtime is exponential in turn number.”

### 13.5 Evidence absent from the audited record

| Missing evidence | Consequence of its absence |
| --- | --- |
| Synchronized warm selected-action latency at an unchanged archive/action coordinate | First-runtime effects cannot be separated from steady-state semantic execution. |
| Callback-free and callback-instrumented timings of the same selected action and topology | Instrumentation perturbation cannot be quantified or subtracted. |
| Internal selected-path work ledger for the supplied Turn 0/Turn 1 coordinates | Beyond the source-established Turn 0 zeros for Mistaken Action passes and historical exact solves, realized Decision events, Semantic Cells, witness attempts, Cardinality passes, matching traversals, and all Turn 1 work counts cannot be tied to elapsed time. `solver/solve.py:classify_action_plan`, lines 742–747, discards final-current exact work; `projections/selected.py:_classify_action_plan`, line 59, separately discards fixed-point work; `profiler/timing_structured.py`, lines 16–33, exposes no work ledger. |
| Per-stage device/host trace spanning the profiler callback bracket and its nested `evaluate_selected_action` | Preparation, history compilation, Source graphs, fixed point, exact solve, callbacks, and idle/scheduling gaps cannot be apportioned. |
| Retained StableHLO/HLO/kernel artifacts and compile/cache logs across fresh commands or production calls | Per-turn profiler recompilation is already ruled out by source because turns inhabit one executable invocation. Backend kernel composition, cross-process/external persistent-cache reuse, and driver/backend first-use behavior remain empirically uncharacterized. |
| XLA output, temporary, alias, live-range, and peak-memory analysis for the selected executable | Logical constructor payloads cannot be converted into physical memory attribution. |
| Warm batch scaling for homogeneous and heterogeneous lane widths | Vectorization efficiency, hardest-lane behavior, divergence, and throughput curves are unknown. |
| Direct selected adapter, one production step, and complete production update timings at the same semantic coordinate | The profiler number cannot be decomposed into shared semantic cost versus production composition. |
| Production accelerator model/count, runtime-confirmed JAX/jaxlib build identity, `XLA_FLAGS`, traces, and selected-action throughput for the supplied environment | `pyproject.toml` pins JAX/jaxlib 0.4.33, but no production runtime record confirms the loaded build or hardware; no claim about real accelerator training performance follows from the CPU profiler. |
| Raw samples required by the checked-in performance contract | `docs/reference/h-group-performance-baseline.md`, lines 130–137, records that the initial Sandcastle samples were not captured; the later `docs/reference/h-group-issue-226-final-acceptance-audit.md`, lines 25–39, 104, and 166–169, confirms the required durable capture had not occurred by that audit. No required raw baseline is present in the current audited record, so no baseline-relative speed or memory claim is established here. |

### 13.6 Current source versus stale reference statements

| Older statement | Current implementation | Audit disposition |
| --- | --- | --- |
| `docs/reference/h-group-issue-220-local-propagation.md` says Cardinality propagation retains a cell-to-row incidence matrix and only queues rows incident to changed cells. | `src/obl/obl_train/conventions/h_group/solver/cardinality.py:propagate_cardinalities`, lines 20–116, runs a complete logical `table.count` row loop on every fixed-point pass and contains no incidence worklist. | The local-notification description is stale for the audited working tree. Current complexity is the full-row derivation in §8.7. |
| `docs/reference/h-group-issue-221-matching-gate.md` says production retains subset-capacity dynamic programming in `_shared_core/physical.py`. | That source file is absent. Current `solver/matching.py`, lines 41–288, implements card-to-copy-slot augmenting paths followed by alternating reachability and identity-support reduction. | The retained-subset-DP statement and its `4^C` matcher bound are stale for the audited working tree. The current matcher bound is `O(C⁴+C³+C²I)`. |
| `docs/reference/h-group-issue-209-training-cutover-audit.md` names both `evaluate_h_group_selected_action` and `SelectedActionSemantics`; `h-group-issue-214-workflow-scenario-audit.md` names the old evaluator. | Current production calls `evaluate_selected_action` and returns `FollowViolation`; those old symbols are absent. | Historical naming, not current operation/interface authority. |
| ADR-0015 and ADR-0023 describe a selected telemetry sidecar and two runtime pathways. | ADR-0024 supersedes both and current source exposes two semantic operations across three workflows. | Superseded architecture, not current dataflow evidence. |

These disagreements are documentation-age findings only. They do not show
which current implementation stage dominates runtime.

## 14. Source map

This map names the current owner of each major concept. It is an index to the
technical body, not an assertion that every listed operation dominates runtime.

| Concept | Current owner and relevant lines |
| --- | --- |
| Durable architecture and workflow boundaries | `docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md`, complete decision |
| Installed profiler entry and command lifetime | `pyproject.toml`, line 62; `src/obl/obl_train/conventions/h_group/profiler/command.py:main`, lines 122–129; `_run_timing`, lines 82–119 |
| Timing command configuration | `src/obl/obl_train/conventions/h_group/profiler/configuration.py:parse_profile_args`, lines 286–326; `src/obl/obl_train/conventions/h_group/profiler/timing_configuration.py:SelectedRolloutTimingConfig`, lines 13–43 |
| Worker isolation, timeout, process/resource supervision | `src/obl/obl_train/conventions/h_group/profiler/supervision.py:_monitor_worker`, lines 354–447; `supervise_profile_worker`, lines 585–684 |
| Worker request and workload dispatch | `src/obl/obl_train/conventions/h_group/profiler/worker.py:_config_payload` and `encode_profile_config`, lines 54–87; `decode_profile_config`, lines 163–182; `worker_command`, lines 185–195; `_run_timing_worker`, lines 253–291; `main`, lines 294–317 |
| Selected rollout construction and compiled loop | `src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_initialize_carry`, lines 110–141; `_make_rollout`, lines 286–373; `execute_selected_rollout`, lines 667–723 |
| Fixed-width profiler substitution and classification | `src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_representative_tree`, lines 144–153; `_classify_hsm_on`, lines 156–173; `_classify_hsm_off`, lines 176–185 |
| One-time lower/compile/invoke/synchronize ordering | `src/obl/obl_train/conventions/h_group/profiler/rollout_execution.py:execute_compiled_rollout`, lines 38–102 |
| Timed Turn callback control gate | `src/obl/obl_train/conventions/h_group/profiler/rollout_callbacks.py:bracket_selected_action`, lines 18–94 |
| Authoritative Timed Turn timestamps and masks | `src/obl/obl_train/conventions/h_group/profiler/timing_collector.py:TimedTurnCollector`, lines 64–195 |
| Human phase/turn presentation semantics | `src/obl/obl_train/conventions/h_group/profiler/progress.py`, labels at lines 19–29; `ProfilerProgress.observe`, lines 421–443; `terminate`, lines 462–482 |
| Profiler prevalidation and authority/archive acceptance | `src/obl/obl_train/conventions/h_group/profiler/selected_rollout.py:_prevalidate_actions`, lines 188–212; `_advance_lanes`, lines 215–269; `src/obl/obl_train/conventions/h_group/profiler/transition.py:validate_transition`, lines 65–112; `accept_transition`, lines 181–245 |
| Narrow selected semantic interface | `src/obl/obl_train/conventions/h_group/projections/selected.py:FollowViolation`, lines 36–46; `evaluate_selected_action`, lines 125–149 |
| Selected semantic composition | `src/obl/obl_train/conventions/h_group/projections/selected.py:_evaluate_selected_action`, lines 99–122; `_classify_action_plan`, lines 49–96 |
| Persistent lane and shared replay choreography | `src/obl/obl_train/conventions/h_group/replay/__init__.py:HGroupLaneState`, lines 44–53; `CanonicalReplay`, lines 87–260 |
| HSM Archive State schema | `src/obl/obl_train/conventions/h_group/replay/state.py:HSMArchiveState`, lines 197–300 |
| Observer Replay Projection construction | `src/obl/obl_train/conventions/h_group/replay/projection.py:build_observer_projection`, lines 228–358 |
| Fixed-width observer-boundary preparation | `src/obl/obl_train/conventions/h_group/replay/preparation.py:prepare_observer_boundary`, lines 138–153; `_prepare_projected_boundary`, lines 196–378 |
| Physical archive transition reduction | `src/obl/obl_train/conventions/h_group/replay/normalization.py:JAXMARLHSMAdapter.record_action_archive`, lines 108–138; `src/obl/obl_train/conventions/h_group/replay/archive.py:ArchiveReplay.record_transition`, lines 335–362 |
| Seventeen-table `ActionLocalPlan` schema | `src/obl/obl_train/conventions/h_group/solver/plan.py:ActionLocalPlan`, lines 27–67; `src/obl/obl_train/conventions/h_group/solver/capacities.py:PlanRelation`, lines 15–34 |
| Fixed-capacity plan allocation | `src/obl/obl_train/conventions/h_group/solver/plan_storage.py:_empty_tables`, lines 58–271; `empty_action_local_plan`, lines 274–286 |
| Topology, compiler, and zero-width runtime cache shapes | `src/obl/obl_train/conventions/h_group/solver/capacities.py:CacheShape`, lines 80–90; `_action_runtime_shape`, lines 225–249; `selected_runtime_shape`, lines 252–255 |
| Literal Knowledge Frames, restrictions, and copy cardinalities | `src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:_compile_knowledge_frames`, lines 76–101; `_compile_copy_cardinalities`, lines 104–159; `compile_action_local_plan`, lines 162–267 |
| Chronological actor knowledge | `src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_chronological_knowledge`, lines 161–314 |
| Accepted historical action interpretation | `src/obl/obl_train/conventions/h_group/history/interpretation.py:interpret_accepted_actions`, lines 317–436 |
| Source installation and Source graph | `src/obl/obl_train/conventions/h_group/history/source_graph.py:install_clue_sources`, lines 48–98; `compile_source_graph`, lines 325–552 |
| Historical/current clue compilation | `src/obl/obl_train/conventions/h_group/rules/clues/action_plan.py:compile_clue_action_plan`, lines 252–280 |
| Historical/current play and discard compilation | `src/obl/obl_train/conventions/h_group/rules/play_discard/plan.py:append_play_discard_action_plan`, lines 179–284 |
| Early Game prefix classification | `src/obl/obl_train/conventions/h_group/rules/play_discard/early_game.py:is_early_game`, lines 37–127 |
| Sibling clue availability for selected discard logic | `src/obl/obl_train/conventions/h_group/rules/clues/availability.py:direct_qualifying_clue_remains`, lines 28–157 |
| Mistaken Action fixed point and Source retraction | `src/obl/obl_train/conventions/h_group/history/fixed_point.py:_dependent_source_nodes`, lines 159–208; `_disable_proven_sources`, lines 211–239; `_evaluate_historical_roots`, lines 242–333; `resolve_mistaken_actions`, lines 336–469 |
| Second Source-graph/current-boundary preparation | `src/obl/obl_train/conventions/h_group/history/interpretation.py:prepare_current_action`, lines 439–483 |
| Current selected-action compilation | `src/obl/obl_train/conventions/h_group/history/interpretation.py:compile_current_action_plan`, lines 486–533 |
| Selected/historical exact-solve entry points | `src/obl/obl_train/conventions/h_group/solver/solve.py:_prepare_action_plan`, lines 452–497; `solve_historical_action_plan`, lines 670–708; `classify_action_plan`, lines 719–749 |
| Narrow exact enumeration orchestration | `src/obl/obl_train/conventions/h_group/solver/solve.py:_enumerate_narrow_action`, lines 567–659 |
| Selected dependency/relevance closure | `src/obl/obl_train/conventions/h_group/solver/decisions.py:_scoped_relevant_decisions`, lines 55–261; `relevant_decisions_for_action`, lines 264–286 |
| Decision DFS and Guard restoration | `src/obl/obl_train/conventions/h_group/solver/decisions.py:_advance_sequential_search`, lines 390–568; `run_selected_decision_search`, lines 589–652; `src/obl/obl_train/conventions/h_group/solver/state.py:restore_solver_state`, lines 90–110; `narrow_decision`, lines 113–137 |
| Selected Semantic Partition | `src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:compile_selected_semantic_partition`, lines 320–373 |
| Semantic Cell DFS and verification | `src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:traverse_semantic_cells`, lines 469–660 |
| Exact Knowledge Frame solve and cache wrapper | `src/obl/obl_train/conventions/h_group/solver/knowledge.py:solve_knowledge_frame`, lines 34–85; `solve_knowledge_frame_cached`, lines 88–291 |
| Physical witness DFS with MRV branching | `src/obl/obl_train/conventions/h_group/solver/knowledge.py:has_feasible_frame_candidate`, lines 294–487 |
| Cardinality fixed point | `src/obl/obl_train/conventions/h_group/solver/cardinality.py:propagate_cardinalities`, lines 20–116 |
| Augmenting-path matching and exact copy support | `src/obl/obl_train/conventions/h_group/solver/matching.py:_augment_matching`, lines 41–147; `_complete_copy_assignment`, lines 150–190; `enforce_copy_feasibility`, lines 203–288 |
| Selected Action License/formula activation | `src/obl/obl_train/conventions/h_group/solver/activation.py:activate_selected_action_licenses`, lines 421–507 |
| Verified-cell fold and hierarchy reduction | `src/obl/obl_train/conventions/h_group/solver/fold.py:fold_selected_semantic_cell`, lines 56–91; `src/obl/obl_train/conventions/h_group/solver/hierarchy.py:reduce_hierarchy`, lines 22–41 |
| Training runtime construction | `src/obl/obl_train/conventions/h_group/training.py:HGroupRuntime`, lines 21–60; `src/obl/obl_train/train.py:make_train`, lines 85–127 |
| Production per-lane HSM wrapper | `src/obl/obl_train/conventions/h_group/wrapper.py:HGroupWrapper.reset`, lines 53–61; `step`, lines 63–148 |
| Production environment-width `vmap` | `src/obl/obl_train/production_step.py:production_step`, lines 213–227 |
| Production rollout and update `scan`s | `src/obl/obl_train/train.py:update_agents`, rollout scan at lines 419–443 and update scan at lines 1108–1114 |
| Production device `pmap` and synchronization | `src/obl/obl_train/train.py:train`, lines 1116–1147 |
| Checked-in HSM training topology | `src/obl/obl_train/config/ippo_maxent_hsm_rcpo.yaml`, lines 5–10, 39–48, and 64–70 |

## 15. Conclusion

The present measured performance is completely unacceptable for serious
ML/RL training. The only completed HSM-enabled profiler turn took 10.923
seconds—more than ten times the stated one-second ceiling and far outside the
preferred 0.1–0.5-second range. The next bracket did not deliver a completion
event before the command-wide 300-second deadline. That establishes an urgent
runtime problem, but not a 220-second Turn 1, an exponential-by-turn curve, or
production accelerator throughput.

Current source shows that HSM is an exact, bounded convention-proof engine,
not a lightweight reward rule. One selected evaluation reconstructs
observer-legal replay, allocates all 17 semantic plan tables and populates
applicable rows in stages, re-solves chronological knowledge, rebuilds the meaning of accepted history,
resolves retracted convention Sources to a fixed point, recompiles the current
Source view, and exact-solves the selected action across relevant symbolic and
physical interpretations. Among HSM semantic state, only the archive survives
inside `HGroupLaneState` to the next turn; the wrapper separately retains raw
authority state. The prepared projection, plan, graphs, fixed-point result,
solver continuation, and Knowledge answers do not survive in the HSM lane.

The cost structure has three distinct, interacting layers:

1. **Fixed-capacity work.** Observer preparation retains 90 boundary rows;
   plan and solver operations touch large topology-derived tables and nested
   card/player/identity axes even when logical prefixes are short.
2. **Repeated history work.** Chronological compilation makes exactly `B+1`
   direct Knowledge-solve calls; accepted interpretation scans `H` slots; two
   complete Source graphs are built; and up to `B` historical actions can be
   exact-solved in each of up to `B+1` Mistaken Action passes.
3. **Nested exact search.** A solve can multiply Decision assignments, Semantic
   Cell combinations, physical witness attempts, and the Cardinality/matching
   work performed at each attempt.

The deepest risk is therefore correctly expressed as a nested upper envelope,
not as one simplistic Big-O label:

```text
Mistaken Action passes
× historical roots exact-solved per pass
× Decision assignments
× Semantic Cell combinations
× physical witness attempts
× Cardinality propagation and exact copy matching per attempt
```

The source-level historical solve count is bounded by
`B*p(B) <= B(B+1)`, Decision leaves by `32^E`, Semantic combinations by
`I^R`, and witness tree size by `O(I^C)`. Cardinality propagation has the loose
current bound `O((B+1)*C²*I²)`, while complete copy support is
`O(C⁴+C³+C²*I)`. These are finite scalar-work ceilings, not measured event
counts or proof that the observed run exhausted any tree.

Turn 0 is the decisive diagnostic constraint. At `B=0`, there is no valid
accepted historical compiler body, no Mistaken Action pass, and no historical
exact solve. Severe latency therefore exists without historical replay. The
remaining bracket still includes fixed preparation, literal/current plan work,
one chronological Knowledge solve, fixed history-shaped control, two Source
graphs, the potentially combinatorial current exact solve, and callback/device
scheduling. Present evidence does not apportion the 10.923 seconds among those
contributors.

The implementation cannot accurately be dismissed as uniformly naive. It
already uses selected dependency closure, minimum-domain-first Decision order,
Semantic Cell equivalence partitioning, MRV witness branching, monotone
fixed-point pruning, and augmenting-path matching with shared reachability.
Those algorithms reduce or share work inside the exact engine; they do not
erase the surrounding reconstruction, full-capacity axes, repeated history
solves, or remaining nested products.

Nor is the symptom explained by one recompilation per turn. The profiler
lowers once, compiles once, invokes once, and runs every turn inside that
invocation's compiled `lax.while_loop`. Its reported Turn remains a CPU,
five-player, width-one, ordered-callback measurement rather than pure kernel
time. Checked-in production instead uses two-player capacities and places the
same semantic operation inside a 1,024-lane `vmap`, 128-step rollout `scan`,
1,003-update `scan`, and device `pmap`, without profiler per-action callbacks.
The profiler proves a shared-path problem; it does not numerically predict
production makespan or throughput.

Finally, exactness is conditional on the represented proof-derived capacities,
while the selected public result does not surface several internal capacity
statuses. Logical payload byte counts are not physical XLA memory peaks, and
scalar-work Big-O is not backend wall time. With no internal work ledger for
the supplied turns, no synchronized warm same-coordinate samples, no
callback-free comparison, no executable buffer analysis, and no production
throughput record, this static audit cannot name the dominant elapsed-time
owner.

The rigorous conclusion is therefore narrower than a redesign claim but much
stronger than a generic “HSM is slow” diagnosis: current selected evaluation
rebuilds a large fixed symbolic model, repeats growing historical reasoning,
and nests several exact search spaces, while the one completed no-history
measurement is already roughly 22–109 times too slow for the preferred range.
This report deliberately stops at that explanation, its reviewed complexity,
and the limits of current evidence.
