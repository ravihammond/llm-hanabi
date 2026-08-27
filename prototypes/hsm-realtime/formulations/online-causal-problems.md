# Online and causal formulations for exact selected-action HSM

Status: Phase-4 competitive-programming problem statements. This document
does not recommend an algorithm, report a prototype result, or establish any
seed lemma from the common packet.

## Shared contract and notation

Every problem below imports **all** fields 0--17 of
[`common-problem-packet.md`](common-problem-packet.md), including its authority
order, evidence labels, exact selected-action quantifiers, 22 semantic
invariants, D01--D20 authority conflicts, capacity qualifications, benchmark
boundary, and all warnings attached to L1--L5. A research response is invalid
if it answers only the lens-specific subproblem and does not map the result back
to the complete selected-action pair.

Use the following notation in addition to the common packet:

```text
g                 generation tag
o in [0,P)        selected outer observer
e in [0,H]        evidence / selected Replay Boundary
r in [0,H)        historical root (accepted transition coordinate)
a in [0,P)        historical actor
c in [0,C)        Stable Card
i in [0,I)        physical identity
S                 canonical nonliteral Source rows, |S| <= S_src
D subseteq S      disabled Source set
X[g,o,e]          all observer-safe base evidence at one query coordinate
Phi[g,o,e,q]      complete exact formula for selected action q
```

An implementation may encode sets as bit vectors and functions as fixed-shape
tables, but the mathematical objects are sets/functions unless stated
otherwise. `ExactRoot(r,D,X)` denotes the *specified result* of the current
historical exact route, not permission to call that expensive route as an
oracle on the timed path. It returns satisfiability, universal final/rule
Violation, and capacity status under exactly the Source activation rule in
`solver/solve.py:452-507`.

Local source anchors for the causal formulations are:

- `history/fixed_point.py:82-239,242-469` for proof admission, graph
  retraction, synchronous passes, termination, and the final proof snapshot;
- `history/source_graph.py:48-99,178-255,258-552` for Source installation,
  transition/lane-local dependency nodes, and chronological graph compilation;
- `history/source_advancement.py:124-457,459-579` for relationship survival,
  ambiguity-preserving lane projection, route progress, and effective geometry;
- `solver/solve.py:452-507,567-749` for strict-past Source activation and the
  exact historical/current folds.

The five formulations intentionally overlap in HSM inputs and outputs but not
in their principal mathematical state. Each asks later researchers to find,
prove, and screen algorithms; none below is itself a `VIABLE` candidate.

---

## A1. Online lower-triangular Source-disable epochs

### 1. Title

**Maintain a synchronous, ever-growing retraction fixed point whose root
queries see only strictly earlier Sources.**

### 2. Plain-English problem statement

At fixed `(g,o,e)`, the present Mistaken Action stage repeatedly asks whether
each earlier accepted action is universally a Violation under the disabled
Sources present at the *start* of that pass. All newly justified retractions
are admitted simultaneously. Retractions are never removed during that solve,
even if the action that first justified one is not Mistaken in the final pass.
The separately published Mistaken mask is the proof snapshot from the final
completed pass.

Exploit, or disprove, the apparent lower-triangular structure: root `r`
activates only Sources born before `r`, and current dependency edges appear to
stay within a transition/lane. Reformulate the batch passes as an online epoch
problem without changing simultaneous-pass visibility, nonmonotone root truth,
capacity stops, or the final-snapshot distinction. This stage must feed the
complete exact current-action query; accelerating retraction alone is not a
successful HSM redesign.

### 3. Formal input

In addition to `Input(e)` from common field 3, receive fixed arrays:

```text
Root[r] = (valid, pre_action_boundary, actor, accepted_action_id)
Source[s] = (valid, literal, source_transition, available_boundary)
source_by_transition[r] in {-1} union S
Graph = (node_valid, node_kind, node_source_transition,
         edge_valid, edge_from, edge_to)
positive_historical_violation_possible : bool
iteration_limit = min(e + 1, configured_history_target_bound + 1)
```

Write `b_r=Root[r].pre_action_boundary`. Define, for pass-start set `D_t`:

```text
RootFit_t[r], Sat_t[r], Universal_t[r] := ExactRoot(r,D_t,X[g,o,e])
PassFit_t = AND over evaluated valid roots of RootFit_t[r]

M_t[r] = Root[r].valid
         and b_r < e
         and Root[r].accepted_action_id >= 0
         and PassFit_t
         and Sat_t[r]
         and Universal_t[r]

A(M_t) = authorized canonical nonliteral Sources reached by the exact
         _disable_proven_sources(Graph, M_t) mapping
D_(t+1) = D_t union A(M_t), with D_0 = empty

tau[s] = min({t+1 | s in A(M_t)} union {infinity})
D_t = {s | tau[s] <= t}
```

`M_t` is an arbitrary Boolean function of earlier disabled Sources unless a
stronger property is proved. In particular, do not assume it is monotone.
`PassFit_t` is deliberately global: one historical capacity failure suppresses
proof admission for the whole pass in the protected route. Literal and Grounded
Sources are never members of `D_t`.

### 4. Online update

Support these operations:

```text
APPEND(delta_e)       add accepted transition e and advance to e+1
REPAIR(b,payload)     change Grounded evidence whose dependency cone may begin b
RESET(g_new)          invalidate all state from the old generation
QUERY(q)              classify an arbitrary legal selected action at (g,o,e)
```

An ordinary append may change old ONTIC root worlds because `X[g,o,e+1]` has a
new evidence boundary. A Repair may invalidate any dependent suffix. A retained
epoch from `(o,e)` may be reused at `(o,e+1)` only under a proved evidence-
stability condition; equality of transition indices is insufficient.

### 5. Required output

The internal trust result must equal this operational loop exactly:

```text
t := 0; D := empty; changed := positive_historical_violation_possible
latest_M := empty; capacity := true
while t < iteration_limit and changed and capacity:
    latest_M, pass_capacity := evaluate every valid root against the same D;
                               admit no proof if pass_capacity is false
    D_new := D union A(latest_M)
    changed := (D_new != D)
    D := D_new; capacity := capacity and pass_capacity; t := t + 1
capacity := capacity and not changed
published_mistaken := latest_M if capacity else empty
```

Return or retain `(D, published_mistaken, universal_rule_masks, capacity)` and
then produce the common field-5 pair from the current selected formula under
that `D`. Preserve the no-loop case and the current observable behavior when a
still-changing terminal state makes capacity false.

### 6. Audited capacities

Use `P=5`, `K_live=4`, `K_h=5`, `I=25`, `C=50`, `H=72`, `H+1=73`,
`S_src=72`, `N_cls=9`, at most `B+1` passes, and at most `B(B+1)` current
historical narrow solves. The full current exact tables and `L_s=181` remain
part of the downstream query. Current dependency propagation performs six
fixed bodies (`len(SourceNodeKind)`); that constant is observable source
behavior, not evidence that arbitrary future graphs have depth six.

### 7. Exact invariant mapping

Map `X[g,o,e]` to invariants 1--6, root formulas to 7--22, and `D` only to
Convention/Derived retraction in invariants 12--13. Preserve:

- strict historical observer coordinates and no future/private leakage;
- TRUE/FALSE/UNRESOLVED application correlation;
- Source/provenance/Decision/Guard and physical-witness feasibility inside
  every `ExactRoot` replacement;
- simultaneous proof admission and within-world Violation priority;
- exact final-pass Mistaken truth separately from ever-disabled Sources;
- all unresolved D01--D20 cases as declared scope/parameters.

### 8. Current pseudocode and cost to replace

The target is the Mistaken loop in common field 8 and
`fixed_point.py:336-469`: up to `B+1` passes, each scanning every root and
running the complete narrow Decision/Semantic-Cell/witness solver. The risk is
`n_hist <= B(B+1)` multiplied by the deepest exact-solve envelope in common
field 9. The result must also avoid leaving that same catastrophic solver in a
fallback.

**HYPOTHESIS TO ATTACK.** If every proof of root `r` depends only on disable
epochs of Sources with transition `<r`, first-disable times may be computable
by a triangular recurrence. A proof must derive the recurrence from the loop,
including nonmonotone `M_t`, multiple roots/actions, no-Source transitions,
authorization, graph closure, and a distinct final proof snapshot. Check
whether the six-node graph contributes anything beyond same-transition Source
authorization in the current representation; do not assume the answer.

### 9. Allowed preprocessing and retained state

Topology-constant schedules, collision-free root-formula DAGs, dependency
cones, exact epoch certificates, pass bitsets, and observer/generation-keyed
solver summaries are allowed. Retained values are derived caches, never new
evidence. Every reused formula must carry dependencies on observer checkpoints,
Grounded Repairs, public physical facts, configuration, and capacity status.

### 10. Memory constraints

Report bytes for per-observer root formulas, Source epochs, final snapshots,
dependency indices, and temporary evaluation cuts. Compare with the current
254,500-byte lane/archive and 7,831,101-byte partial plan. An `O(H^2)` bit
matrix is not automatically forbidden at `H=72`, but its batch/device cost
must be measured; a state exponential in `H` is out of scope absent a proved
smaller parameter.

### 11. Static JAX requirements

Represent epochs/cuts/dirty roots as fixed arrays or words; use bounded
`lax.scan`/`fori_loop`/static work queues. No Python recursion, dynamic set,
per-root host call, or recompilation may occur in the selected path. Show how
heterogeneous games with different convergence depths execute under `vmap`
without changing shape and report masked-work divergence.

### 12. Hard latency target

The epoch maintenance plus full exact selected query, updates, invalidation,
and synchronization must meet common field 13: every warmed measured turn
strictly below 1.0 s, preferably maximum at or below 0.5 s. Include worst-case
`e=72`, all-roots-dirty Repair, and a nonmonotone proof pattern.

### 13. Mapping obligation

For every dynamic-fixed-point, online-DAG, or epoch analogue, map its vertex,
edge, update, round, query, and deletion semantics bidirectionally to root,
Source, dependency node, observer evidence, universal proof, and retraction.
Name exactly where assumptions such as monotone predicates, asynchronous
updates, or one stable final truth disagree with HSM.

### 14. Required research response schema

Return all 16 items in common field 15 in order. The proof section must include
an induction or counterexample for synchronous epoch equivalence; complexity
must count root-formula evaluation separately from pass scheduling; adversarial
tests must cover true-then-false roots, simultaneous discoveries, capacity
termination, evidence-boundary change, and Grounded Repair.

### 15. Incompatible assumptions and mandatory counterexamples

Reject or repair any method that assumes:

1. proof truth is monotone in `D`;
2. a Source disabled once is also Mistaken in the final pass;
3. same-pass retractions are immediately visible to later root indices;
4. a new evidence boundary cannot change an old root world;
5. different outer observers share one historical domain;
6. dependency closure may retract Literal/Grounded facts; or
7. a quick epoch scheduler is enough while `ExactRoot` retains nested search.

At minimum construct truth tables with `M_r(D_0)=true` and
`M_r(D_1)=false`, two roots first proved in one pass, an accepted play/discard
with no canonical clue Source, and a final changed pass at the iteration bound.

---

## A2. Observer-keyed incremental exact belief state

### 1. Title

**Maintain an exact multi-coordinate epistemic state under bounded public
deltas, observer rotation, and historical repairs.**

### 2. Plain-English problem statement

Replace all-90-row replay preparation and repeated observer reconstruction with
an online data structure that answers historical domain and semantic-state
queries for the current outer observer without leaking omniscient identities.
An accepted public event is small, but it changes physical state, literal clue
domains, memories, card births/zones/slots, and possibly derived Source routes.
The outer observer rotates between turns; the historical actor is a separate
coordinate. A Repair may target old evidence.

The maintained object must preserve correlated convention explanations and
joint deck feasibility. It is not a table of independent per-card masks and is
not permitted to freeze old beliefs merely because they were computed earlier.

### 3. Formal input

Receive common `Input(e)` plus a query interface for the exact domain function:

```text
K(g,o,e,b,a,c) -> uint25 identity domain, for 0 <= b <= e
R(g,o,e,b)     -> exact observer-safe replay/semantic factors at boundary b
```

`K` must implement the common field-3 rule: historical-actor-visible cards use
outer observer `o`'s evidence-bounded checkpoint domain; actor `a`'s hidden
cards use `a`'s literal domain; both intersect boundary-scoped Grounded Repairs;
unborn/removed/suffix rows are masked. Inputs also include public transition
facts, Stable Card generation/birth/owner/slot maps, literal gotten state,
remembered checkpoints, exact Source/provenance state, and overflow tags.

The functions may be represented intensionally by factors/deltas; the six-
coordinate tensor need not be materialized.

### 4. Online update

Support:

```text
APPEND(delta_e): update public physics and all affected observer summaries
ROTATE(o_new):   select the actor/outer-observer coordinate for the next query
REPAIR(b,x):     replace/add Grounded evidence and invalidate its exact cone
RESET(g_new):    generation-tagged reset
QUERY(o,e,q):    classify legal selected action q before transition e
```

Eager all-observer update and lazy bounded backlog are both admissible, but all
work required before `QUERY` is timed. A lazy design must prove a maximum
backlog (at most the events since that observer's preceding turn is only a
starting observation, not a proof when Repairs exist).

### 5. Required output

For every coordinate queried, return domain/factor values observationally
equivalent to fresh protected preparation on capacity-fitting states and then
the exact common field-5 `(follows,violates)` pair. Retained Source state must
support both maximal-history compilation and the final disabled view if the
chosen formulation needs them; these views may differ.

### 6. Audited capacities

Use `P=5`, live hand `4`, fixed hand axis `5`, `C=50`, `I=25`, `H=72`, archive
transition/boundary axes `89/90`, and at most 90 prepared actor/boundary rows in
the current path. Include `S_src=72`, 50 Source-view relationships, five clue-
compatible identity lanes, and every full-plan/downstream capacity from common
field 6. Do not infer a smaller ambiguous frontier from L1 without proving it.

### 7. Exact invariant mapping

The central obligations are invariants 1--6 and 12--13, but the state must carry
everything needed for 7--22: Stable Card meanings, focus novelty, ordered
Prompt/Finesse routes, Source/provenance, literal versus derived facts, exact
copy constraints, hierarchy, and counterfactual clue containment. Partition
all caches by `g,o,e` or prove a lossless derivation from a smaller key. Preserve
D01--D20 as scope/configuration, not belief worlds.

### 8. Current pseudocode and cost to replace

Target the full observer projection, all-90-row preparation, `B+1`
chronological Knowledge solves, two Source-graph builds, and rebuilding every
ephemeral plan in common field 8. Current retained lane state is essentially
the archive; selected Knowledge cache capacity is zero. A successful formulation
must also combine with an exact query engine that removes the severe Turn-0
nested solve.

**HYPOTHESIS TO ATTACK.** A bounded event may admit an observer-keyed
incremental state and fixed-size per-observer backlog. Determine which values
are true prefix summaries, which depend on the newly enlarged evidence
boundary, and which must be invalidated through Source-route or physical-factor
dependencies. L5's dual transducers are only a seed, not a fact.

### 9. Allowed preprocessing and retained state

Allowed state includes generation-tagged public prefix scans, literal and
remembered domain deltas, per-observer checkpoints, Grounded-repair indices,
Stable Card route cursors, exact factor DAG nodes, maximal/final Source views,
and collision-free memo tables. A representation can share observer-independent
public physics, but observer-relative semantic facts require a proof before
sharing.

### 10. Memory constraints

Report shared versus each-observer bytes and whether any array scales as
`P^2*H*C`, `P*H*C`, or the full `P*(H+1)*P*C` coordinate product. Include dirty
metadata, rollback/checkpoints, exact solver summaries, and peak `vmap` batch
temporaries. Compression must be lossless and collision-checked.

### 11. Static JAX requirements

Use fixed-shape event records, checkpoint arrays, dirty bitsets, and bounded
update queues compatible with `jit`, outer `scan`, and `vmap`. No Python map,
dynamic object graph, or host replay on the timed path. Demonstrate deterministic
behavior when batch lanes have different observers, history lengths, and repair
cones; mask inactive work without data-dependent recompilation.

### 12. Hard latency target

Charge append/backlog processing, repair invalidation, projection, exact query,
and synchronization to the complete turn. Meet strict `<1.0 s` maximum under
common field 13, including cold observer rotation, `e=72`, and a Repair whose
valid dependency cone reaches the beginning of history.

### 13. Mapping obligation

Map each analogue's version, snapshot, delta, key, query, rollback, and cache
entry to generation, outer observer, evidence boundary, historical boundary,
historical actor, Stable Card, and semantic support. Identify external models
that assume fully public state, monotone observations, no correction, or
independent variables.

### 14. Required research response schema

Return common field 15's 16 items. The proposed prototype must differentially
compare every queried coordinate against bounded fresh protected preparation,
then compare selected output. Complexity must separate append, observer catch-
up, normal query, Repair, reset, and batch makespan.

### 15. Incompatible assumptions and mandatory counterexamples

Required attacks include:

- outer observer equals historical actor;
- later revealed identity may be read at an earlier evidence boundary;
- remembered domains are archive-wide truth rather than checkpoints;
- a card slot is its stable identity;
- derived belief may be reclassified as literal evidence;
- one union mask preserves correlated Prompt/Finesse alternatives;
- ordinary append and Grounded Repair have the same invalidation cone;
- updating only the next observer hides required work outside timing.

Construct at least: observer rotation over five consecutive turns, slot shifts
after play/draw, a later reveal that must not leak backward, a Repair of an old
hidden card, ambiguous ordered connections, and an all-observers heterogeneous
batch.

---

## A3. Dynamic truth maintenance with exact reason formulas

### 1. Title

**Maintain convention conclusions and retractions in a bounded justification
hypergraph without flattening world-conditioned support.**

### 2. Plain-English problem statement

Represent every convention conclusion as a node supported by one or more exact
justifications. When an accepted event inserts evidence or Mistaken processing
disables a Source, update only conclusions whose support changes. Alternative
reasons must prevent over-retraction, while correlations and three-valued
Convention Applications must prevent over-retention.

The competitive problem is to design a deletion-capable truth-maintenance
structure whose active labels are exact Boolean formulas (or an equivalent
canonical representation) over feasible HSM worlds. A scalar reason count is
valid only when it is proved to represent the relevant quantified truth; it
cannot turn two mutually exclusive supports into one universal conclusion.

### 3. Formal input

Receive a bounded typed hypergraph:

```text
Node = Literal | Grounded | ConventionApplication | DerivedBelief |
       PlayConnection | ConnectionObligation | JustificationFormula |
       MeaningConstraint | Decision | Guard | License | PhysicalFactor

Justification j = (head, ordered parents[<=4 or proved bound],
                   source, guard_formula, world_condition, valid)
BaseLabel[n]     exact observer-coordinate fact/formula
ActiveFormula[n] = BaseLabel[n] OR
                   OR_j(head=n)(guard_j AND world_j AND AND_p ActiveFormula[p])
```

The formula semantics must distinguish TRUE in all worlds, FALSE in all, and
UNRESOLVED. Inputs include exact Source disable events from A1 semantics,
physical/cardinality factors, hierarchy rows, and all common field-3 evidence.
If cycles are possible, receive or compute a canonical SCC/operational fixed-
point schedule; do not assume a DAG from terminology alone.

### 4. Online update

Operations are insertion/deletion/change of base facts, justifications,
guards, Source availability, or physical factors after `APPEND`, `REPAIR`, and
`RESET`. Each update creates a statically bounded dirty queue. `QUERY(q)` asks
the selected counterexample/satisfiability and hierarchy folds using the exact
maintained support formulas.

Within a fixed Mistaken solve, Source deletion is inflationary. Across a new
observer/evidence coordinate, a formerly deleted Source may not be imported as
deleted unless recomputation/invalidation proves that result at the new
coordinate.

### 5. Required output

Produce exact active/support formulas or their canonical query-equivalent
representation, an overflow bit, and the common field-5 selected pair. If the
implementation exposes a reason count, its zero/nonzero and universal/existential
meaning must be formally related to the formula, including alternative and
world-exclusive reasons.

### 6. Audited capacities

Use `H=72`, `S_src=72`, six Source node kinds, five identity lanes, at most
`V_cap=3,600` provenance rows with four parents, `D_cap=1,058`, `G_cap=112`,
`L=19,862`, `L_s=181`, `PS_cap=3,360`, `Phi_cap=400`, and every remaining table
capacity in common field 6. These are upper storage axes, not proof that every
semantic dependency is binary or that every graph depth is six.

### 7. Exact invariant mapping

Map base nodes to literal/Grounded facts without retraction (invariants 4--5,
13), Source-bearing nodes to applications and provenance (8--13,21), ordered
hyperedges to Prompt/Finesse prerequisites (9--11), physical factors to exact
copy feasibility (1,6), and output nodes to rule hierarchy (14--20,22). Stable
Card and observer/evidence keys are part of node identity. Preserve peer
applications unless an explicit Meaning Constraint imposes cardinality.

### 8. Current pseudocode and cost to replace

Target whole-history Source graph rebuilding, fixed six-body dependency
propagation, recompilation of derived relationships, and repeated relevance
closure in common field 8. The formulation must also prevent Decision/Semantic-
Cell/witness enumeration from merely moving into `world_condition` evaluation.

**HYPOTHESIS TO ATTACK.** Exact formula hash-consing plus counted identical
justifications might permit event-driven retraction. Establish whether the
current dependency relation is acyclic and transition-local, then determine
what additional cross-transition causal support is implicit in route
advancement rather than explicit graph edges.

### 9. Allowed preprocessing and retained state

Allowed: canonical typed node/edge schedules, full-equality hash-consing,
reference counts for *identical exact formulas*, reverse dependency indices,
observer-keyed labels, support certificates, and bounded SCC schedules.
Forbidden: an unchecked digest, scalar count that loses guard/world identity,
or provenance deletion without alternate-support analysis.

### 10. Memory constraints

Report node, hyperedge, canonical formula, reverse-index, dirty-queue, and
solver-factor bytes. Bound formula growth: a shared DAG may be polynomial in
its nodes but its number of distinct nodes can still be exponential. State the
parameter and hard cap; include batch multiplication and garbage/invalidation
behavior without dynamic allocation.

### 11. Static JAX requirements

Use structure-of-arrays typed nodes, padded parent lists, fixed reverse-edge
segments, integer formula IDs with collision-free equality, and bounded
event-driven queues. Show JAX lowering for deletion cascades, alternate support,
SCCs if present, and overflow. No Python graph library or per-turn allocator.

### 12. Hard latency target

The complete update cascade plus physical/exact selected query must satisfy
common field 13. Benchmark maximum-fanout deletion, all-alternate-support
changes, maximum history, Repair from boundary zero, and heterogeneous batches;
all warmed turns must remain `<1.0 s`.

### 13. Mapping obligation

For each truth-maintenance analogue, map datum, assumption, justification,
label, nogood, reason count, deletion, and query to exact HSM types and
quantifiers. Identify assumptions about propositional independence, monotonic
logic, stable environments, single justification, cycles, or host-side pointer
graphs that HSM violates.

### 14. Required research response schema

Return the 16 common field-15 items. The proof must cover both no-over-retraction
and no-over-retention per feasible world, plus selected universal/existential
fold equivalence. Prototype tests need deletion order permutations, duplicate
reasons, mutually exclusive reasons, cyclic/adversarial graphs if admitted,
Source disable, Repair, and exact physical correlation.

### 15. Incompatible assumptions and mandatory counterexamples

At minimum refute naive schemes with:

1. `n` has two live supports; deleting one must retain `n`;
2. supports `x` and `not x` are mutually exclusive, so scalar count two does
   not make `n` universally true;
3. a Source-derived conclusion and literal clue share a card but have distinct
   retraction authority;
4. a Prompt connection keeps ordered candidate/provenance alternatives whose
   union domains match but obligations differ;
5. a first disable remains in `D` after its proving root becomes false in the
   final pass; and
6. a Repair removes and later reinstates an alternate exact justification.

---

## A4. Differential maintenance of a nonmonotone operational fixed point

### 1. Title

**Maintain a bounded-round recursive relational query with deletions,
universal aggregates, and synchronous inflationary state.**

### 2. Plain-English problem statement

Express replay preparation, Source progression, Mistaken proofs, retractions,
and selected classification as relations or finite factor-valued views. An
accepted event changes a small set of base tuples. Maintain the exact derived
views by delta propagation instead of rerunning all historical joins and
solvers.

This is not ordinary monotone reachability: universal Violation is an aggregate
over feasible worlds; disabling a Source changes those worlds; a proof may
become false later; and the current loop nevertheless retains every prior
disable. The required semantics is the protected synchronous operational loop,
not whichever least model an off-the-shelf Datalog engine chooses.

### 3. Formal input

Use finite relations keyed by the full observer coordinate, including:

```text
BaseEvent(g,o,e,r,...), Literal(...), Grounded(...), PublicPhysical(...)
Application(root,source,lane,...), Depends(parent,child)
ActiveAt(t,source), WorldFactor(t,root,...), RootProof(t,root,...)
RetractAt(t,source), EverDisabled(t,source), FinalProof(root,...)
SelectedLicense(q,...), Hierarchy(...)
```

The specification contains an exact finite operator `F_X` whose synchronized
round is:

```text
Proof_t       := exact universal-root aggregate under D_t
Retract_t     := authorized dependency projection of Proof_t
D_(t+1)       := D_t union Retract_t
```

with the stopping/capacity/final-snapshot semantics of A1. Rule relations must
also encode ordered prerequisites, Decisions/Guards, supported domains, joint
physical copies, and hierarchy rather than delegate them to an unspecified
black box.

### 4. Online update

`APPEND` inserts base tuples and advances version; `REPAIR` may delete and
insert historical tuples; `RESET` changes generation; `QUERY` asks the exact
selected result. Maintain positive and negative deltas to all affected views.
Updates to outer observer/evidence boundary are explicit keyed tuples, not a
global mutable “current knowledge” fact.

### 5. Required output

At each query version, return relational views equivalent to fresh preparation,
the exact completed `(D,FinalProof,capacity)` operational fixed point, and the
common selected pair. Output false/false on no feasible selected world. Do not
confuse `FinalProof` with `exists t: RootProof(t,root)`.

### 6. Audited capacities

Use all common field-6 axes: `P=5`, `C=50`, `I=25`, `H=72`, `S_src=72`,
`D_cap=1,058`, `G_cap=112`, `F_cap=1,460`, `IR_cap=77,098`, `Z_cap=1,825`,
`L=19,862`, `V_cap=3,600`, physical/formula rows `3,360/400`, and at most
`H+1=73` synchronization rounds. Fixed padded rows and logical prefixes must
remain distinct in complexity accounting.

### 7. Exact invariant mapping

Show a relation/factor for every invariant 1--22: observer checkpoints and
Stable Cards; literal/Grounded/derived separation; focus; application states;
identity-correlated ordered connections; Source/retraction provenance; all
rule families/configuration conflicts; Decision/Guard/Meaning Constraint;
physical witnesses/copies; hierarchy and counterfactual clues. State the exact
stratum/round containing each relation and why it cannot observe future tuples.

### 8. Current pseudocode and cost to replace

Target repeated fixed-capacity scans, all historical compilers, two Source
graphs, `B+1` chronological solves, `B(B+1)` historical exact solves, and the
nested current exact search in common fields 8--9. Relational syntax alone is
not progress if joins materialize the same Cartesian products.

**HYPOTHESIS TO ATTACK.** Incremental view maintenance with provenance and
bounded synchronized epochs might share work across roots and updates. Unlike
A1, this formulation does **not** assume lower-triangular Source dependencies;
it asks whether a general delta/relational plan can maintain the full operator.
Prove stratification or define an explicit bounded operational evaluation when
negation/universal aggregation makes standard semantics inapplicable.

### 9. Allowed preprocessing and retained state

Allowed: compiled join orders, semiring/provenance annotations, positive and
negative delta relations, arrangements/indices, bounded version checkpoints,
static strata and epoch schedules, and exact factor representations. Every
arrangement key includes generation/observer/evidence dependencies or proves
safe sharing. Dynamic engine threads or host callbacks are forbidden.

### 10. Memory constraints

Bound every materialized relation and arrangement under audited capacities.
Report tuple width, padded capacity, valid prefix, retained versions, delta
logs, indices, factor DAGs, and peak contraction/join buffers. Reject a plan
whose intermediate join is exponential in `H`, `C`, or all explanation
variables without a proved small-width decomposition.

### 11. Static JAX requirements

Lower relational operators to fixed arrays, sort/segment/scatter primitives,
bitsets, and bounded scans. Define deterministic duplicate consolidation,
deletion counts, epoch barriers, overflow, and masked heterogeneous batches.
No data-dependent shape, compilation, or Python scheduling on the timed path.

### 12. Hard latency target

The complete delta maintenance, fixed point, current exact query, and device
synchronization must stay `<1.0 s` for every declared warmed turn, with common
field-13 reporting. Stress dense joins, maximal negative deltas, 73 rounds if
reachable, late Repair, and batch widths through saturation.

### 13. Mapping obligation

Map external tuple/update/query/stratum/aggregate/provenance/arrangement notions
to concrete HSM coordinates and state. For each source, state whether its model
supports deletions, recursive negation, universal quantification, synchronous
rounds, fixed capacity, and JAX lowering. “Datalog-like” without this mapping
is `SCREENED OUT`.

### 14. Required research response schema

Return all 16 common field-15 items. Include the relational program or operator
pseudocode, a semantics proof against the operational loop, worst-case
intermediate sizes, update versus from-scratch bounds, and a prototype plan
that differentially compares complete output rather than join microbenchmarks.

### 15. Incompatible assumptions and mandatory counterexamples

Test deletion under negation, a universal aggregate changing after one world is
removed, a root true then false across epochs, simultaneous proof barriers,
outer-observer rotation, and Repair that deletes base tuples. Screen out engines
that are monotone insert-only, use asynchronous convergence, lack exact
provenance, materialize unbounded tuples, or require host-managed dynamic data.

---

## A5. Convention-rule automata with persistent route cursors

### 1. Title

**Compile H-Group convention families into observer-relative finite
transducers while preserving a correlated set of explanation routes.**

### 2. Plain-English problem statement

Instead of recompiling every historical rule table at each turn, precompile
the convention logic into finite transition tables. Persistent configurations
advance on accepted public events. A configuration records which Stable Cards,
focus meaning, identity lane, Prompt/Finesse prerequisite, candidate cursor,
Source, and obligation it represents. Multiple unresolved configurations may
coexist in a shared exact DAG.

Given a selected legal action, apply a noncommitting query transition (including
the exact Counterfactual Post-Clue Projection for clue candidates), combine the
result with joint physical feasibility and hierarchy, and return the exact
pair. A single deterministic route, unioned identity set, or heuristic Occam
choice is not equivalent.

### 3. Formal input

Offline input is the declared H-Group rule/configuration specification and
five-player topology. Online input is common `Input(e)` represented as an event
alphabet containing action kind/actor/target/value, touch/focus geometry,
Stable Card movement/birth/reveal, public stack/discard/token/life state,
literal observer-domain deltas, and Grounded Repair records.

A logical route configuration has at least:

```text
(g,o, source_transition, source_id, relationship_id,
 focus_card, focus_identity_mask, meaning_kind,
 ordered_prerequisite_identities[<=K_h], prerequisite_index,
 prerequisite_kind/owner,
 ordered_candidate_cards[<=K_h], candidate_cursor,
 connection_status, obligation_id, support/provenance_formula,
 rule/configuration state, valid, overflow)
```

Researchers must prove a smaller or larger sufficient state. Physical worlds
remain exact factors over Stable Cards and copies; they are not necessarily
automaton states.

### 4. Online update

```text
ADVANCE(delta_e)   commit one accepted public transition to every affected
                   observer/configuration lane
QUERY(q)           execute a pure noncommitting selected-action transition
DISABLE(D)         project exact Source retractions without losing alternatives
REPAIR(b,x)        invalidate/replay or update the exact affected route suffix
RESET(g_new)       clear/tag all configurations
```

The order is query-before-accepted-transition. If maximal and final Source
views are both retained, specify how `ADVANCE` updates each and how a changed
disable set affects prior route progress. Repair replay is allowed only with a
proved fixed bound and measured full cost.

### 5. Required output

Produce exact active applications, connections, obligations, meanings, and
support formulas required by the current selected query, then the common
field-5 pair. The transducer state itself is not observable, but deterministic
focus/tie-breaking and capacity behavior are. A candidate clue query may add
literal clue facts and jointly supported meaning only—never a reveal, draw,
turn advance, or future response.

### 6. Audited capacities

Use `P=5`, `K_live=4`, fixed route widths `K_h=5`, `I=25`, `C=50`, `H=72`,
five clue-compatible identity lanes, 50 Source-view relationships, 288 focused
interpretations/connections, 1,152 prerequisites, 576 witnesses and
obligations, 288 progress rows, `S_src=72`, and all exact-query capacities in
common field 6.
Do not infer that these current table counts are a minimal automaton-state
bound.

### 7. Exact invariant mapping

Map rule-machine state to every invariant 7--22 and event/evidence state to
1--6. In particular preserve deterministic focus, side-touch separation,
coexisting Play/Save, ordered no-skip Prompt, Finesse owner/readiness, Stable
Card cursor movement, identity-correlated alternatives, Source retraction,
three-valued applications, all rule families and priority, exact copies, and
counterfactual containment. Parameterize/limit D01--D20 explicitly.

### 8. Current pseudocode and cost to replace

Target the two chronological Source graph scans, effective-geometry projection,
all fixed `H=72` historical compiler roots, 40 sibling-clue bodies per root,
Early-Game prefixes, and rebuilding relationship/rule tables in common field 8.
Automata do not by themselves remove the current Decision x Semantic Cell x
witness multiplier; the formulation must connect to a fundamentally better
exact query representation.

**HYPOTHESIS TO ATTACK.** A topology-constant rule transducer with persistent
route cursors may make normal updates proportional to touched configurations.
Prove that the route state is Markov-sufficient under observer boundaries,
Source disable changes, ambiguity, and Repairs. Determine whether exact
minimization/sharing is possible without merging configurations that future
events distinguish.

### 9. Allowed preprocessing and retained state

Allowed: offline transition tables, deterministic focus tables, static route
schemas, exact minimized automata or decision diagrams with equivalence proofs,
per-observer configuration bitsets, maximal/final route states, rollback
checkpoints, and factor templates shared across games. Runtime data-dependent
automaton construction is allowed only inside fixed arrays/queues.

### 10. Memory constraints

Report shared compiled-table bytes, per-game/per-observer configuration bytes,
route multiplicity, provenance DAG size, rollback state, exact physical-factor
state, and temporary query buffers. Bound the number of simultaneously live
configurations as a function of `H`, five lanes, prerequisites, and ambiguity;
do not hide exponential determinization or cross-product tables offline.

### 11. Static JAX requirements

Represent transition tables and configurations as dense/padded arrays, masks,
integer state IDs, and bounded segmented updates. `ADVANCE`, `QUERY`, retraction,
and repair must be pure JAX with static shapes, no Python dispatch, no host
callback, and deterministic overflow. Explain `vmap` behavior when games take
different rule branches and carry different numbers of active routes.

### 12. Hard latency target

Time committed state maintenance plus the full selected query and synchronization.
Every warmed turn, including maximum active routes, late history, full invalidation,
and heterogeneous batches, must remain `<1.0 s` under common field 13; preferred
maximum is `<=0.5 s`.

### 13. Mapping obligation

For every string/stream automaton, register automaton, symbolic transducer,
runtime-verification, or parser analogue, map alphabet symbols, state, register,
nondeterministic branch, acceptance, rollback, and query to exact HSM events,
Stable Cards, explanations, Sources, obligations, feasibility, and selected
hierarchy. Identify finite-alphabet, bounded-register, determinization,
monotone-stream, or no-correction assumptions that fail.

### 14. Required research response schema

Return all 16 common field-15 items. Supply a complete state-sufficiency
argument, transition pseudocode, bound on active configurations, JAX table
layout, and prototype plan. Differential tests must cover each convention
family, source retraction, identical-domain/different-route alternatives,
observer rotation, Counterfactual Post-Clue isolation, and Repair.

### 15. Incompatible assumptions and mandatory counterexamples

Construct and preserve cases where:

1. two focus-identity lanes have the same current domain but different ordered
   prerequisites;
2. a successful candidate play disambiguates only the lane that owned it;
3. a surviving Prompt/Finesse obligation follows a Stable Card through slots;
4. disabling an earlier Source changes effective gotten/finesse geometry;
5. a clue query is evaluated but not accepted, so no future state advances;
6. two observer coordinates see different historical domains; and
7. Repair changes an earlier route decision.

Screen out deterministic single-route machines, union-only belief states,
unbounded backtracking parsers, or automata that accelerate compilation while
leaving catastrophic exact world enumeration intact.

---

## Material-distinctness matrix

| Formulation | Principal maintained object | Update algebra | Nonmonotonicity mechanism | Main current multiplier attacked | Defining failure mode |
| --- | --- | --- | --- | --- | --- |
| A1 Source-disable epochs | First-disable cuts plus separate final proof snapshot | Synchronous set growth over exact root predicates | Ever-disabled state coexists with nonmonotone per-pass truth | Up to `B(B+1)` historical narrow solves | Treating final truth as first-disable truth or making same-pass updates visible |
| A2 observer-keyed belief | Versioned epistemic factors keyed by `(g,o,e,b,a,c)` | Public delta, observer catch-up, exact invalidation | Evidence/Repair can revise old derived views | All-90 preparation, chronology reconstruction, zero retained cache | Collapsing outer observer with historical actor or leaking later/private facts |
| A3 truth maintenance | Typed justification hypergraph with exact support formulas | Insert/delete cascade and alternate-support accounting | Formula-labelled reasons and retraction | Source/provenance rebuild and repeated relevance propagation | Scalar reason counts flatten mutually exclusive worlds |
| A4 incremental relational views | Delta relations/arrangements for the complete bounded operator | Positive/negative deltas across explicit strata/epochs | Operational synchronous recursion with universal aggregates | Whole-history joins, fixed scans, repeated solvers | Applying monotone/asynchronous Datalog semantics to the protected loop |
| A5 rule transducers | Correlated set/DAG of convention route configurations | Compiled event transition and noncommitting query transition | Source-conditioned route invalidation/rollback | Historical rule and Source recompilation | Determinization or domain union merges future-distinguishable routes |

These are materially distinct lenses: A1 specializes the fixed-point schedule;
A2 specializes observer/evidence versioning; A3 specializes causal support and
deletion; A4 treats the entire computation as an incrementally maintained
relational operator without assuming triangularity; and A5 compiles temporal
convention recognition into route machines. A later architecture may combine
them only after each imported invariant and its interaction cost is proved.
