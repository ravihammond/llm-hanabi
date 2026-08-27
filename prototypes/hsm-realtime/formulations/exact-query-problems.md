# Exact-query competitive formulations for selected-action HSM

Status: Phase-4 research prompts, not candidate recommendations or measured
results.

## Imported contract and notation

Each of B1--B6 is a distinct instance of all numbered fields 0--17 and every
seed warning in [`common-problem-packet.md`](common-problem-packet.md). That
import is normative: a solver may change representation and evaluation order,
but not the selected-operation boundary, evidence coordinates, output
quantifiers, exact physical correlations, convention coverage, capacity
qualifications, JAX constraints, benchmark boundary, or required response
schema. The superseding `DISPATCH` recheck in
[`problem-packet-semantic-review.md`](../evidence/reviews/problem-packet-semantic-review.md)
has been applied. L1--L5 remain hypotheses to attack, not facts.

Every problem uses the following common finite bounds:

```text
P=P_cap=5, K_live=4, K_h=5, I=25, C=50, H=72, H+1=73,
T=89, A_b=90, canonical actions=49 including No-op 48,
clue-compatible lanes=5, Source-view relationships=50,
L_s=181, direct-predicate width=4, N_cls=9,
D_cap=1,058, G_cap=112, F_cap=1,460, IR_cap=77,098,
Z_cap=1,825, Sources=72, Provenance=3,600,
Physical Predicate Sets=3,360, Predicate Formulas=400,
Connections=288, Prerequisites=1,152, Witnesses=576.
```

The larger inherited table capacities and nested payload widths remain in
force even where a lens does not repeat them. `B<=H`, relevant Decision domain
widths are at most 32, and identities use exact deck multiplicities
`3,2,2,2,1` per suit. A redesign may prove smaller sufficient capacities, but
must publish explicit overflow behavior and match supported capacity-fitting
inputs.

### Non-independence rule for all six problems

No prompt permits replacing a joint feasible-world relation by the Cartesian
product of marginal card domains, application truth values, connection
alternatives, or supported edges. An identity bit supported for card `c` means
that some *joint* world contains that edge; different supported bits may belong
to incompatible worlds. Any use of supported domains must either retain the
correlation needed by every downstream physical predicate or prove that the
semantic partition makes those predicates constant on the quotient cell.

The current dangerous spine imported by every problem is:

```text
prepare/compact selected plan and compute dependency closure
enumerate Decision assignments (J_D <= product d[i] <= 32^E)
  solve the base Knowledge Frame
  enumerate Semantic Cell combinations (Q <= product q[i] <= I^R)
    solve the constrained Knowledge Frame
    find a joint physical witness (loose tree scale N_W=O(I^C))
      repeat cardinality propagation and exact-copy matching
    activate licenses, reduce Violation over Follow, and fold
```

One current narrow solve has a loose deepest path
`O(J_D*Q_max*N_W*(W_card(B)+C^4))`; the full turn may invoke historical
narrow solves up to `B*p(B)<=B(B+1)` times. This is a theoretical envelope,
not measured multiplicity. Turn 0 nevertheless measured 10.923 seconds in the
CPU callback profiler with no historical exact solve. Each problem must remove
a structural multiplier or rebuild and must be judged as part of the complete
path, not as a favorable isolated kernel.

## B1. Three counterexamples instead of world enumeration

### 1. Title

**Online exact selected-action HSM as three shared finite-domain
counterexample queries.**

### 2. Plain-English competitive problem

Compile one selected root into a finite relation `Phi` whose models are exactly
the feasible, observer-safe, hierarchy-ready interpretations represented by
the protected solver. Without enumerating Decision leaves, Semantic Cells, or
physical witnesses as separate nested loops, answer whether `Phi` has any
model, whether a model lacks final Follow, and whether a model has final
Violation. For an accepted historical root, also answer whether every model
has each required rule/final Violation so Mistaken Action can use the same
engine.

The challenge is not merely translating rows to clauses. It is proving that a
model of `Phi` corresponds to the current symbolic-cell fold even where
licenses inspect *supported* physical domains, formulas are three-valued before
partitioning, and convention alternatives remain correlated.

### 3--5. Formal input, online update, and output

In addition to `Input(B)` and `Delta(B->B+1)` from the common packet, receive a
compacted selected plan with active Source mask and fixed arrays for relevant:

```text
Decision variables X_d in the compiled uint32 domains;
physical identity variables Y_c in 0..24 for every valid Stable Card;
optional auxiliary variables for correlated Connection, Witness, Provenance,
  predicate-set, formula, and application states;
exact-copy capacity constraints and every guarded/source-gated restriction;
selected Follow/Violation license rows and the nine-classifier hierarchy.
```

An update may append/remove a factor, narrow or widen a literal domain, change
Source availability, or invalidate an old coordinate after a Grounded Repair.
All compiled state is keyed by generation, selected outer observer, evidence
boundary, historical boundary, historical actor, and Stable Card where
applicable. Widening is not handled by monotone deletion alone.

Required selected output is computed by shared exact queries:

```text
sat        = exists z: Phi(z)
bad_follow = exists z: Phi(z) and not FinalFollow(z)
violation  = exists z: Phi(z) and FinalViolation(z)
follows    = sat and not bad_follow
violates   = violation
```

For each historical predicate `V_j`, return
`universal_V_j = sat and not SAT(Phi and not V_j)`. Empty `Phi` makes every
observable Boolean false. Within a model, any Violation suppresses Follow.

### 6--9. Bounds, invariants, current cost, and target formulation

All common capacities apply, especially `D_cap=1,058`, domain width 32,
`C=50`, `I=25`, `L_s=181`, `N_cls=9`, `PS_cap=3,360`, and `Phi_cap=400`.
The response must give exact variable, clause/factor, literal, occurrence-list,
and solver-step capacities derived from those axes rather than assume a small
instance.

The current subpath to replace is explicitly:

```text
Decision DFS -> base solve -> Semantic Cell DFS -> constrained solve
             -> witness DFS -> propagation/matching -> license/hierarchy fold,
```

with loose nested risk `J_D*Q_max*N_W*(W_card+C^4)` per narrow solve and up to
`B*p(B)` historical invocations.

`Phi` must encode both directions of the following correspondence:

```text
model of Phi
  <-> one consistent relevant Decision valuation plus one jointly feasible
      physical interpretation under restrictions, Sources, Guards,
      Provenance, Connections, Prerequisites, Witnesses, cardinalities,
      exact copies, and every selected semantic predicate.
model label
  <-> the same positive/negative license activation and hierarchy result that
      the protected cell fold obtains.
```

It must preserve invariants 1--22 and discrepancies D01--D20 from the common
packet. In particular, a direct physical license conjunction cannot be encoded
as independent `exists identity` facts for its cards. Either evaluate it on a
complete physical model or prove a quotient construction whose atoms are
constant on every feasible cell. Source/retraction state is input to a query,
not an unconstrained SAT choice.

Investigate a shared multi-query DPLL/CSP solver: one base propagation state,
three assumption literals or terminal labels, learned nogoods valid under
explicit generation/evidence keys, and exact full-equality cache keys. Report
worst-case time in variables/domain widths/constraints and the static step
ceiling. Generic SAT remains exponential; “three SAT calls” is not a latency
bound and cannot be `VIABLE` while an exact overflow fallback retains the old
nested tree.

### 10--13. Retained state, memory, JAX, and hard gate

Allowed retained state includes topology-constant clause templates, immutable
incidence lists, exact learned nogoods with proved invalidation, phase-saving
that affects order only, and a fixed solver continuation. Generation reset,
observer change, Source changes, Repairs, and domain widening require explicit
invalidation. No cache entry may derive authority from private/future facts.

Represent variables, domains, clauses/factors, watches, trails, decision stack,
and three query lanes in statically bounded arrays. Lower all control through
bounded `lax.scan`/`lax.while_loop`; no recursion, Python loop, host solver,
callback, unchecked hash, or shape-triggered recompilation. Specify `vmap`
behavior for heterogeneous games, divergence at hard instances, per-lane and
shared bytes, peak trail/nogood memory, and batch makespan through saturation.

The complete update-plus-selected-query path must have warmed maximum below
1.0 second on declared hardware, preferably maximum at most 0.5 second (or p99
at most 0.5 with maximum below 1.0). Compile, first call, invalidation, maximum
history, ambiguity, batches, and synchronization are measured separately as in
the common contract.

### 14--15. Bidirectional analogy and required response

Map finite-domain variables, clauses, propagation, assumptions, nogoods, and
model labels to and from every HSM table they replace. Name the exact clause or
auxiliary construction for Guard TRUE/UNRESOLVED/IMPOSSIBLE, positive and
negative licenses, physical DNF/formula truth, support, and hierarchy. Identify
where ordinary SAT assumptions fail: observer coordinates, joint copy support,
non-monotone retraction, and fixed-capacity quirks.

Return all 16 items in common §15, in order. Additionally provide (a) a formal
cell-model bijection or a reachable counterexample, (b) CNF/CSP size at audited
maxima, (c) the exact static exhaustion response, and (d) differential cases
where two marginally supported identities cannot coexist. Verdict must be
`SCREENED OUT`, `CONCEPTUAL`, or `VIABLE`; authors may not self-approve a
finalist.

### Falsification cases

- Two direct predicate atoms are separately supported but no joint assignment
  satisfies both.
- A predicate is possible but not proven before partitioning; NOT reverses
  possible/proven rather than one Boolean.
- Positive and negative license rows for the same classifier coexist, and
  Violation suppresses a Follow from a different classifier.
- A Decision value changes a Guard, Source/Provenance reachability, physical
  restrictions, and final classification together.
- `Phi` is satisfiable but neither Follow nor Violation is active; or `Phi` is
  empty.
- A later evidence boundary or Repair widens/narrows an old root formula, making
  a retained nogood stale.

## B2. Eliminate variables along a bounded interaction frontier

### 1. Title

**Online exact selected-action HSM as treewidth-parameterized Boolean-semiring
factor elimination.**

### 2. Plain-English competitive problem

Build a factor graph whose variables retain the correlated HSM choices and
physical identities. Compute the three selected quantifiers by eliminating
variables in a fixed order and contracting factors over the Boolean semiring,
sharing intermediate buckets across `sat`, `bad_follow`, and `violation`.
Incrementally recompute only buckets downstream of changed evidence. Determine
whether the exact graph has a provably small induced width on every supported
five-player turn; reject the lens if one convention family creates a large
clique or if an exact fallback misses the latency bound.

### 3--5. Formal input, update, and output

Translate the compact selected query to variables for relevant Decisions,
ambiguous Stable Cards, correlated application/connection/witness alternatives,
and any support-summary state proven necessary. Factors encode literal and
grounded domains, Guard/Source/Provenance gates, ordered packages, cardinality
and exact copies, physical predicate sets/formulas, licenses, and hierarchy.
Each factor declares its ordered scope and dense or sparse truth table.

`Delta` dirties base factors and every cached elimination bucket reachable in
a static bucket-dependency DAG. Evidence or Repair may add, delete, narrow, or
widen factors; Source retraction is not assumed monotone across query
coordinates. Query before transition, with all required dirty recomputation
inside timing.

Evaluate three terminal channels over the same relation:

```text
OR_z Phi(z), OR_z [Phi(z) & !FinalFollow(z)],
OR_z [Phi(z) & FinalViolation(z)]
```

and historical universal Violation by complement-counterexample channels.
The empty relation maps to `(false,false)`.

### 6--9. Bounds, semantics, current cost, and algorithm question

Use every common maximum. Define `n`, maximum domain `k<=32` (identities 25),
factor count `m`, maximum arity `a`, induced width `w`, and maximum materialized
bucket entries. A conventional dense ceiling is `O(m*k^(w+1))` time and
`O(m*k^w)` space; use mixed-domain products rather than hiding 25/32 behind one
`k`. These bounds must include exact-copy/global-cardinality factors or a proved
decomposition of them.

Current evaluation nests Decision leaves, semantic cells, and physical witness
branches before folding, with loose deepest product
`J_D*Q_max*N_W*(W_card+C^4)` and historical multiplier `B*p(B)`. The proposed
replacement is `construct dirty factors -> eliminate buckets in fixed order ->
read three terminal channels`; its claimed sharing must be charged explicitly.

The bidirectional invariant is that assignments with nonzero factor product
are exactly the protected solver's verified observable interpretations, and
that elimination preserves existential projection without merging assignments
that differ on any downstream semantic atom. Supported-domain requests are
additional existential projections of the *same* relation, not independent
marginals later multiplied together.

Compare the factor contraction with the imported
`Decision x Semantic Cell x witness` traversal and `B*p(B)` repetitions.
Quantify whether elimination shares subproblems across those axes and whether
incremental buckets remove history rebuilds. A favorable measured `w` is not a
universal bound. Produce a constructed maximum-width legal instance or a proof
that HSM incidence structure bounds `w`; otherwise the worst case remains
exponential and the result is at most `CONCEPTUAL`.

### 10--13. State, memory, JAX, and hard gate

Pre-game work may compile factor templates, an elimination order, tensor
layouts, and bucket dependency maps. Runtime may retain exact bucket tables
keyed by the full observer/evidence/generation coordinate and exact factor
versions. Dirty propagation must invalidate every descendant; topology changes
must select among precompiled fixed templates rather than trigger compilation.

Use padded mixed-radix factor arrays, valid masks, fixed bucket slots, Boolean
OR/AND reductions, and bounded dirty queues. The same packet covers exact
tensor-network contraction as an implementation of variable elimination:
investigate fixed `einsum`/gather/reduce kernels, pairwise contraction trees,
and semiring scheduling without counting tensor spelling as another algorithm
family. Explain whether sparse factors can remain static without data-dependent
allocation and whether dense tables fit batches `1,2,4,8,...`. Report
per-bucket peak, retained per-observer state, temporary contraction memory,
SIMD divergence, whole-batch makespan, throughput, and compilation size. No
host elimination or contraction planner may run on the timed path.

The same complete-path sub-second maximum and preferred margin from B1 apply.
An order whose largest audited bucket cannot fit predictable memory or execute
under the gate is screened out even if average width is low.

### 14--15. Bidirectional analogy and required response

Map graph variables/factors/buckets/messages in both directions to Decisions,
Guards, Sources, provenance, identities, packages, physical predicates,
licenses, and hierarchy. For every claimed decomposition, state the separator
variables that prevent a false independence. Identify incompatibilities with
tree-structured inference, pairwise-only factors, monotone updates, and
probabilistic marginal semantics.

Return common §15's 16 items plus: factor-scope inventory, elimination-order
construction, induced-width certificate for every test plan, maximum-capacity
table bytes, dirty-bucket invalidation proof, and an adversarial width
generator. Give a funnel verdict without self-approval.

### Falsification cases

- One identity Decision joins many historical connection packages and creates
  a large separator.
- Exact deck copies connect all currently represented cards if encoded as one
  factor.
- Eliminating a card before retaining all predicate atoms destroys the output
  distinction.
- A Repair changes an upstream factor while a cached downstream bucket appears
  shape-identical.
- Two games have the same active factor count but very different width and
  contraction traffic.

## B3. Compile the feasible relation into a canonical decision diagram

### 1. Title

**Online exact selected-action HSM as a reduced MDD/BDD shared knowledge DAG.**

### 2. Plain-English competitive problem

Represent all feasible selected-action interpretations as a canonical acyclic
decision diagram. Share equal suffix subproblems across Decision choices,
semantic predicates, physical assignments, historical roots, and the three
counterexample queries. Apply observer-safe event deltas by exact restrict,
conjoin, quantify, or rebuild operations. Determine whether a bounded diagram
arena and variable order cover every supported five-player turn without an
explosive diagram or unsafe fallback.

Use an MDD for native domains up to 32, a bit-level BDD only with an exact
encoding of invalid values, or a ZDD only where zero-suppression preserves the
intended relation. “BDD/ZDD/MDD” is not one interchangeable assumption: choose
one representation and prove its reduction rules.

### 3--5. Formal input, update, and output

Compile variables for every relevant Decision, card identity, and necessary
correlated application/package state. Fixed terminal payloads distinguish
infeasible, feasible-no-classifier, Follow, and Violation after hierarchy, or
use separate canonical roots for `Phi`, `Phi&!Follow`, and `Phi&Violation`.
Unique-table keys contain `(variable, ordered child vector)` with full equality;
computed-table keys contain exact operation and operand node IDs.

Updates conjoin new observer-safe evidence and semantics, restrict decided
values, existentially forget publicly irrelevant variables only when a proof
shows no later dependency, and invalidate/rebuild nodes affected by widening,
Source changes, reset, or Repair. Never use a digest as identity without full
key equality. Never share roots across outer observers merely because public
history matches.

Output is terminal reachability for the three exact channels and historical
universal-Violation counterexamples. If `Phi` has no feasible model, both
selected outputs are false. A feasible model may have neither final Follow nor
final Violation, so retain the feasible-no-classifier terminal. Within a
feasible model, Violation suppresses Follow before across-model quantification.

### 6--9. Bounds, semantics, current cost, and compilation question

All audited capacities apply. Define variable count `n`, maximum MDD arity 32,
node-arena capacity `N`, edge capacity at most `32N`, unique/computed-table
capacities, and operation step limit. Worst-case node count is exponential in
`n`; reduction and sharing do not prove a small `N`. Give a legal-state upper
envelope or declare that exact arena exhaustion lacks a qualifying fallback.

Current evaluation performs `Decision DFS -> Semantic Cell DFS -> witness DFS`
inside each exact solve, exposing `J_D*Q_max*N_W` before propagation/matching
and up to `B*p(B)` historical solves. The diagram formulation instead performs
`compile/apply -> reduce/share -> quantify -> terminal reachability`; all node
creation and failed unique-table probes belong to that replacement cost.

Canonical-DAG equivalence must be a bisimulation:

```text
root-to-terminal valuation
  <-> exact correlated protected interpretation;
reduced equal subgraphs
  <-> identical residual feasible relations and observable terminal maps,
      not merely equal marginal domains or equal current Follow/Violation.
```

Preserve every common invariant, especially ordered Prompt/Finesse alternatives,
three-valued applications, source dependencies, exact copies, and boundary
privacy. A diagram may quotient identities only when all downstream factors
and output atoms are equal. Include capacity-fitting current quirks in the root
contract.

Compare `apply`/quantification node visits with current `J_D*Q*N_W` work and
with repeated historical roots. Investigate topology-constant template DAGs,
hash-consed runtime subgraphs, frontier-based compilation, and simultaneous
three-terminal evaluation. Do not infer that repeated identical suffixes exist;
measure and adversarially destroy sharing.

### 10--13. State, memory, JAX, and hard gate

Allowed retained state includes immutable canonical nodes, root IDs per exact
observer coordinate, deterministic free lists, collision-free/full-equality
unique tables, and versioned computed tables. State changes that widen a
relation require exact functional rebuilding; deletion-only incremental BDD
arguments are insufficient. Garbage collection, if required, must be fixed-
schedule JAX work and counted.

Lower node creation, unique lookup, `apply`, reduction, quantification, and
reachability to fixed arrays and bounded work queues. Specify deterministic
parallel insertion or avoid mutation races under `vmap`; no Python recursion,
host hash map, nondeterministic unchecked hashing, or dynamic node allocation.
Report node/edge/table bytes per game and shared, fragmentation, peak temporary
stacks, batch scaling, and divergence when one lane approaches arena capacity.

The full warmed maximum must meet the common strict gate, including arena
maintenance and invalidation. Exact but unbounded retry with a larger compiled
shape counts as data-dependent recompilation and fails.

### 14--15. Bidirectional analogy and required response

Map variables, levels, nodes, edges, terminals, `apply`, restrict, quantify,
and reduction to and from every HSM concept they encode. State which HSM
feature defeats assumptions behind ordered read-once branching programs,
monotone ZDD set families, or static offline BDDs.

Return all common §15 items plus a canonical-key proof, variable-order rationale,
exact arena-exhaustion behavior, node-count distributions and maximums,
adversarial order/state pairs, and differential root truth. Verdict cannot
advance past `CONCEPTUAL` without a runnable fixed-arena JAX prototype.

### Falsification cases

- The same marginal domains have different connection correlations and must
  produce different nodes.
- A small formula has exponential BDD size under the chosen fixed order.
- Adding a revealed identity shrinks one coordinate while a Grounded Repair
  widens another historical coordinate.
- Unique-table hash collisions occur deliberately.
- Heterogeneous batch lanes request conflicting node insertions or exhaust at
  different times.

## B4. Partition only the genuinely ambiguous physical frontier

### 1. Title

**Exact deck-copy feasibility and support by small-frontier subset DP.**

### 2. Plain-English competitive problem

Given one already correlated solver residual, replace 50-copy-slot matching,
cardinality fixed-point repetition, and physical witness DFS with an exact
partition DP over only nonsingleton cards. Prove or falsify that current emitted
ONTIC action frames contain at most four such cards (and non-ONTIC chronological
frames at most eight), and prove or falsify that their active Cardinality rows
reduce exactly to per-identity residual copy capacities.

This is a physical kernel, not a complete selected-action algorithm. It cannot
qualify unless integrated so Decision and semantic correlations are not still
enumerated catastrophically.

### 3--5. Formal input, update, and output

For a fixed frame and correlated semantic state, receive:

```text
valid[c] and domain[c] subseteq {0..24}, c=0..49;
all active Cardinality rows with member sets, identity masks, min/max,
  Guard and Source gates;
all narrowed relation/predicate assumptions already required by this residual;
the standard identity multiplicities.
```

Compact nonsingleton valid cards to frontier indices `0..n-1`; singleton cards
consume fixed copy counts. A turn update may birth/reveal/remove a card, narrow
or widen a domain, toggle a Cardinality row through Source/Guard state, or
invalidate history through Repair. Compaction and residual computation are
inside the timed boundary.

Return `(satisfiable, supported[c])`, where edge `(c,i)` is retained iff some
*complete joint assignment* satisfying every active physical constraint uses
identity `i` for `c`. Also return explicit `frontier_bound_ok`,
`row_family_ok`, and capacity status. The integrated solver may use
satisfiability for each counterexample channel but must not Cartesian-multiply
the supported masks.

### 6--9. Bounds, invariants, current cost, and candidate recurrence

Use `C=50`, `I=25`, `K_live=4`, `K_h=5`, `Z_cap=1,825`, and current logical
copy rows `Z=(B+1)I`. L1/L2 from the packet and the coordinator's
`frontier-cardinality-lemma.md` are hypotheses under attack. Trace every frame
kind, archive writer, restriction writer, and Cardinality mutation; a source-
scoped derivation is not independent approval.

The current physical subpath is `cardinality fixed point -> complete 50-slot
matching/support closure -> MRV witness DFS`, repeated for constrained semantic
cells; its loose witness contribution is
`N_W*(W_card(B)+C^4)` within outer `J_D*Q_max`. The proposed kernel is
`compact frontier -> residual capacities -> forward/backward subset DP`.

Under the *proved* special case of identity-singleton upper bounds over every
born card, let `residual[i]` be copies remaining after singleton cards and use:

```text
F[0,0] = true
F[i+1,S union T] |= F[i,S]
  for T subseteq (frontier-S), T subseteq allows_identity[i],
      |T| <= residual[i]
satisfiable = F[I, all_frontier]
```

Forward/backward reachability must mark `(c,i)` only if a complete DP path
assigns `c` in identity bucket `i`. Conditional work is `O(I*3^n)` and space
`O(I*2^n)`: at `n=8`, `25*3^8=164,025` base transitions; at `n=4`, 2,025.
These are operation counts, not latency evidence or total HSM work.

For any guarded, lower-bounded, multi-identity-mask, or proper-subset
Cardinality row, either give a generalized exact DP with its real state
dimension and bound, or set `row_family_ok=false` and invoke a separately
bounded exact path. Silently treating such a row as residual copy capacity is
incorrect. Physical predicate and convention-choice factors are not inputs
that may be projected independently before this DP.

Prove DP paths biject with physical copy-slot matchings after quotienting only
indistinguishable copies. Prove supported-edge equivalence, including Hall
sets. Compare with current `W_match=O(C^4+C^3+C^2I)`, repeated cardinality
propagation, and `N_W`; state plainly that outer `J_D*Q` remains unless another
formulation absorbs it.

### 10--13. State, memory, JAX, and hard gate

Precompute subset bit counts, submask relations, and transition layouts for a
*proved* `n_max`. Retain nothing across observer/evidence coordinates unless
versioned exact domains and row gates match. Updates that change which cards
are singleton require recomputing compaction/residuals or a proved incremental
equivalent.

Use fixed frontier card IDs, validity masks, subset axes (`2^n_max`), Boolean
forward/backward tables, and `lax.scan` over 25 identities. Compare dense
`[I,2^n,2^n]` transitions with bounded submask loops; report compilation,
memory traffic, per-lane bytes, peak temporaries, batch makespan, and divergence
when `n` varies. Frontier overflow cannot trigger Python fallback or later
recompilation.

The integrated complete path, not this kernel, must meet the same sub-second
maximum. The kernel must additionally be benchmarked at `n=n_max`, worst
domains/residuals, repeated states, and heterogeneous batches.

### 14--15. Bidirectional analogy and required response

Map subset elements, identity buckets, residual capacities, DP paths, and
support transitions both ways to Stable Cards, physical identities/copies,
Cardinality rows, matchings, and supported domains. Name every HSM constraint
that is outside this kernel and explain the integration seam.

Return common §15's 16 items plus an independent L1/L2 proof or counterexample,
repository-wide row-writer trace, generalized-row failure test, exhaustive
reduced matching differential, captured-plan witness differential, exact JAX
layout, and integrated-path plan. A standalone fast DP is not `VIABLE` for the
primary objective.

### Falsification cases

- A card born after a historical frame enters an ONTIC frame.
- Historical actor and selected outer observer differ, maximizing two hidden
  hands; then coincide.
- A malformed/general Cardinality row has a multi-identity mask or positive
  lower bound.
- Singleton fixed counts already exceed deck multiplicity.
- Every edge is individually allowed but a Hall subset is infeasible.
- Two supported edges cannot occur together, demonstrating why output masks
  are not a product distribution.

## B5. Maintain exact generalized-cardinality support as flow

### 1. Title

**Dynamic exact Hanabi copy support by capacitated matching and residual-graph
repair.**

### 2. Plain-English competitive problem

Model cards-to-identities as a bipartite `b`-matching: every valid card sends
one unit, and each identity has an at-most capacity equal to its exact remaining
multiplicity; all active card arcs, not the identity capacities, must be
saturated. Maintain a
complete assignment under small domain changes and derive every card-identity
edge that occurs in some complete assignment from the residual graph. Compare
a 25-identity capacitated network with the current 50 duplicated-copy-slot
matcher, and determine whether exact incremental repair materially helps the
integrated solver rather than merely improving an already serious kernel.

### 3--5. Formal input, update, and output

Receive exact valid cards, identity domains, standard capacities, and all
active generalized-cardinality constraints for the frame. The basic network is:

```text
source -> valid card c (capacity 1)
card c -> allowed identity i (capacity 1)
identity i -> sink (remaining multiplicity)
```

An update inserts/deletes an allowed edge, activates/deactivates a card,
changes a residual capacity after reveal/birth/removal, or invalidates a
retained network after Guard/Source/Repair change. The update sequence is
observer/generation/evidence keyed and may both narrow and widen.

Return exact feasibility and GAC support: `(c,i)` is supported iff some maximum
flow saturating all active card arcs uses it. Return a deterministic witness
flow and explicit status for generalized Cardinality rows not represented by
the basic network. Downstream code must retain correlation or requery the same
network; it may not combine arbitrary supported edges.

### 6--9. Bounds, semantics, current cost, and algorithm question

Use `C=50`, `I=25`, at most `CI=1,250` card-identity edges, total standard
capacity 50, and `Z_cap=1,825`. Give concrete vertices/edges/queue widths and
worst-case recomputation plus amortized update bounds. A simple augment-per-card
network has a polynomial ceiling; any stronger claimed support bound must be
derived for capacitated identity nodes, not borrowed unproved from ordinary
perfect matching.

The current subpath builds a 50-copy compatibility matrix, runs bounded
augmenting searches, closes alternating reachability, and repeats feasibility
matching inside witness branches; the audit bounds support extraction by
`O(C^4+C^3+C^2I)`. The proposed path is `repair/recompute saturating b-flow ->
analyze exact residual support`, still inside any outer Decision/cell query.

Required equivalence:

```text
integral saturating flow <-> injective assignment to physical copy slots;
supported residual edge <-> an edge in at least one saturating integral flow;
reported domain <-> current enforce_copy_feasibility identity-level support.
```

Prove how free identity capacity, alternating cycles, and alternating paths
repair a forced edge. If identity nodes obscure copy-level cycles, expand them
or supply the capacitated residual theorem. Generic active Cardinality rows
with overlapping member sets/masks are not automatically a single deck-copy
flow; represent them exactly or expose an exact fallback.

Compare full recomputation/incremental repair and support extraction against
the audited current `O(C^4+C^3+C^2I)` fixed-axis matcher. Explain which domain
updates arise inside Decision/cell exploration and whether retained matchings
survive them. This lens neither removes Decision/Semantic enumeration nor
historical repeated solves by itself, so a polynomial speedup here is only a
component.

### 10--13. State, memory, JAX, and hard gate

Retain a deterministic feasible flow/matching, edge-valid matrix, residual
graph, support mask, and version keys. Edge deletions that invalidate a used
edge trigger bounded repair; insertions may change support even if the witness
remains feasible. Backtracking requires a fixed trail or immutable parent
states; never leak child repairs to siblings.

Implement fixed vertex/edge arrays, bounded BFS/DFS/augment passes, deterministic
tie-breaking, and static support analysis with `lax` control. Specify whether
batch lanes run a uniform maximum number of augmentations or masked early
termination, and report state/temporary bytes, memory access, divergence, batch
makespan, and throughput. No dynamic adjacency lists or host graph library.

Only an integrated complete selected-action candidate can pass the common
latency gate. Benchmark this component under complete, empty, Hall-tight,
edge-churn, and batch-divergent networks and include all maintenance in timing.

### 14--15. Bidirectional analogy and required response

Map flow vertices/arcs/capacities, witness flow, residual cycles/paths, and
supported arcs to and from cards, identity copies, domains, Cardinality rows,
and matcher output. Map any incremental state to the exact solver backtracking
or turn-update coordinate that owns it. Identify incompatibilities with
ordinary all-different, unit-capacity-only matching, and arbitrary overlapping
GCCs.

Return all common §15 items plus the capacitated support theorem, concrete
network ceiling, differential comparison against current matching on exhaustive
reduced and random full axes, update/backtrack adversaries, and an integration
argument showing which catastrophic multiplier is removed. Do not label a
matching-only microbenchmark `VIABLE` for the full objective.

### Falsification cases

- Force an unused edge whose repair needs a path to spare capacity, then one
  whose repair needs a residual cycle.
- Delete a currently matched edge; insert an edge that changes support without
  changing the witness.
- Use duplicate rank copies and a Hall-tight subset.
- Activate an overlapping generalized-cardinality row not expressible by
  identity sink capacity.
- Restore a parent Decision branch after a child mutated the matching.

## B6. Propagate only constraints whose watched support changed

### 1. Title

**Exact selected-action HSM with watched supports and event-driven finite-domain
work queues.**

### 2. Plain-English competitive problem

Replace repeated full scans of all Decisions, Guards, restrictions, relations,
formulas, cardinalities, and licenses with a static incidence graph. Each
constraint watches enough currently valid support to remain dormant; deleting
a watched value queues only affected constraints. If propagation reaches a
fixed point but leaves choices, perform exact bounded search with a reversible
trail. Determine whether this removes the fixed-capacity work and repeated
propagation enough to combine with another exact query engine, while preserving
all correlations and never confusing arc consistency with complete solving.

### 3--5. Formal input, update, and output

Receive compact variable domains for Decisions and physical card identities;
three-valued Guard rows; Source/Provenance dependencies; restriction,
Connection, Prerequisite, Witness, Cardinality, physical predicate-set, formula,
license, and hierarchy constraints; and static variable-to-constraint incidence
lists. Each constraint type defines an exact support predicate and watched
residue, not only a Boolean “dirty” flag.

Events include value deletion/addition, variable activation, Source/Guard
change, formula child change, card birth/reveal/removal, accepted transition,
reset, and Repair. Deletion-only propagation may reuse residues; additions or
widening must reawaken every constraint whose previous impossibility might
reverse. Backtracking restores domains, watches/residues, queue membership, and
derived truth exactly.

The propagator outputs either contradiction or a sound narrowed residual. The
complete search/query layer must then compute the same three counterexample
channels and historical universal Violation outputs as B1. Arc consistency
alone is never the selected output unless a structural proof establishes global
completeness for that constraint graph.

### 6--9. Bounds, invariants, current cost, and event algorithm

All common table maxima define variables and constraint rows. Derive fixed
incidence capacity from actual nested references, including `[IR_cap,...]`,
`[Z_cap,50]`, `[L_s,5]`, Provenance parents, physical-set atoms, and formula
children. Define total removable values at most `32D_cap+25C` per monotone
search branch, but do not use that deletion bound across turn updates that
widen domains.

The current path repeatedly recomputes all Guard statuses after a Decision
choice, scans full dependency relations for relevance, runs whole relationship
and Cardinality passes, and scans predicate/formula/license tables at semantic
leaves, nested under `J_D*Q_max*N_W` and possible historical repetition. The
proposed path is `enqueue changed variable -> revise incident constraints ->
trail deletions -> branch only after queue fixed point`.

Required propagation invariant:

```text
Every removed value has no completion under its owning local constraint and
current exact domains; every still-sleeping constraint retains a checked
support or is on the queue; contradiction is published only when no value can
satisfy an active required relation.
```

This local invariant must be paired with exhaustive branching or a proved
global property. Watches are search-order aids only. They must not flatten
Connection alternatives, treat peer applications as one-hot, or infer joint
physical feasibility from separately supported values.

Use a fixed ring/worklist with deterministic duplicate suppression. On a
domain event, scatter through static incidence lists; revise constraints; trail
every domain/watch/status change; enqueue newly affected rows. For Boolean
predicate-formula DAGs, distinguish possible/proven truth and NOT duality. For
multi-valued Guards, recompute TRUE/UNRESOLVED/IMPOSSIBLE only for guards
incident to the changed Decision. For generalized cardinality or matching,
watching counts is insufficient to detect Hall sets; invoke an exact global
propagator.

Compare event counts with current full `D+G` work at every Decision event,
full relation/cardinality passes at every Knowledge solve, full formula and
license scans at every verified cell, and closure scans. Give worst-case and
amortized bounds in deletions, incidence edges, constraint revision cost, and
search nodes. Worst case may still visit every edge at every branch and remain
exponential; a smaller average is not qualification.

### 10--13. State, memory, JAX, and hard gate

Precompute exact incidence arrays, constraint schedules, initial watches, and
formula topological metadata per fixed topology. Retain versioned root
propagation state per exact observer coordinate. Search children use fixed
trail snapshots or reversible logs with proved capacity. Queue overflow,
duplicate suppression, reset, widening, Repair, and generation invalidation
must have explicit exact handling.

Represent domains, statuses, watch positions/support tuples, incidence lists,
dirty bitsets, ring buffer, trail, and continuation as fixed JAX arrays. Use
bounded `lax.while_loop` and deterministic scatter/reduce semantics. Explain
parallel queue processing conflicts, SIMD divergence, maximum queue/trail
bytes, batch makespan, and whether heterogeneous lanes waste the longest lane's
step count. No Python scheduler or per-turn callback.

The complete integrated path must meet the common strict warmed maximum. Time
queue construction, root propagation, every branch, backtrack restoration,
turn update, widening/Repair invalidation, synchronization, and batches; do not
report only “constraints awakened per deletion.”

### 14--15. Bidirectional analogy and required response

Map variables, values, watches, residues, incidence edges, queue events,
revisions, trails, and contradictions both ways to each HSM table/state. For
each constraint family, state exactly what constitutes support and which domain
event invalidates it. Identify incompatibilities with two-watched-literal CNF,
binary arc consistency, monotone-only propagation, and asynchronous nondeterminism.

Return common §15's 16 items plus a constraint-by-constraint event table,
incidence/queue/trail capacity derivation, soundness proof, completeness seam,
fixed-point differential, forced-overflow test, widening/backtrack adversaries,
and integration with an exact terminal query. A propagation-only prototype is
not a full-path `VIABLE` candidate.

### Falsification cases

- One Decision deletion changes many Guards, Sources, provenance chains,
  restrictions, and licenses.
- A formula NOT child moves from possible/unproven to impossible, testing both
  truth channels.
- A watched support remains locally valid but no global deck-copy assignment
  exists.
- Backtracking restores a value without reawakening a constraint that had
  become impossible in the child.
- A Repair widens an old domain and a deletion-only residue incorrectly stays
  asleep.
- Queue capacity is reached by a maximal fan-out event; duplicate events race
  under batched scatter.

## Distinctness and interaction matrix

| Lens | Primary object | Main work it tries to share/remove | Exactness hinge | Principal failure mode | Natural role in an integrated design |
| --- | --- | --- | --- | --- | --- |
| B1 counterexample CSP | One finite feasible-world relation plus three terminal queries | Separate Decision, cell, and witness enumeration | Cell/model equivalence and supported-domain encoding | Generic exponential search or false marginal conjunction | Candidate complete query semantics and multi-query reducer |
| B2 variable elimination | Factor scopes and separator tables | Repeated subproblems across choices and dirty updates | Bounded induced width with all correlations present | Global copy/convention factors create a large clique | Structured exact engine if width certificate survives |
| B3 decision diagram | Canonical residual-function DAG | Equal suffixes across choices, queries, roots, and turns | Canonical keys, exact operations, bounded arena | Exponential diagram or JAX arena exhaustion | Persistent compiled knowledge representation |
| B4 subset DP | Partition of a hypothesized small ambiguous-card frontier | Copy matching, support closure, and witness DFS | L1/L2 proof and emitted-row restriction | Frontier/row-family counterexample; outer search remains | Specialized exact physical kernel |
| B5 capacitated flow | Dynamic card-to-identity `b`-matching | Duplicate-copy matching and repeated repair/support work | Residual support theorem and GCC scope | Only constant/polynomial kernel gain; general rows escape network | General physical kernel/fallback for copy feasibility |
| B6 watched work queues | Constraint incidence, watched supports, reversible trail | Full fixed-table rescans and dormant propagation | Sound residues plus complete terminal search | Arc consistency mistaken for completeness; queue/trail blow-up | Event-driven propagation layer for B1/B2/B3 |

The formulations are materially different: B1 changes the output query and
search quantifiers; B2 changes contraction order around graph separators; B3
compiles residual functions into a canonical DAG; B4 exploits a proposed
small physical parameter; B5 uses polynomial flow structure independent of
that parameter; and B6 changes constraint scheduling without claiming to
solve the terminal search. Compatible components may later be combined, but
no row of the matrix is evidence that the combination meets the semantic or
latency gates.
