# Competitive formulations C: SIMD, quotients, and compiled residuals

Status: Phase-4 problem formulations, not candidate algorithms. Each problem
is the union of this lens-specific statement and the independently approved
`common-problem-packet.md`. The common packet supplies the complete selected-
action contract, all audited capacities, current pseudocode/nested costs,
semantic invariants and blockers, retention/memory permissions, JAX and latency
requirements, external-source mapping rule, and the required research response
schema. Nothing below overrides or weakens it.

## Shared notation

- `B<=H=72`: prior accepted transitions;
- `P=5`, `K_live=4`, `K_h=5`, `I=25`, `C=50`;
- `o`: selected outer observer; `r<B`: historical root;
- `D,G,L_s`: relevant Decisions, Guards, and selected licenses;
- `A`: compact ambiguous physical-card frontier, if independently proved;
- `W(q)`: exact retained world relation at query coordinate `q`;
- `Phi_q`: exact finite formula whose models are `W(q)`;
- `S[B]`: exact persistent state before selected transition `B`.

Every formulation must preserve the current fixed-capacity qualifications and
must carry the normative D01-D20 conflict ledger as declared scope/parameters,
not as invented possible worlds.

## C1. Bit-parallel exact world-relation algebra

### 1. Title

**Dynamic bit-sliced model sets with universal/existential action queries.**

### 2. Plain-English problem

Compile every result-relevant finite variable—physical frontier identities,
Decision values, Source activity, route/application alternatives, and predicate
truth—into bit-sliced exact model sets. Update factor masks after one public
event, intersect them to obtain the exact world relation, and answer Follow by
absence of a counterexample bit and Violation by presence of a witness bit.
The task is to share word-level operations without enumerating one world at a
time or flattening correlations.

### 3. Formal input

The full common `Input(B)`, plus a collision-free variable ordering, exact
factor-to-bitset compiler, model-index validity mask, and retained bit slices.
Each retained root slice either keys generation, outer observer, evidence,
historical root, historical actor, and Stable-Card factor versions explicitly,
or embeds those dependencies in a full-equality root descriptor.

### 4. Online update

One `Delta(B->B+1)` dirties exact factor slices. Rebuild every affected slice,
recompute their intersection or compiled Boolean network, and invalidate all
indices whose variable universe changed. Grounded Repair can dirty a suffix.

### 5. Required output

Exactly the common `FollowViolation`; historical root queries must also recover
the synchronous ever-disabled epoch mask and final Mistaken snapshot.

### 6. Audited bounds

Use all common §6 axes. Any dense model axis `M` must have a proved hard bound;
`M=25^4`, `32^E`, or the Cartesian product of explanations is not acceptable
merely because it is finite. Research whether a proved quotient/frontier makes
the actually represented `M` small.

### 7. Exact invariants

Map each bit slice to all common §7 invariants. A bit represents a complete
joint model, never a marginal card/application truth. Three-valued application
truth is derived by all/none/some membership over the exact model mask.

### 8. Current work replaced

Replace Decision DFS, Semantic Cell traversal, witness DFS, and repeated fold
with shared Boolean intersections/reductions; do not leave those searches as a
fallback. Source preparation/history update remain in scope.

### 9. Risk multiplier

Current risk is `J_D*Q_max*N_W*(W_card+C^4)`, multiplied by historical solves.
The new risk is static word count plus factor-update/conjunction work; prove it
does not hide an exponential model-index construction.

### 10. Preprocessing and retained state

Offline bit-slice layouts and topology-constant truth tables are allowed.
Retain exact factor masks and dirty dependencies with full generation/observer/
repair keys. No probabilistic Bloom filter or unchecked hash.

### 11. Memory

Report `M`, words per factor, number of factors/root, shared versus per-lane
storage, dirty copies, and batch peak. Reject if the exact model axis prevents a
meaningful batch width.

### 12. JAX representation

Fixed `uint32/uint64` tensors, masked word operations, static reductions,
`lax.scan` updates, and `vmap` games. Check backend support/performance for
64-bit operations and avoid a dynamic list of set bits.

### 13. Hard latency

The complete synchronized update plus all Mistaken/root work plus selected
query must have maximum below 1.0 second, under the common workload contract.

### 14. Mapping obligation

External bitset/model-set algorithms must map exact universe construction,
factor update, quantifiers, and invalidation to HSM semantics. “Bit-parallel”
without a bounded exact model universe is screened out.

### 15. Research response

Return every item in common §15, emphasizing universe size, proof of complete
correlation, word-operation bound, counterexample worlds, and a JAX prototype.

## C2. Stable-card symmetry quotient with exact orbit refinement

### 1. Title

**Online canonical quotient under physical-copy and explanation automorphisms.**

### 2. Plain-English problem

Many physical copies and identities can be indistinguishable to the selected
observer and to every output-changing predicate. Find the largest exact group
action or partition refinement that quotients such states while retaining
Stable Card continuity, Source ownership, route order, and all observable
Follow/Violation results. Update the quotient after each event and split an
orbit whenever new evidence distinguishes members.

### 3. Formal input

Common `Input(B)`, a colored relational structure whose vertices are Stable
Cards, copy slots, identities, Sources, applications, routes, and actions, and
whose colors include every literal/grounded/observer/predicate/root coordinate.

### 4. Online update

Insert/recolor the bounded vertices/relations affected by `Delta`, refine
partitions to stability, and rebuild any canonical key/orbit invalidated by a
repair. Merging after information loss is permitted only with a bisimulation or
automorphism proof.

### 5. Required output

Exact common outputs reconstructed from orbit-weighted existence/universality;
cardinality multiplicity must not turn an orbit representative into one world.

### 6. Audited bounds

All common axes, including 50 Stable Cards, 25 identities, 72 Sources, and full
plan capacities. Define quotient size `O_q` and refinement edge count `E_q`.

### 7. Exact invariants

Stable Card IDs are semantically distinct when chronology, slot, clue, Source,
obligation, or action predicates distinguish them. Only copy slots of the same
identity are automatically symmetric. Preserve observer coordinates and ordered
Prompt/Finesse candidates.

### 8. Current work replaced

Target repeated semantically equivalent Decision/cell/witness states and plan
rows. Current Semantic Cells are a local precedent, not proof that a larger
quotient is safe.

### 9. Risk multiplier

Derive refinement/canonicalization worst case and search remaining after the
quotient. Reject general graph-isomorphism machinery with unpredictable timed
behavior or a residual catastrophic exact fallback.

### 10. Preprocessing and retained state

Topology-constant initial colors and canonical relation schemas may be shared.
Retain exact orbit membership, multiplicities, and split dependencies per
observer/generation.

### 11. Memory

Report canonical keys, orbit maps, refinement queues, and batch divergence.
Keys must compare full structures or be collision-free.

### 12. JAX representation

Bounded color-refinement rounds, radix/lexicographic sort over fixed arrays,
static scatter/reduce, no host canonical-labeler. Demonstrate deterministic
tie handling under `jit` and `vmap`.

### 13. Hard latency

Include orbit maintenance and repair-driven splitting inside the common
sub-second complete path.

### 14. Mapping obligation

For every external symmetry technique, list the exact HSM relation colors that
break its assumed symmetry. A quotient based only on equal identity domains is
invalid.

### 15. Research response

Use common §15 and supply a soundness/completeness proof for orbit equivalence,
an adversarial all-distinct case, and concrete compression measurements.

## C3. Merged implementation lens: semiring tensor contraction

This is not a separate competitive problem and must not be counted as another
algorithm family. Exact tensor-network contraction and Boolean-semiring
`einsum` are algebraic implementations of B2's variable-elimination problem:
they have the same factor graph, three query channels, elimination/contraction
order, induced-width parameter, dirty-intermediate invalidation, and worst-case
intermediate-size risk.

Research this material under B2. In addition to B2's full common packet, the
response must cover fixed `einsum`/gather/reduce kernels, staged pairwise
contraction, semiring choice, compile size, heterogeneous padding, and an
extracted real-plan factor graph with adversarial width. No runtime Python
optimizer is permitted. This merged lens adds implementation questions; it
does not add a distinct mathematical family.

## C4. Dynamic-order residual-search transposition table

### 1. Title

**Collision-safe memoization of normalized propagated search residuals.**

### 2. Plain-English problem

Run an exact finite-domain search whose branch-variable choice may be dynamic.
After propagation, normalize the complete residual solver state and use it as
a collision-checked transposition key. Equal normalized residuals across
Decision branches, Semantic Cells, roots, actions, turns, or games reuse a
proved summary. Nodes need not obey one global variable level or read-once
order, and a cache hit does not claim canonical Boolean-function identity.

This boundary is deliberate: C4 is not B3's ordered BDD/MDD and does not use
BDD/MDD `apply`, `restrict`, or `quantify` as its primary operation. If a
candidate imposes a global level order and reduces nodes by `(variable,
ordered children)`, it belongs to B3 and is not counted here.

### 3. Formal input

Common input plus a normalized propagated residual descriptor containing every
active Source/Guard/Decision/domain/cardinality/route/predicate/hierarchy field
and a generation/observer/evidence/repair version. The descriptor also
identifies the remaining variable set and all solver state whose omission could
change a future propagation, branch choice, terminal label, or supported-domain
query.

### 4. Online update

Memoize newly reached normalized residuals, compare full payload on hash
matches, and invalidate entries through exact version/dependency keys after a
public delta, Source change, or Repair. Within one search, parent and child
residuals may use different branch variables. Eviction/overflow must fall back
to exact bounded recomputation within the latency gate.

### 5. Required output

Each terminal or internal summary carries exact `sat`, `bad_follow`, and
`violation`, plus any supported-domain information required by parent factors.

### 6. Audited bounds

All common plan capacities; introduce node bound `N_dag`, edge bound `E_dag`,
key bytes, and dirty-node bound. Prove or empirically envelope them at `H=72`.

### 7. Exact invariants

Residual-key equality must be contextual: equal per-card masks are insufficient
when provenance, ordered routes, Source epochs, or output predicates differ.
Unchecked fingerprints and stale versions are forbidden.

### 8. Current work replaced

Target repeated propagated states across different dynamic search paths,
Decision/cell/root epoch cuts, and the selected query channels. Do not merely
add a cache in front of the same worst-case traversal, and compare key-building
plus dynamic-order reuse directly with B3's fixed-level unique-table work.

### 9. Risk multiplier

Report build/query/invalidation worst cases. A transposition table can still
contain `J_D*Q_max` distinct residuals; identify the structural parameter that
bounds sharing and charge full key normalization.

### 10. Preprocessing and retained state

Topology-constant transposition-table layouts are allowed. Runtime state retains
fixed-capacity entries, full normalized residual payloads or collision chains,
proved summaries, dependency/version metadata, and deterministic overflow
behavior. No ordered-diagram reduction rule is assumed.

### 11. Memory

Give concrete bytes for entries, normalized keys, payloads, dependency metadata,
and per-game roots; test cache churn and adversarial no-sharing states.

### 12. JAX representation

Static open-addressed tables or sorted normalized-key arrays with full-equality
verification, bounded probes, fixed search/trail storage, pure functional
updates, and `vmap`-safe per-lane ownership. Dynamic branch choice is computed
inside staged JAX control. No Python dictionary on the timed path.

### 13. Hard latency

Cold cache, invalidation storm, overflow, and warmed repeated-state cases all
remain below the complete-path maximum gate.

### 14. Mapping obligation

External memoization/transposition results must specify normalized residual key,
dynamic branch policy, summary semantics, and invalidation assumptions;
identify every HSM field their usual keys omit. BDD/MDD results belong to B3.

### 15. Research response

Use common §15, with collision tests, stale-cache counterexamples, dynamic-order
transpositions that a fixed ordered diagram would represent differently,
key-construction cost, entry-growth bound, and an exact reduced-instance
memoized search prototype.

## C5. Static dirty queues, bucketing, and segmented scans across games

### 1. Title

**Bounded event-driven propagation for heterogeneous batched HSM lanes.**

### 2. Plain-English problem

Turn the semantic dependency system into fixed arrays of watchers and reverse
edges. A public delta enqueues changed facts; a static device queue repeatedly
processes only dirty rules/factors until quiescence. Across games, bucket or
segment tasks by kernel type so one ambiguous lane does not force every lane to
execute all padded work, while retaining a deterministic hard bound.

### 3. Formal input

Common input plus fixed watcher CSR/ELL tables, fact/rule versions, per-lane
ring buffers, overflow flags, task kind, and segmented batch ownership.

### 4. Online update

Seed queue entries from exact delta dependencies, pop/process bounded tasks,
enqueue a consumer only when its exact input changes, and stop at quiescence.
Repair seeds an exact reverse-closure/suffix. Overflow invokes a bounded exact
static schedule, not a host loop.

### 5. Required output

Quiescent exact persistent state followed by exact common selected outputs;
queue order must not change deterministic semantic results.

### 6. Audited bounds

Use all table/source/card/history caps. Define watcher edges `E_w`, queue
capacity `Q_w`, maximum successful fact changes, fallback schedule, and batch
width `N_env`.

### 7. Exact invariants

Every dependency that can change a derived fact must have a watcher or be
covered by conservative dirty closure. Nonmonotone retraction requires reason
counts/derivation identity, not only “value changed” flags.

### 8. Current work replaced

Target full 90-row preparation, two history-wide graph scans, repeated full
cardinality passes, full-table relevance scans, and synchronized padded work.
The exact query engine remains a separate required component.

### 9. Risk multiplier

Derive worst-case queue pushes and prove termination. Average sparsity cannot
qualify if adversarial updates overflow into the current catastrophic path.

### 10. Preprocessing and retained state

Compile watcher topology and deterministic task priority offline. Retain fact
values, exact derivation/formula IDs and—only where proved sufficient—counts
over identical supports, versions, queues, and overflow/fallback state per lane.

### 11. Memory

Report watcher graph, queue, duplicate-suppression bits, per-task payload, and
batched segmented buffers. Include worst heterogeneous occupancy.

### 12. JAX representation

`lax.while_loop` with static queue arrays, masked ring operations, `segment_*`
or sort/bucket primitives, fixed iteration bound, no callbacks/recompilation.
Compare lane-vmapped and global segmented schedules honestly.

### 13. Hard latency

Measure both sparse typical and maximum-dirty repair/update paths, whole-batch
makespan, throughput, and max lane completion under the common gate.

### 14. Mapping obligation

External watched-literal/worklist/SIMD techniques must map watchers to exact HSM
dependencies and state whether their monotonicity/confluence assumptions hold.

### 15. Research response

Use common §15; include a missed-watcher counterexample method, proof of queue
capacity/fallback, and JAX batch-divergence prototype.

## C6. Offline compiled fast kernel with bounded exact universal fallback

### 1. Title

**Two-level exact evaluator whose complete fallback also meets the deadline.**

### 2. Plain-English problem

Compile common high-frequency semantic shapes into direct kernels selected by
an exact structural discriminator. Route every other supported shape to a
universal exact kernel with a hard finite cost below one second. The fast level
improves the preferred margin; qualification rests on the fallback maximum, not
coverage frequency.

### 3. Formal input

Common input plus a collision-free structural class ID, precompiled specialized
program table, and exact universal program with the same semantic IR/output.

### 4. Online update

Maintain the class discriminator and both programs' required state. A class
change selects an already compiled branch; it may not trigger compilation or
move preparation outside timing.

### 5. Required output

Bit-identical common outputs and state transitions from specialized and
universal routes on their overlap.

### 6. Audited bounds

Enumerate every supported class or prove fallback covers all audited capacities.
Report class-table size and worst fallback work at `H=72,C=50,I=25`.

### 7. Exact invariants

The discriminator can select scheduling/layout only. No semantic feature,
convention family, ambiguity, observer rule, or overflow behavior is dropped.

### 8. Current work replaced

The universal route must itself replace catastrophic nested search; wrapping
the current solver as fallback screens the formulation out immediately.

### 9. Risk multiplier

Analyze maximum of all routes, discriminator, state synchronization, and class
transition—not expected weighted time.

### 10. Preprocessing and retained state

All topology/configuration classes may be compiled before gameplay. Runtime
data-dependent shape specialization and compilation are forbidden.

### 11. Memory

Report executable/constants size, duplicated state, class table, and batch
instruction-cache/device-memory effects.

### 12. JAX representation

Static `lax.switch` or predicated kernels over shape-compatible state; verify
all branches lower in advance and heterogeneous games do not cause recompiles.

### 13. Hard latency

Every branch, especially cold fallback and invalidation, must meet the common
maximum. Specialized coverage is secondary evidence.

### 14. Mapping obligation

External fast-path techniques must disclose fallback semantics and bounds.
Algorithms justified only by typical inputs are incompatible.

### 15. Research response

Use common §15; include class exhaustiveness proof, cross-route differential
tests, worst-class adversary, compile-size analysis, and complete fallback
prototype.

## C7. Meet-in-the-middle and subset-transform explanation joining

### 1. Title

**Exact bidirectional join of correlated semantic and physical partial models.**

### 2. Plain-English problem

Split the compact variable/factor graph into two halves, enumerate or transform
exact partial summaries for each, and join compatible summaries on a small
separator. Use subset/zeta/Mobius transforms only where the algebra is exact.
The objective is to replace a product over all Decision/cell/world choices by
two square-root-size tables or transform-domain joins.

### 3. Formal input

Common input plus a proved separator containing shared Stable Cards, copy-count
vectors, Source/application truth, route state, and output summary sufficient
for exact joining.

### 4. Online update

Recompute dirty half tables and their separator index after a delta; repair may
invalidate both. Reuse is allowed only when the full separator key is unchanged.

### 5. Required output

Join existence for `sat`, `bad_follow`, and `violation`, plus exact supported
domains/state summaries required by future updates.

### 6. Audited bounds

All common capacities. Define half variable counts, separator dimension,
partial-table rows, copy-count key range, and join work at the hard caps.

### 7. Exact invariants

The separator must preserve every cross-half dependency: deck copies, ordered
connections, Meaning Constraints, provenance/Source activation, hierarchy, and
observer coordinates. Marginal summaries that lose correlations are invalid.

### 8. Current work replaced

Target the `J_D*Q_max*N_W` product and repeated epoch/root variants; do not use
MITM only for an isolated copy matcher unless integrated path passes.

### 9. Risk multiplier

Typical MITM costs `O(b^(n/2))` plus join size; subset transforms cost
`O(n2^n)`. Identify the independently proved small `n`/separator or screen out.

### 10. Preprocessing and retained state

Static split/order and transform kernels are allowed. Retain exact keyed half
tables with full invalidation and deterministic capacity behavior.

### 11. Memory

Report both tables, separator keys, sorting/index buffers, transforms, and batch
peak; exponential memory at an unproved dimension is disqualifying.

### 12. JAX representation

Fixed dense/sorted tables, bounded radix sort, gather/scatter, Boolean subset
transforms, and `vmap`; no Python set join or dynamic table growth.

### 13. Hard latency

Include half-table construction, invalidation, join, and synchronization in the
common complete path for maximum-history adversaries.

### 14. Mapping obligation

Every analogous subset/MITM problem must map its separator sufficiency and
combination algebra to exact HSM, with counterexamples for omitted correlations.

### 15. Research response

Use common §15; provide a separator proof or failure construction, concrete
hard-cap table sizes, and an integrated reduced-instance prototype proposal.

## Material-distinctness matrix

| ID | Primary state | Main operation | Distinct failure mode |
| --- | --- | --- | --- |
| C1 | bit-sliced complete model relation | word intersection/quantifier | exact universe explodes |
| C2 | colored relational orbits | partition refinement/canonicalization | chronology destroys symmetry |
| C3 | merged B2 implementation lens | semiring tensor contraction | B2 induced width/intermediate explodes |
| C4 | dynamic-order propagated residual entries | exact transposition lookup/search | normalized keys or table size explode |
| C5 | watched facts and static queues | event-driven segmented propagation | missed dependency/queue overflow |
| C6 | precompiled program classes | exact route dispatch | universal fallback remains slow |
| C7 | two partial-model tables | exact separator join/transform | separator retains whole problem |

The six independent C formulations may later combine, while C3 is explicitly a
B2 implementation lens rather than another family. Their distinct hard
parameters are model-universe size, orbit count, dynamic residual-table size,
cross-lane dirty-event count, program-class fallback, and exact separator size;
B2 owns induced width and tensor-intermediate size.
