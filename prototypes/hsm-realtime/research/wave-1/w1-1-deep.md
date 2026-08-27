# Wave 1 W1-1 deep analyses: dynamic causality, provenance, and fixed-point maintenance

## Scope and evidence discipline

This file records twelve deep artifact analyses, four primarily assigned to each
of `A1`, `A3`, and `A4`. It is a research artifact, not a claim that an HSM
replacement has been implemented or qualified. Direct-source metadata and
inspection anchors are in [`w1-1-ledger.jsonl`](w1-1-ledger.jsonl).

The HSM comparison target is the exact contract reconciled in the common packet
and its cited Phase-1/Phase-2 reviews. In particular, every candidate must retain:

- observer-relative inputs and exact observer/epoch cache keys;
- exact feasible-world correlations and physical deck-copy constraints;
- synchronous Mistaken Action passes, where every root in pass `t` is evaluated
  against the same `M_t` and newly disabled Sources affect only `M_(t+1)`;
- a monotone `ever_disabled` bit distinct from root truth in the final `latest_M`;
- strict-past Source edges and deterministic convention priority/reduction;
- universal Follow, existential Violation, and false/false on an empty feasible
  world set;
- the complete selected-action boundary, not only graph propagation.

The shared failure oracle used below is:

```text
If a representation cannot distinguish two reachable HSM states that require
different (follow_mask, violation_mask, retained_state) outputs, it is lossy and
cannot be an exact replacement regardless of its update bound.
```

## A1 deep analysis 1: consumer-oriented ATMS propagation

Source: Johan de Kleer, [Problem Solving with the
ATMS](https://dekleer.org/Publications/Problem%20Solving%20with%20the%20ATMS.pdf).

Inspection anchors: §3 “Consumers,” journal pp. 201-204, especially the
agenda-scheduling algorithm at p. 203; §4 “Control,” pp. 204-207.

### Artifact result

The paper separates a domain problem solver from an ATMS service. The problem
solver supplies nodes and justifications; the ATMS maintains labels made of
assumption environments and notifies consumers as labels change. This is the
closest source in this family to an event-driven HSM Source service: convention
compilers could be consumers, while a persistent support arena could own the
dependency work.

### Candidate mapping

| ATMS object | HSM object, if re-derived exactly |
|---|---|
| proposition node | grounded Knowledge/Source/PassFit atom at an observer and epoch |
| justification `a1 & ... & ak -> c` | one exact HSM derivation with all antecedents and its world predicate |
| environment | a correlated physical/conventional support condition, not merely a set of Source IDs |
| nogood | an infeasible world/support condition proved by the exact physical solver |
| consumer notification | enqueue a dependent compiler/query when a support formula changes |

The mapping is conditional: an HSM environment cannot be an unconstrained set
of assumptions. It must denote a set of exact physical worlds, or a symbolic
formula whose evaluation is extensionally equal to that set.

### Exactness invariant

For each materialized HSM atom `p`, let `L(p)` be the represented support
formula. The required invariant is:

```text
for every feasible physical world w at observer/epoch key k:
    eval(L(p), w, k) == current_HSM_truth(p, w, k)
```

For a Source root, the Mistaken Action predicate is then obtained with the exact
quantifier required by the current algorithm, not by asking only whether
`L(root)` is nonempty. Consumer propagation is correct only if all changed
formula leaves enqueue all and only their transitive dependents, with duplicate
queue entries harmless.

### Complexity and failure envelope

If `N` support nodes and `E` dependency edges are explicit, one changed leaf can
be propagated in `O(N + E)` Boolean-circuit work. That is attractive at HSM's
fixed capacities. The hidden term is label size: a proposition may have an
antichain of exponentially many minimal environments. The paper deliberately
materializes alternatives; it therefore does not prove a fixed small `N` for
HSM.

### Counterexample and verdict

Two feasible worlds can support different disjuncts. Treating the label as a
set of independently valid Source IDs loses correlation:

```text
w1: P=true,  Q=false
w2: P=false, Q=true
forall w: P(w) or Q(w)        == true
(forall w: P(w)) or (forall w: Q(w)) == false
```

The consumer architecture is retained as a `CONCEPTUAL` component. Explicit
ATMS environments as the complete HSM state are rejected because no bounded
label-size argument is available.

## A1 deep analysis 2: local compilation and BCP

Source: Johan de Kleer, [Exploiting Locality in a
TMS](https://dekleer.org/Publications/Exploiting%20Locality%20in%20a%20TMS.pdf).

Inspection anchors: §3 Theorems 1-4 on prime implicates and BCP, PDF p. 4;
§5 lazy-compilation procedure steps 1-10, PDF p. 5; §7 module merging and its
completeness condition, PDF pp. 6-7.

### Artifact result

The paper compiles local propositional regions and uses Boolean constraint
propagation (BCP) to avoid repeatedly performing global reasoning. It explicitly
distinguishes sound local propagation from complete arbitrary propositional
consequence and notes the NP-complete exact problem.

### Candidate mapping

Static convention templates could be compiled offline into small support
circuits. A turn would instantiate only grounded leaves (observations, accepted
actions, physical-domain facts) and propagate dirty values. A circuit boundary
would expose a summary formula to another compiler module.

### Proof obligation

For every module boundary formula `b`, local compilation must satisfy:

```text
eval(compiled_b, world, observer, epoch)
  iff
eval(original_HSM_rule_for_b, world, observer, epoch)
```

BCP alone cannot discharge this obligation. It is allowed as conservative
pruning only when a complete bounded evaluator remains on the timed path.

### Complexity and JAX relevance

A fixed circuit with `N` nodes and bounded fan-in can be evaluated by static
topological sweeps or an `O(N+E)` dirty queue. Flat opcode, operand, and value
arrays are compatible with `jit`/`vmap`. Local compilation may share structure
across games. However, compilation that enumerates prime implicates can itself
be exponential, and a variable formula arena creates a static-capacity problem.

### Counterexample and verdict

A BCP fixed point can leave a literal undetermined even though full resolution
proves it. If that literal guards an HSM Source, using “undetermined” as true or
false changes disablement. Therefore this is `CONCEPTUAL` only as a circuit
construction and sound-pruning component; BCP as the deciding algorithm is
`SCREENED OUT`.

## A1 deep analysis 3: compatible-search incremental topological ordering

Source: Haeupler et al., [Incremental Cycle Detection, Topological Ordering,
and Strong Component Maintenance](https://arxiv.org/abs/1105.2397).

Inspection anchors: §3 Figure 4 `COMPATIBLE-SEARCH` and Theorem 3.1, printed
article pp. A:7-A:8 (PDF pp. 7-8); Theorem 3.3, article pp. A:8-A:9 (PDF
pp. 8-9).

### Artifact result

For insertion-only directed graphs, compatible forward/backward search limits
reordering to vertices affected by an inserted edge. The source provides exact
graph invariants and amortized total bounds, including `O(m^(3/2))` for a main
variant.

### Candidate mapping

The transferable object is not the whole algorithm but its affected-region
discipline:

1. store reverse consumers for every support/formula node;
2. seed a queue from changed evidence/root leaves;
3. visit only dependents reachable from the seed;
4. use stable node IDs as deterministic tie-breaks;
5. fall back to a full fixed-size sweep if the dirty frontier saturates.

No HSM semantics should be mapped to “cycle exists.” Strict-past Source edges
are already acyclic chronologically; cycles can instead arise inside a compiled
logical/fixed-point module and must follow its specified pass semantics.

### Bound

For an explicit dirty subgraph `(V_delta, E_delta)`, propagation is
`O(|V_delta| + |E_delta|)` plus exact root-query costs. Across one turn this is
never worse than a full `O(N+E)` sweep if duplicate suppression is used. The
paper's amortized insertion bound does not transfer to changing HSM roots.

### Counterexample and verdict

Deleting no edge but changing the physical feasible-world relation can make a
Source root false. A graph-only incremental topological algorithm performs zero
work and returns the stale truth. Thus incremental topological ordering is
`SCREENED OUT` as a complete candidate and retained as a `CONCEPTUAL` queue and
deterministic-scheduling pattern.

## A1 deep analysis 4: dynamic matrices and transitive closure

Source: Demetrescu and Italiano, [Mantaining Dynamic Matrices for Fully Dynamic
Transitive Closure](https://arxiv.org/abs/cs/0104001).

Inspection anchors: §4.1 Data Structures 1-2 and Theorem 4, printed pp. 9-21;
§5 Definition 9, Lemmas 3-4, and Data Structure 3, printed pp. 25-26.

### Artifact result

The paper builds dynamic transitive-closure algorithms from algebraic matrix
products/polynomials, exposing explicit preprocessing, update, query, and space
tradeoffs. It is a useful upper-bound reference for maintaining dependency
reachability when graph topology itself changes.

### Candidate mapping

At HSM capacities, reachability could instead use collision-free bit matrices:

```text
reach[v] : uint bitset of nodes reachable from v
dirty_deps = OR(reach[x] for x in changed_leaves)
```

For insertions, bitset Warshall-style closure or row propagation is simple and
SIMD-friendly. For deletions, counts/witnesses or recomputation are required;
merely clearing a bit is unsound when an alternate path exists.

### Bound and memory

An `N x N` bit matrix costs `N^2` bits and closure costs roughly
`O(N^3 / word_bits)` bit operations. With small fixed `N` this can be
predictable, but if `N` is the full support-formula arena rather than at most
`H=72` Sources, memory may dominate a batched accelerator workload.

### Counterexample and verdict

Paths `a->b->d` and `a->c->d` show why a single transitive bit has insufficient
deletion provenance: removing `b->d` must not retract `a->d`. More importantly,
even perfect reachability does not say whether a root's exact world predicate is
true. The bit-matrix reachability component is `CONCEPTUAL`; algebraic dynamic
closure as the selected-action solution is `SCREENED OUT`.

## A3 deep analysis 1: canonical ATMS labels and nogoods

Source: Johan de Kleer, [An Assumption-Based
TMS](https://dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf).

Inspection anchors: §4.3 “Labels,” journal pp. 144-145; label-update
propagation, pp. 151-152; §4.9 “Retracting justifications,” p. 153.

### Artifact result

An ATMS label is an antichain of minimal consistent assumption environments.
It preserves alternate explanations rather than collapsing them into a Boolean
or a derivation count. Nogoods represent inconsistent environments. The formal
label properties—soundness, completeness, consistency, and minimality—are a
strong template for HSM support-state proof obligations.

### HSM bidirectional mapping

Forward mapping:

```text
HSM alternative derivations -> OR nodes / alternative environments
HSM joint prerequisites     -> AND nodes / environment union
physical impossibility      -> nogood or exact false leaf
Source dependency           -> labelled justification edge
```

Reverse mapping requires every retained label element to reconstruct an HSM
legal explanation under the same observer boundary, convention priority, and
accepted-history prefix. A label with no corresponding HSM derivation is not a
benign overapproximation because it can prevent Mistaken Action disablement.

### Exactness invariant

Let `Worlds(k)` be the exact feasible worlds at key `k`. A label must denote a
subset of `Worlds(k)`, and union/intersection must operate on those denotations.
Hash-consed syntax is safe only with structural equality after hashing; an
unchecked hash collision would merge different explanations.

### Complexity and ambiguity

Subset-minimal environment enumeration can output `2^n` incomparable supports.
This is an output-size lower envelope, not just a poor implementation. The HSM
hard caps bound `n`, but they do not show the resulting arena is small enough for
parallel JAX games.

### Counterexample and verdict

A scalar support count cannot distinguish `(a AND b)` from `(a OR b)` when both
currently have two contributing leaves. Deleting `a` makes the former false and
the latter true. Exact labels/circuits are therefore required if derivations are
incrementally retracted. The formula-label invariant is `CONCEPTUAL`; eager
minimal-environment enumeration is `SCREENED OUT` absent a capacity proof.

## A3 deep analysis 2: provenance semirings

Source: Green, Karvounarakis, and Tannen, [Provenance
Semirings](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf).

Inspection anchors: §3 Definitions 3.1-3.2 and Proposition 3.3, proceedings
p. 33; §4 Definition 4.1 and Theorem 4.3, pp. 34-35; §6 Theorem 6.4,
pp. 37-38.

### Artifact result

For positive relational algebra, provenance polynomials record alternative
derivations by `+` and joint participation by multiplication. A homomorphism can
later interpret the same polynomial in another commutative semiring. This is a
precise reason to retain formula shape rather than only multiplicity.

### Proposed HSM data structure

Use a hash-consed, collision-checked DAG with opcodes:

```text
LEAF_EXACT_WORLD_PREDICATE(key, predicate_id)
LEAF_SOURCE(source_id, epoch)
AND(left, right)
OR(left, right)
NOT_OR_GUARD(...)            # only after a separate semantics proof
```

Canonical operand order shares commutative nodes. Constant folding and
idempotence are allowed only for Boolean denotation; arithmetic cancellation is
not. Each Source stores a root node ID, `ever_disabled`, and first-disabled pass.

### Correctness sketch

Induct on the HSM derivation tree. Exact grounded leaves agree by oracle
definition. HSM “all prerequisites” maps to Boolean conjunction and “one of
these explanations” maps to Boolean disjunction. Hash-consing preserves syntax
because equality is structurally checked. Therefore DAG evaluation agrees with
the expanded derivation tree.

This proof does not yet cover negation, convention priority, universal
aggregation, or the operational fixed point. Those must be translated as
separate exact operators, not assumed to follow from positive-semiring laws.

### Bound and verdict

Evaluation is `O(N+E)` over the DAG; construction can be proportional to all
distinct subexpressions, whose worst case remains exponential. Flat node arrays
are JAX-friendly if a safe fixed arena bound exists. The provenance circuit is
`CONCEPTUAL`, not `VIABLE`, until an isolated prototype establishes the arena
envelope and differential equivalence.

## A3 deep analysis 3: impossibility lessons for difference

Source: Amsterdamer, Deutch, and Tannen, [On the Limitations of Provenance for
Queries With Difference](https://arxiv.org/abs/1105.2255).

Inspection anchors: §2 Figure 1 and axioms A1-A8, PDF p. 2; §3 Definition 3.1,
Proposition 3.2, and Corollary 3.3, PDF p. 3; Proposition 3.4, Corollary 3.5,
and Table 3, PDF p. 4.

### Artifact result

The paper shows that natural desired laws for provenance with relational
difference cannot all be captured by the ordinary positive semiring recipe.
Different annotations that look equivalent under positive queries can diverge
under subtraction/difference.

### HSM consequence

Source disablement must not be implemented as “subtract one derivation count.”
There are at least four distinct concepts:

1. a derivation is absent in the current plan;
2. a root is false in `M_t`;
3. a Source has ever been disabled and remains unusable;
4. a root is currently true in final `latest_M` for classification.

No single signed integer captures these states and their correlated reasons.

### Minimal counterexamples

Alternative support:

```text
root <- a
root <- b
delete(a)
```

`root` remains true. A Boolean “touched by deletion” overdeletes; a count can
handle this acyclic case but fails with correlated formulas or recursive
derivations.

Temporal split:

```text
pass 1: universal-Violation root proof=true => ever_disabled=true
final cut: root proof=false => current_root=false, ever_disabled remains true
```

Collapsing current truth and operational history returns the wrong final
Follow/Violation status or incorrectly re-enables the Source.

### Verdict

This artifact is retained as a deep negative constraint. A generic signed-count
or ordinary semiring-difference candidate is `SCREENED OUT`. An explicit product
state `(support_formula, current_truth, ever_disabled, disabled_epoch)` remains
`CONCEPTUAL`.

## A3 deep analysis 4: absorptive fixed-point provenance

Source: Dannert, Grädel, Naaf, and Tannen, [Generalized Absorptive
Polynomials and Provenance Semantics for Fixed-Point
Logic](https://arxiv.org/abs/1910.07910).

Inspection anchors: §5 Proposition 18 and Definition 19, printed/PDF p. 14;
Theorem 24, pp. 16-18; dual-indeterminate construction and Corollary 29,
pp. 20-21.

### Artifact result

The paper develops absorptive, fully continuous provenance semirings for least
and greatest fixed-point logic. Absorption removes dominated monomials, allowing
finite antichain representations in important settings while retaining proof
information.

### HSM mapping and limitation

Absorption resembles dropping a nonminimal explanation when a strictly smaller
one entails it. This could reduce a Source support DAG. But safe dominance must
be semantic under HSM worlds:

```text
support A dominates B only if, for every feasible world and every future
allowed update covered by the cache epoch, B implies A for the relevant query.
```

Syntactic subset alone may be invalid when convention priority or physical
constraints change how an explanation is interpreted.

The paper's logical fixed point is denotational. HSM's Mistaken Action process
is operational: evaluate every active root against one shared snapshot, union
new disablements, rebuild, and repeat. A generic fixed-point optimizer may reach
the same set but a different disabled epoch or final classification state.

### Complexity and verdict

Antichains are finite under the paper's conditions but not necessarily small;
their maximum size is combinatorial. Absorptive canonicalization is a
`CONCEPTUAL` compression rule only after an HSM-specific dominance theorem.
Treating generic fixed-point provenance as a drop-in replacement is
`SCREENED OUT`.

## A4 deep analysis 1: counting and Delete/Rederive

Source: Gupta, Mumick, and Subrahmanian, [Maintaining Views
Incrementally](https://www.cs.columbia.edu/~gravano/Qual/Papers/13%20-%20Maintaining%20Views%20Incrementally.pdf).

Inspection anchors: §4 Definition 4.1, proceedings p. 159; Algorithm 4.1 and
Theorem 4.1, p. 160; §7 DRed and Theorem 7.1, pp. 163-164.

### Artifact result

For nonrecursive views, derivation counting prevents deletion while an
alternative derivation remains. For recursive materializations, DRed first
overdeletes a conservative affected set and then rederives facts that still have
support. The paper also treats negation and aggregation under its database
semantics.

### Candidate HSM adaptation

Use DRed's scheduling, not its tuple truth representation:

```text
seed dirty roots from changed accepted action / observer evidence
overinvalidate all dependent compiled HSM atoms
re-evaluate dirty roots using exact formula/world predicates
rederive dependents in deterministic strata/pass order
```

Each atom needs a support formula or an exact backward proof query; a scalar
count is sufficient only for a proved acyclic multiset rule fragment.

### Exactness sketch

If (a) the dirty closure includes every atom whose derivation reads changed
state, (b) all other atom formulas are unchanged, and (c) dirty atoms are
recomputed by the original exact semantics in prescribed order, then induction
over that order yields the same materialized state as full recomputation.

For HSM, condition (c) includes an outer synchronous pass barrier. A Source
disabled in a pass cannot mutate another Source's root evaluation within that
same pass.

### Bound and counterexample

Work is `O(dirty rule matches + exact dirty root queries)`, with a worst case
equal to rematerialization. DRed therefore gives no sub-second guarantee by
itself. The recursive cycle `A <- B`, `B <- A`, plus one deleted external base
support illustrates why naive counts can stay positive without a well-founded
base derivation.

Verdict: `CONCEPTUAL` scheduling skeleton; no `VIABLE` candidate without a full
prototype and hard bound.

## A4 deep analysis 2: modern Datalog maintenance comparison

Source: Motik et al., [Maintenance of Datalog Materialisations
Revisited](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2019/MNPH19a.pdf).

Inspection anchors: Algorithm 3 and Theorem 12, journal p. 93; Algorithm 4 and
Theorem 19, pp. 98-99; Algorithm 5 and Theorem 25, pp. 102-103; §8.3
worst-case comparison, pp. 105-106.

### Artifact result

The paper formalizes and compares DRed, counting variants, and
forward/backward/forward methods. Its central transferable lesson is that
alternative derivations, recursion, and the shape of an update determine which
maintenance plan wins; no single scalar-count method dominates.

### HSM module plan

Partition an exact rule translation into modules:

- acyclic positive table rules: derivation counts may be sufficient after proof;
- recursive monotone rules: seminaive `+delta` queues;
- deletion-sensitive recursive rules: DRed-with-counting or backward/forward;
- world/CSP leaves: exact solver query with observer/epoch key;
- Mistaken Action: dedicated synchronous barrier operator;
- universal Follow/Violation: dedicated exact aggregate operator.

Every module exposes both its value and a dirty-consumer bitset. Specialized
modules can replace generic seminaive evaluation only with an extensional
equivalence proof.

### Complexity and JAX representation

Flat relations can be capacity-bounded arrays of tuple fields, validity masks,
signed deltas, and consumer bitsets. A fixed-length work queue can run in
`lax.while_loop`; overflowing a proved capacity is an explicit failure, not
silent truncation. In a batch, inactive lanes are masked and continue until the
maximum active queue length, so heterogeneous ambiguity causes SIMD divergence.

Worst-case work still approaches the old plus new materialization and all rule
matches. Thus database IVM narrows update work but does not alone rule out HSM's
nested exact-query explosion.

### Verdict

The modular event-driven architecture is `CONCEPTUAL`. It becomes `VIABLE` only
after every HSM compiler family is translated, capacity bounds are proved, and a
runnable full-path prototype passes the oracle.

## A4 deep analysis 3: differential dataflow timestamps

Source: McSherry et al., [Differential
Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf).

Inspection anchors: §3.1 Equations 1-2 and Figure 3, PDF p. 3; §3.2 and
Figure 4, PDF p. 4; §§4.2-4.4 fixed-point operators and scheduling, PDF
pp. 6-8 (the paper has no distinct proceedings folio).

The article states on PDF p. 1 that it is licensed under Creative Commons
Attribution 3.0, <http://creativecommons.org/licenses/by/3.0/>. This content
licence is not a software-reuse finding.

### Artifact result

Differential dataflow represents collections by signed differences indexed by
logical timestamps. For iterative computations, timestamps distinguish an
outer input round from inner loop iterations. Arranged traces let later updates
reuse earlier indexed changes.

### HSM mapping

An HSM timestamp needs at least:

```text
(game_turn, observer, accepted_history_epoch, mistaken_pass)
```

The partially ordered time must enforce that all root evaluations in
`mistaken_pass=p` read the same snapshot and their unioned disablements becomes
visible at `p+1`. Observer dimensions are keys, not interchangeable dataflow
times; cross-observer state reuse is legal only for observer-independent
subexpressions.

### State and invalidation

A retained trace could index exact changes to grounded facts and support-circuit
leaves. Appending an accepted action creates `+` and `-` deltas. Any change to
observer projection, physical domains, convention-priority inputs, or evidence
keys must invalidate all dependent trace entries. Hash fingerprints need a
structural equality check.

### Bound and JAX conflict

Differential reuse can make update work proportional to delta joins rather than
history length, but retained traces can grow with all historical differences.
The general runtime uses dynamic indexed collections and asynchronous progress;
that is not directly a fixed-shape JAX program. A JAX adaptation needs audited
tuple capacities, fixed queues, deterministic reductions, and bounded trace
compaction.

### Counterexample and verdict

If a newly disabled Source is fed back immediately while other roots from the
same pass are still being evaluated, the output differs from the synchronous
HSM pass. Therefore timestamp discipline is semantic, not an implementation
detail. The epoch/pass delta model is `CONCEPTUAL`; the runtime architecture is
not transferred wholesale.

## A4 deep analysis 4: DBSP's compositional stream calculus

Source: Budiu et al., [DBSP: Automatic Incremental View Maintenance for Rich
Query Languages](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf).

Inspection anchors: Theorem 2.20 and Definition 3.1/Theorems 3.3-3.4, PVLDB
p. 1604; Algorithm 4.6, Proposition 4.7, and §4.4, pp. 1605-1607; Algorithm
5.3 and Theorem 5.4, p. 1608; §6, p. 1609; Lean verification, p. 1611.

### Artifact result

DBSP models database histories as streams, derives incremental operators using
integration/differentiation, covers rich nonmonotone relational operations and
recursion, and mechanizes important algebraic results. It avoids query-specific
heuristics at the semantic derivation level.

### HSM translation proposal

The promising research path is to define an HSM-specific typed stream algebra,
then derive deltas compositionally:

```text
observer_project : ArchiveStream -> ObserverFactStream
compile_rules    : ObserverFactStream x DisabledStream -> PlanStream
root_truth       : PlanStream x ExactWorldState -> RootTruthStream
barrier_union    : RootTruthStream(pass p) -> DisabledDeltaStream(pass p+1)
classify         : LatestPlan x EverDisabled -> FollowViolation
```

Unlike generic relational streams, `ExactWorldState` includes constrained-world
correlations and the exact solver. `barrier_union` is a primitive with the
audited synchronous semantics. `ever_disabled` is integrated over disable
events but never differentiated back into current truth.

### Correctness sketch

1. Give every primitive an extensional meaning equal to its HSM source function.
2. Prove each delta operator reconstructs the primitive output stream after
   integration.
3. Prove the barrier timestamp order implements `D_(p+1)=D_p union A(M_p)`.
4. By composition, integrated final outputs equal full HSM recomputation.

This is a proof plan, not a completed proof. In particular, a generic algebraic
rewrite must not reorder convention priority or universal/existential queries.

### Complexity and counterexample

DBSP does not supply a small data-independent bound for this HSM program. Its
Z-set cancellation also cannot replace proof identity: two `+1` derivations and
one `-1` deletion leave multiplicity one, but the surviving derivation may be
world-incompatible with a downstream conjunct.

Flat fixed-capacity streams and static operators could be JAX-compatible, but
general DBSP hash maps/dynamic collections are not. Verdict: the compositional
derivation method is `CONCEPTUAL`; no `VIABLE` candidate exists in this wave.

## Cross-deep synthesis

The deep sources converge on one coherent but still unvalidated architecture:

1. compile static convention structure into exact, hash-consed support circuits;
2. retain formula identity and world correlation, not only Boolean truth or
   derivation counts;
3. persist exact observer/epoch keyed materialized leaves and delta summaries;
4. use collision-checked IDs, reverse-consumer bitsets, and bounded dirty queues;
5. implement Mistaken Action as an explicit synchronous outer barrier;
6. retain `ever_disabled` separately from final current root truth;
7. use module-specific exact IVM for acyclic, recursive, negative, aggregate,
   and CSP/world-query operators;
8. retain a complete bounded recomputation route for any dirty region whose
   specialized incremental path is inapplicable.

No inspected source proves that the required formula arena or exact world-query
work fits the HSM latency target. No prototype was authored in this search wave.
Accordingly, this integrated architecture is `CONCEPTUAL`, not `VIABLE`,
`FINALIST`, or `QUALIFYING`.

## Falsification target: causal epochs plus unary guarded counterexamples

The coordinator supplied two later research notes after the web review:
[`causal-epoch-lemma.md`](../../evidence/current/causal-epoch-lemma.md), which is
described there as corrected after independent source/proof review but still
unprototyped, and
[`decision-branch-collapse-lemma.md`](../../evidence/current/decision-branch-collapse-lemma.md),
which explicitly remains unreviewed and unexecuted. This section does not
promote either note to external fact. It asks whether the inspected TMS/IVM
families could implement and, importantly, falsify the proposed combination.

The branch-collapse target replaces arbitrary branch enumeration by materialized
relations/formulas for:

```text
base:       W0(x), U_F(x), U_V(x)
per guard:  W_j(x) AND S_j(x)
queries:    EXISTS(W0), EXISTS(W0 AND NOT U_F), EXISTS(W0 AND U_V),
            and OR_j EXISTS(W_j AND S_j)
```

The epoch target evaluates every old root under disabled-Source cuts derived
from earlier first-disable epochs. Crucially, an accepted-action append changes
the ONTIC evidence coordinate, so every old root's physical formula is dirty
unless a finer theorem is later proved. “Retain the old Boolean root answer” is
therefore an immediate falsification failure.

Assessment by inspected family:

| Family | What can be retained | Required all-old-root action | Main falsifier |
|---|---|---|---|
| ATMS/provenance DAG | collision-checked circuit topology, stable convention leaves, reverse consumers | invalidate every ONTIC/world leaf, propagate changed formulas, and re-evaluate all base/unary existential emptiness queries | retaining old environments/nogoods as valid worlds after evidence changed |
| DRed/B/F | rule indexes, dependency closure, stable non-ONTIC tuples | seed every historical ONTIC root dirty; overinvalidate and exactly rederive base and unary guarded relations | a scalar count surviving although its last physically feasible proof disappeared |
| differential/DBSP | operator graph, epoch/pass timestamps, arranged stable factors | inject signed evidence deltas into every affected old-root arrangement; preserve the synchronous pass barrier | asynchronous feedback from a newly disabled Source into a root in the same pass |
| factorized/higher-order IVM | shared base factors, unary guard delta views, materialized residual joins | recompute or delta-update every evidence-dependent factor; share unchanged relation subtrees across roots/guards | assuming an HSM universal/negated factor has a valid ring inverse without proof |
| dynamic graph reachability | root-to-leaf dirty closure only | mark all roots reachable from changed ONTIC leaves | topology unchanged while physical truth changed, producing zero graph updates |

The best source-derived representation is a factorized Boolean relation or
collision-checked formula DAG shared by `(root, epoch_cut, guard)` queries. A
unary guard should be a delta from `W0`, not a separately rebuilt full physical
relation, but the identity
`W_j = W0 AND added_guard_constraints_j` must be proved from the current Guard
consumers. Universal Follow is queried as absence of a counterexample, retaining
the empty-world behavior explicitly.

This combination still has an unresolved envelope. With `B<=72`, up to 73
epoch cuts per root, up to four ambiguous identities, and up to 181 selected
guarded rows before grouping, eager dense materialization can exceed acceptable
batched memory. IVM can share structure; it cannot make the output circuit or
exact physical relation small by definition. The correct funnel verdict remains
`CONCEPTUAL`, with the unreviewed branch collapse serving as a high-priority
prototype/falsification target rather than evidence of success.
