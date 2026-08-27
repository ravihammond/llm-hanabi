# W1-2 deep source analyses: exact queries, watched propagation, and bounded specialization

Access date: 2026-08-26. Owner: W1-2. This memo supports formulations B1,
B6, and C6 and families F04--F06. The machine-readable source record is
[`w1-2-ledger.jsonl`](w1-2-ledger.jsonl).

Evidence labels used here are `SOURCE FACT`, `PROVED BOUND`, `INFERENCE`, and
`HYPOTHESIS`. An external theorem is a source fact about its own model; its HSM
mapping is an inference until a prototype establishes the model correspondence.
No result below is a measured HSM latency result.

## Shared HSM boundary for every analysis

Any imported algorithm must preserve the complete observable relation, not only
ordinary finite-domain satisfiability. Its key must include `(generation,
selected outer observer, evidence boundary, historical boundary, historical
actor, Stable Card)`. It must retain FALSE/TRUE/UNKNOWN Application states,
correlated Connection routes, complete physical witnesses and exact deck-copy
limits, Source dependencies, Mistaken Action's ever-disabled history as distinct
from its final snapshot, every convention family and priority/reduction rule,
and current fixed-capacity behavior including unresolved D01--D20 authority.

Audited five-player caps used below are `H=72`, `C=50`, `I=25`,
`D_cap=1,058` with width 32, `G_cap=112`, `F_cap=1,460`,
`IR_cap=77,098`, `Z_cap=1,825`, `L_cap=19,862`, `L_s=181`,
`S_cap=72`, `V_cap=3,600`, `PS_cap=3,360`, and `Phi_cap=400`.
One deletion-only branch has at most
`32*1,058 + 25*50 = 35,106` Decision/physical value deletions, but this
bound does not cover turn updates that add values. The current loose nested
risk is `J_D*Q_max*N_W*(W_card+C^4)` per narrow solve, with historical
invocation multiplicity up to `B(B+1)` under the common packet's loose bound.

The coordinator's
[`decision-branch-collapse-lemma.md`](../../evidence/current/decision-branch-collapse-lemma.md)
has now received independent source/proof review in
[`decision-source-collapse-review.md`](../../evidence/reviews/decision-source-collapse-review.md).
For the current emitted selected/historical narrow-plan fragment, the review
confirms downward closure in clue branches and the all-false projection. It also
finds a stronger census fact: every selected Action License has
`decision_id=guard_id=-1`, including Save-response, so
`M_sv_guarded=0`. The subsequently reviewed
[`all-false-decision-quotient-lemma.md`](../../evidence/current/all-false-decision-quotient-lemma.md)
proves that, under its capacity-fit/writer-census assumptions, every
non-BRANCH Decision value is dormant at the all-false point. The exact current
query is therefore over complete physical assignment `x` alone, without
equating an Identity Decision to a physical variable. Full intended-contract
authority, a runnable differential, and a bounded fast implementation remain
separate obligations.

## D1. Ultimately Incremental SAT

Source: [`w01-a2-006`](https://ofers.dds.technion.ac.il/publications/sat14.pdf),
Section 3, Invariants 1--3 and Algorithms 3--6, especially Algorithms 5--6,
printed pages 7--10. The opened paper does not state a reuse licence.

### Recovered algorithm and invariant

`SOURCE FACT`: The paper distinguishes temporary assumptions from clauses that
become pervasive in later incremental stages. Its temporary-to-pervasive (T2P)
discipline records dependencies so preprocessing and learned information do not
silently survive after the assumptions supporting them cease to hold.

Concretely, Algorithms 3--4 save clauses subsumed by temporary clauses in
`SubsumedClauses[c]` and record temporary self-subsumption as resolution, so a
resolution DAG retains the dependencies needed for recovery. Algorithm 5 starts
from assumptions in `A[i-1] ∖ A[i]`, traverses their descendant clauses by BFS,
collects each clause's invalidated roots `A(c)`, adds the negated roots to make
the clause pervasive, and restores saved subsumed clauses. Algorithm 6 orders
the stage transition as `UndoAssumptions`, add newly active assumptions as unit
clauses, then incremental preprocessing. The implementation retains deleted
learned clauses in the dependency DAG when they can still support recovery and
stores the backward-reachable portion needed from assumptions; it is not merely
a cached answer keyed by the current assumption vector.

Abstractly, maintain a persistent formula `F`, solve `F` under temporary
assumptions `A_t`, and promote an assumption-dependent fact only through a
guard/dependency representation that remains a consequence in every later
stage where it is reused. The correctness invariant is:

```text
for every retained learned/simplified fact c and every stage s using c,
the persistent theory plus c has the same models relevant to stage s as the
persistent theory before c was retained.
```

This is stronger than matching a cached answer on one prior query.

### Bidirectional HSM mapping

- SAT persistent clauses map to immutable topology and exact semantic factors.
- Assumptions map to `FinalFollow`, `not FinalFollow`, `FinalViolation`, active
  Source masks, and the exact observer/evidence coordinate.
- A promoted clause maps back only to an HSM nogood with explicit generation,
  authority, Source, and domain dependencies.
- HSM domain widening, Source retraction/re-enabling, Repair, or observer change
  maps to removing an assumption or changing the base theory, not appending a
  harmless query literal.

The reverse map fails if a physical/cardinality propagator cannot emit a valid
explanation clause. Such a propagator cannot be treated as an ordinary SAT
clause without a model-bijection proof.

### Complexity, hard caps, JAX, and counterexample

`SOURCE FACT`: incremental reuse can avoid repeating work, but the paper gives
no polynomial conflict bound for general SAT. `PROVED BOUND`: a complete DPLL
fallback remains exponential in the encoded choice count; neither three calls
nor retained clauses remove that bound.

An HSM implementation would require fixed clause, occurrence, learned-clause,
trail, and step arenas. Those capacities have not been derived from the audited
tables. A bounded `lax.while_loop` is exact only if exhaustion has an exact,
also-bounded route; returning UNKNOWN or falling back to the current nested
solver is disqualifying.

Counterexample: learn `card c != r` while Source `s` is active. A later Repair
or Source retraction widens `c` so `r` is again feasible. Reusing the clause
under only a generation hash deletes a valid explanation and can flip Follow.

Consequence: incremental assumptions are a sound cache-discipline pattern, but
generic incremental CDCL is `SCREENED OUT` as the complete hard-latency
algorithm. It may support a separately bounded relation evaluator.

## D2. Incremental inprocessing with reconstruction

Source: [`w01-a2-008`](https://doi.org/10.1007/978-3-030-24258-9_9),
Sections 3--4, Figure 5, and Propositions 2--4. The opened paper states no
licence.

### Recovered algorithm and proof obligation

`SOURCE FACT`: incremental variable elimination and other inprocessing steps
need a reconstruction stack plus side conditions governing which clauses may be
weakened, dropped, or restored. The paper supplies an example in which adding
information after an apparently safe simplification makes naive reuse unsound.

The useful invariant is not merely equisatisfiability of a simplified formula:

```text
SAT(F_s under A) iff SAT(F'_s under A), and a model/status required by the
client can be reconstructed through the current valid reconstruction stack.
```

For HSM, output labels and supported domains make model reconstruction material;
plain equisatisfiability is too weak.

### HSM mapping and incompatibility

- A simplified Decision/factor maps to an eliminated SAT variable/clause.
- The reconstruction stack maps to enough exact data to recover physical
  witnesses, selected license activation, and supported domains.
- A new historical action, domain widening, Source change, or Grounded Repair
  maps to a stage change that may invalidate elimination side conditions.
- The reverse mapping requires all three-valued Application and correlated-route
  states to remain reconstructible, not just a Boolean SAT model.

Counterexample: eliminate a singleton route alternative and retain only its
current physical consequence. A later Source retraction re-enables its sibling;
the shortened formula still has models, but it loses which route explains a
license and therefore can produce the wrong Mistaken/Follow mask.

### Bounds and JAX consequence

The paper supplies sound calculus rules, not a real-time search bound. A static
JAX representation needs fixed arrays for eliminated records and restoration
events and an exact overflow policy. Reconstruction is part of the timed path.
The technique is a `CONCEPTUAL` invalidation component, not a complete B1
candidate.

## D3. Lazy clause generation in retrospect

Source: [`w01-a2-014`](https://doi.org/10.1007/s10601-026-09390-9),
Sections 2--4 for explanations and architecture and Section 6/Table 1 for the
comparative example. The article is CC BY 4.0.

### Algorithm and correctness invariant

`SOURCE FACT`: lazy clause generation (LCG) combines finite-domain propagators
with Boolean learning. Each pruning or conflict is accompanied by an explanation
over a chosen literal language; CDCL resolution then learns clauses. Different
literal languages and propagators can produce very different reuse. Section 6's
two closely related linear-constraint models and Table 1 report large reductions
in failures and runtime after exposing partial-sum variables. The paper also
notes that exponentially many partial sums are possible, but it does not prove a
formal exponential separation or make all CSPs polynomial.

The HSM invariant would be:

```text
whenever propagator P removes value v under state S, its emitted reason R is
entailed by the complete HSM relation and R entails that v has no completion;
every learned clause is a consequence of exact, still-valid reasons.
```

### Bidirectional mapping and concrete failure

- Domain literals map to Decision/identity membership facts, Guard status, and
  Source activity only where their three-valued meaning is encoded exactly.
- Global propagators map to exact-copy matching, generalized cardinality,
  correlated Connection packages, formulas, and license hierarchy.
- Learned clauses map back to HSM nogoods only if observer/evidence coordinates
  and every explanation dependency are present.

Local reasons such as “card `a` has some support for rare identity” and “card
`b` has some support for rare identity” are insufficient when there is one
remaining physical copy. A global-copy explanation must expose the joint Hall
conflict. Flattening the two statements accepts a world with no physical
witness.

### Complexity and implementation consequence

LCG can reduce explored nodes but retains exponential worst-case search. Static
JAX needs bounded literal, reason, watch, trail, learned-clause, and step arenas;
the audited encoder-size ceiling is unresolved. Under `vmap`, the hardest lane
determines a masked while-loop's makespan. LCG is `CONCEPTUAL` as an exact
branching seam around specialized propagators, not `VIABLE` without a complete
prototype and hard envelope.

## D4. Gent's optimal circular watched supports

Source: [`w01-a2-018`](https://doi.org/10.1613/JAIR.4016),
Procedure 3, Theorems 10, 12, 13, and Proposition 14. The repository copy
states AI Access copyright/all rights reserved.

### Data structure, invariant, and bound

`SOURCE FACT`: for a support list of length `N`, keep a circular resume point.
When the watched support stops being acceptable, continue forward rather than
restart. Under downward DFS and branch-monotone acceptability, backtracking need
not restore the watch. The paper proves at most `2N-2` acceptability checks for
the relevant left-branch traversal segment/list and proves optimality in its
model.

```text
if watched support is acceptable: sleep
else scan circularly from successor until support or exhaustion
```

### HSM mapping

- A support maps to a complete support tuple for one local HSM constraint, not
  an independently supported identity bit.
- Acceptability maps to every tuple component remaining in its exact domain and
  its Guard/Source being active under the current branch.
- A watch failure maps to a value deletion event; exhaustion maps to a sound
  local deletion or contradiction.

The reverse map requires a separate support definition for restriction,
Connection, prerequisite, witness, cardinality, predicate-set, and formula
rows. An arbitrary selected license is an output factor, not automatically a
propagator.

### Incompatible updates, JAX, and consequence

Turn updates can widen domains and re-enable Sources, violating monotone
acceptability. A watch that exhausted a list must then be reset or reawakened.
Counterexample: Source retraction makes route `r` feasible after its only
support was skipped; retaining the old exhaustion status removes the route.

Store support tuples, resume indices, active masks, and queue entries in fixed
arrays; a deterministic ring queue can lower to `lax.while_loop`. The `2N-2`
bound does not bound the number of search nodes or total support-list lengths.
Circular watches are a `CONCEPTUAL` B6 component.

## D5. AC2001 residues

Source: [`w01-a2-022`](https://doi.org/10.1016/j.artint.2004.11.005),
Figure 3 and Theorems 2--3. The opened copy states no licence.

### Algorithm and proof

For each directed binary arc and value, AC2001 retains `Last`, the most recent
support in the other domain. A revision first validates `Last`; if invalid, it
searches only later values in a stable order. `SOURCE FACT`: the paper proves
the same deletions as AC-3 and bounds time by `O(e*d^2)` and space by `O(e*d)`
for `e` binary constraints and domain size `d`.

The invariant is exact local support:

```text
a remains in D(x) only if the binary relation has b in D(y) supporting (a,b);
Last never skips a still-possible earlier support during a shrink-only run.
```

### HSM boundary

Binary residues fit equality/restriction fragments and some compiled relation
edges. They do not establish joint feasibility for high-arity Connection
packages, formulas, exact deck copies, or global cardinality. Arc consistency
can leave every card value locally supported while no complete copy-respecting
assignment exists.

Additions invalidate the “search only later” argument. Root versions must
reset affected residues on widening, Source change, or Repair. Arrays
`last[constraint,value,direction]` are JAX-friendly, but the full static
incidence capacity is not yet derived. AC2001 is a `CONCEPTUAL` local kernel,
not a complete solver.

## D6. Compact-Table reversible sparse bitsets

Source: [`w01-a2-025`](https://arxiv.org/abs/1604.06641), Sections 5--6
and Algorithms 1--2. The paper is distributed by arXiv; no software licence is
stated in the artifact.

### Algorithm, layout, and invariant

`SOURCE FACT`: Compact-Table represents the currently valid tuples of a
positive extensional constraint as a reversible sparse bitset. Precomputed
support masks associate each `(variable,value)` with tuples containing it.
Domain changes intersect the current table with the union of relevant masks;
a value is removed when its support-mask intersection with the current table is
empty.

```text
currTable == exactly the original tuples compatible with current local domains
```

This invariant proves generalized arc consistency for that table. Sparse active
word indices avoid scanning zero words; reversibility supports search.

### HSM mapping and limits

- Tuple positions map to the full correlated variables of one HSM factor.
- Tuple masks map back to legal Connection alternatives or physical predicate
  combinations only if the table enumerates the entire correlation.
- Reversible words and sparse indices map to trail state.

An HSM table made from independent per-card masks would be lossy. A complete
extensional table for all semantics may itself be exponential, so Compact-Table
does not supply the missing representation bound. Exact copy/cardinality still
needs a global propagator or complete assignment relation.

Static `uint32[table_word_cap]`, support masks, sparse indices, and reversible
levels fit JAX, but the active-word list needs deterministic bounded updates.
It is a `CONCEPTUAL` B6 factor kernel.

## D7. Offline partial evaluation

Source: [`w01-a2-034`](https://www.researchgate.net/profile/Peter-Sestoft/publication/213882771_Partial_Evaluation_and_Automatic_Program_Generation/links/5704f27108ae13eb88b92a5f/Partial-Evaluation-and-Automatic-Program-Generation.pdf),
Chapters 4--8, printed pages 57--203. The book is by Neil D. Jones, Carsten K.
Gomard, and Peter Sestoft (Prentice Hall International, 1993, ISBN
0-13-020249-5). This is a directly reopened author-uploaded full copy; the
[current IT University author page](https://studwww.itu.dk/people/sestoft/pebook/)
is the canonical work page. Copyright transferred to the authors in 1999; no
open reuse licence is stated.

### Pipeline and correctness equation

`SOURCE FACT`: offline partial evaluation first performs binding-time analysis,
then specializes a program using known static inputs, memoization, and
generalization to control termination/polyvariance. A correct residual program
obeys:

```text
run(specialize(P, static), dynamic) == run(P, static, dynamic)
```

for every dynamic input in scope. Excessive polyvariance duplicates residual
code; over-specialization can prevent termination or cause code growth.

### HSM mapping

Static inputs may include five-player topology, table capacities, convention
configuration, action geometry, and schedule/layout class. Dynamic inputs must
include all private/public evidence, Source/Mistaken state, Applications,
domains, history payload, and capacity status. Moving a semantic feature into
the static discriminator is valid only if the discriminator is collision-free
and exhaustive.

Runtime specialization is forbidden by C6. Pre-generate every route before
gameplay, keep a universal route, and compare both on class overlap. The book
does not bound class count, compiled bytes, or universal fallback work.

Counterexample: classify only by action kind and ambiguous-card count. Two
states share that class but differ in Critical Save priority and ever-disabled
Source history; a residual kernel constant-folding one outcome is unsound.

Consequence: partial evaluation supplies the C6 design vocabulary, not a
qualifying fallback. It is `CONCEPTUAL` only around an independently bounded
universal evaluator.

## D8. DyC dynamic specialization

Source: [`w01-a2-036`](https://doi.org/10.1016/S0304-3975(00)00051-7),
Section 5.3 (printed pages 7--8), Section 7.5 (page 16), Section 8.3 (page 18),
and Section 9 (page 19). The paper states no reuse licence.

### Recovered system and adverse evidence

`SOURCE FACT`: DyC uses annotations, binding-time analysis, polyvariant
division, runtime code generation, and caches. It distinguishes demand and
speculative generation and discusses cache/code-size tradeoffs. Its limitations
are distributed across the paper: Section 5.3 describes partially static data
and unsafe programmer assertions; Section 7.5 says the static-path linearization
algorithm can be exponential in sequential static branches; Section 8.3 calls
partially static/global data support a major weakness; and Section 9 separately
contrasts C-mix's near-linear analysis with DyC's exponential-worst-case
intraprocedural analysis. These are two distinct exponential statements, not one
generic “limitations section” claim.

The useful C6 structure is `(exact class key -> residual program, validity
epoch)`, but runtime compilation is expressly outside the HSM contract. Cache
identity must be full equality, not an unchecked hash.

### HSM counterexample and bound

If a generated route is cached by `(turn, action kind)` but omits outer
observer/evidence boundary, a batch lane can reuse deductions derived from
another player's visible hand. If Source or Repair changes an assumed constant,
deoptimization must happen inside the timed boundary.

DyC offers no bounded exact fallback and its code-generation topology is not
JAX `jit`/`vmap` compatible as written. Its negative evidence screens out
runtime adaptive specialization. Only offline, pre-lowered scheduling variants
remain `CONCEPTUAL`.

## D9. Semantics-preserving staging

Source: [`w01-a2-048`](https://arxiv.org/html/2606.30854v2), version 2,
Section 5.2 Theorem 5.5 (PDF page 16/printed page 17), Section 5.3 Lemma 5.7
and Theorems 5.8/5.10 (PDF page 17/printed page 18), Section 6.1's mutable-store
failure (printed pages 18--19), and Sections 6.2--6.3's restricted-reference
result (pages 19--22). The paper is CC BY 4.0.

### Proof shape

`SOURCE FACT`: for its typed base calculus, the paper defines stage erasure and
proves contextual equivalence through a binary logical relation; Lemma 5.7
handles let-insertion, Theorem 5.8 handles one-step reduction, and Theorem 5.10
relates generated code to the erased unstaged program. Section 6 then shows that
unrestricted first-stage mutable stores break erasure preservation. Its
restricted reference calculus restores the result by confining store effects to
the second stage and keeping the first stage store-pure.

For C6 the analogous proof obligation is relational, not merely type safety:

```text
for every supported state s with class(s)=k,
observable_and_next_state(specialized[k](s))
  == observable_and_next_state(universal(s)).
```

The equality includes capacity status, retained-state invalidation, and exact
tie-breaking, not only `(follows, violates)`.

### Static JAX realization and gaps

Use a collision-free integer class ID and pre-lowered `lax.switch` branches
with shape-identical state. All branches must compile before gameplay. Under
`vmap`, predicated execution or divergent route work can make the hardest class
dominate a batch; report whole-batch makespan.

The external theorem does not apply directly to JAX effects, fixed arrays,
observer authority, or overflow. It supplies a reviewer checklist. C6 remains
`CONCEPTUAL` pending a route-by-route HSM proof and differential prototype.

## D10. Schaefer's dichotomy: positivity is not enough

Source: [`w01-a2-049`](http://www.khoury.northeastern.edu/home/lieber/courses/csg260/f06/materials/papers/max-sat/p216-schaefer.pdf),
Introduction, Theorem 2.1, and the examples on printed pages 217--218. The
opened ACM paper copy is copyrighted; no reuse terms are stated.

### Exact external result

`SOURCE FACT`: for a fixed finite set of Boolean relations, generalized SAT is
polynomial in six stated cases (0-valid, 1-valid, weakly positive, weakly
negative, affine, or bijunctive) and otherwise NP-complete, subject to the
paper's definitions. Its positive exactly-one-of-three relation is
NP-complete. Thus “the syntax contains no negated input literals” is not a
tractability proof.

### Residual tractability after the reviewed branch collapse

For the reviewed current-emitted fragment and fixed physical assignment `x`,
branch feasibility is downward-closed because setting `b_j=false` deactivates
constraints. This yields `exists b: W(x,b) iff W(x,0)`. It does not show that
the residual predicate `W(x,0)` is Horn, affine, bijunctive, or
otherwise cheap. Exact copies, correlated alternatives, NOT formulas, and
physical predicates remain.

A guarded arbitrary factor has shape `not b_j OR C_j(x)`. It is monotone in the
guard coordinate but can inherit all difficulty of `C_j`. Schaefer therefore
supports two conclusions only:

1. the reviewed quantifier collapse is a source-specific current-fragment
   theorem; and
2. generic positive/monotone CSP literature cannot bound the remaining HSM
   physical relation without a relation-language proof.

### Downward-family counterexample and finite escape hatch

Lubell's opened theorem (`w01-a2-055`) shows that a boundary antichain of a
generic downward-closed family can have `binomial(M,floor(M/2))` members. Hence
compiling all maximal feasible guard sets is not bounded by a small polynomial
in branch count. The current-emitted theorem avoids that compilation entirely:
the all-false relation is enough, because selected licenses are all unguarded.
The antichain result still rejects any inference that monotonicity by itself
makes a future-schema guarded problem compact.

HSM has a source-scoped finite escape hatch after composing the reviewed
all-false Decision quotient with the independently reviewed `n<=4` ONTIC
frontier: exhaustive physical assignment evaluation has the fixed universe
`25^n <= 390,625`. This removes the Decision axis because its consumers are
dormant, not by fusing symbolic Identity Decisions with physical variables. It
is still a conceptual source proof rather than runnable differential or latency
evidence. The older loose `25^8` joint-axis construction is retained only as a
screened historical alternative superseded by the quotient.

Verdict: generic monotone/positive guarded CSP is `SCREENED OUT`; the reviewed
current-fragment branch and Decision quotients are retained as a `CONCEPTUAL`
reduction, not a tractability or timing result. A bounded physical-relation
implementation, capacity handling, and differential proof remain.

## D11. Horn forward chaining is a conditional fast path

Source: [`w01-a2-050`](https://www.seas.upenn.edu/~cis5110/Dowling-Gallier-Horn-sat.pdf),
Theorem 1, Algorithm 2, and Section 4.2. The paper is publisher-copyrighted;
no reuse terms are stated.

### Algorithm, invariant, and complexity

`SOURCE FACT`: Dowling and Gallier compute the least satisfying assignment of
a satisfiable Horn formula. Each clause stores a count of antecedents not yet
true; occurrence lists identify clauses touched by a newly true literal; ready
clauses enter a queue. Each relevant literal occurrence is processed once,
giving linear time in the encoded formula size under the paper's indexing
assumption.

```text
truth queue contains newly forced atoms;
counter[c] equals antecedents of c not yet forced;
counter[c]==0 forces c's head or proves contradiction.
```

### HSM mapping and failure boundary

Guard/Source dependency activation and some positive provenance rules might
compile to Horn implications. They can use this exact event queue. But the
complete selected relation includes multi-valued identities, exact-copy
capacity, all-different-style conflicts, correlated alternatives, and formula
NOT. No reviewed proof places those factors in Horn SAT.

Counterexample: two ambiguous cards each admit identities `{r,s}` but only one
copy of `r` remains, while a correlated route requires both to be `r`. Horn
forward reachability over individual possibility atoms does not refute the
joint physical impossibility unless a global explanation is encoded; adding
arbitrary such explanations can recover general SAT.

The one-way queue also does not handle widening: retracted Sources or restored
domains require rebuilding or exact dynamic truth maintenance. In JAX, the
queue and counters are straightforward fixed arrays, but formula/occurrence
capacity and a complete residual solver remain unresolved.

Verdict: Horn propagation is `CONCEPTUAL` as a proven subkernel, never as the
universal B1/B6 path without a full relation-language proof.

## D12. Knowledge compilation for counterexample queries

Primary source: [`w01-a2-051`](https://arxiv.org/pdf/1106.1819),
Sections 3--5, Definitions 4.1--4.6 and 5.4--5.5, and Tables 5 and 7. The
paper bears AI Access Foundation/Morgan Kaufmann copyright; no reuse terms are
stated in the opened copy. Supporting anchors are Bryant's
[`w01-a2-052`](https://www.cs.cmu.edu/~bryant/pubdir/ieeetc86.pdf),
Darwiche's d-DNNF compiler
[`w01-a2-053`](https://cdn.aaai.org/AAAI/2002/AAAI02-094.pdf), and the SAT
counterexample reduction
[`w01-a2-054`](https://faculty.sist.shanghaitech.edu.cn/faculty/songfu/cav/TACAS99.pdf).

### External algorithmic result

`SOURCE FACT`: the knowledge-compilation map classifies target languages by
succinctness, polytime queries (including consistency and entailment), and
polytime transformations (including conditioning). Conditioning a compiled
theory on a term preserves the models consistent with that term; consistency
then answers an existential counterexample query. The cost is polynomial in
the *compiled representation size*, not necessarily in the original theory.

Bryant supplies canonical OBDD restriction and memoized Apply, but also
ordering sensitivity and exponential lower-bound families. Darwiche compiles
CNF by case analysis, decomposition, unique nodes, and residual-theory caches;
the compilation/output size lacks a universal small bound. Biere et al. prove
the general logical pattern `universal property <-> no existential model of its
negation`, but bounded model checking's temporal completeness bound is not an
HSM latency argument.

### Current-fragment HSM compilation

Under the independently reviewed current-emitted theorems, compile the exact
physical relation rather than the `2^M` clue-branch lattice or a residual
Decision axis:

```text
X0  := exact complete physical assignment x feasible with every clue branch
       false and every non-BRANCH Decision axis quotiented as dormant
HF  := hierarchy-resolved Follow label over X0
HV  := hierarchy-resolved Violation label over X0

sat      := nonempty(X0)
follows  := sat AND NOT nonempty(X0 AND NOT HF)
violates := nonempty(X0 AND HV)
```

Historical universal Violation reduces to `sat AND
NOT nonempty(X0 AND NOT HV)`; per-rule universal Violation uses the analogous
counterexample mask. Empty `X0` returns both public Booleans false.

### Conditional correctness proof

Required quotient: every member of `X0` names one complete physical model of the
current protected narrow solve, and every protected feasible cell/witness
projects to such an assignment without changing its output label. Downward
branch feasibility makes every feasible `(x,b)` project to `(x,0)`. At that
point all relationship Decision consumers are behind false true-only Guards,
base literal/copy feasibility is Decision-independent, and every selected
license Decision/Guard reference is null. Non-BRANCH Decision multiplicity
therefore cannot change a Boolean fold. This is dormancy, not variable fusion.

### Fixed fallback, space, and JAX layout

The reviewed Decision quotient and frontier size `n<=4` imply a dense base-25
physical universe of `25^4=390,625` bits,
`ceil(390,625/32)=12,208` `uint32` words, or 48,832 bytes. The pre-review loose
independent four-plus-four-axis `25^8` relation (about 19.1 GB) is a screened
historical alternative, not a remaining requirement. ZBDDs/OBDDs may compress
some relations but add no stronger universal bound.

Static candidate arrays must represent physical `x`, label masks, exact factor
masks or batched predicates, row/source arrays at audited capacities, and fixed
reductions. A physical-only `assignment_valid[12,208]` layout is the reviewed
capacity-fit current-emitted safety universe; a scope validator must reject any
new writer outside that proof. No runtime DAG allocation or host SAT solver is
allowed.

`PROVED BOUND`: current-emitted branch elimination changes one narrow query to
`O(T_base(x))` with shared Boolean reductions and `M_sv_guarded=0`, independent
of the number of clue-branch valuations. `PROVED BOUND, source-scoped to the
reviewed Decision quotient and frontier`:
straight enumeration is `O(25^n*R)` for `n<=4` and exact per-assignment factor
cost `R`. Neither bound covers retained/update work, chronological Knowledge
solves, Source graph maintenance, exact incidence scans, compilation, or
synchronization, and neither proves one-second latency.

Under `vmap`, a proved dense enumeration has predictable work, while active
factor masks still make the longest lane determine batch makespan. Per-game
memory and whole-batch latency must be measured, not divided by batch width.

### Falsification plan and consequence

Test the confirmed current fragment (including unguarded Source-sensitive Save
responses) and synthetic out-of-fragment guarded negative licenses, guarded
Follow, false-gated constraints, non-null license Decisions, formula NOT and
positive-minimum Meaning Constraints. As a quotient falsifier, enumerate
distinct non-BRANCH `i` values at fixed `x` and require identical feasibility
and labels; also test disabled Sources, exact duplicate copies, empty worlds,
and same-final/different
ever-disabled histories. Unemitted schema rows must be rejected explicitly or
sent to an equally bounded exact path. Every class uses the full observer key.

Verdict: the branch/Decision-collapsed physical relation is `CONCEPTUAL`, not
`VIABLE`. The source-scoped quantifier reductions and `25^4` universe are
independently reviewed for capacity-fit current emitted rows, but still require
an integrated prototype, scope validator, differential parity, and measured
maximum.
