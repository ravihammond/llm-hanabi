# W1-3 deep analysis: exact factor elimination and static batched work

Date accessed: 2026-08-26. Owner: W1-3. This memo resolves every `deep`
row in `w1-3-ledger.jsonl`. It analyzes B2, including C3 as an implementation
sublens, and C5. It does not approve a candidate or report a prototype result.

## Scope and evidence discipline

- `SOURCE FACT` labels paraphrase the directly opened source at the anchor in
  its ledger row.
- `PROVED BOUND` labels are derivations stated with their assumptions.
- `INFERENCE` labels map source results to HSM but have not been measured.
- `HYPOTHESIS` labels are prototype targets.
- No timing in this memo is measured. No external implementation is proposed
  for code reuse.
- `decision-branch-collapse-lemma.md` is an unreviewed coordinator derivation.
  Its `n<=4`, `25^4`, and `M_sv<=181` claims are treated only as conditional
  inputs for falsification and sizing. They are not imported as facts.

## Shared mathematical model

For variables `z=(z_1,...,z_n)`, finite domains `D_i`, and exact Boolean
factors `f_a`, define:

```text
Phi(z) = AND_a f_a(z[scope(a)])
Q_sat  = OR_z Phi(z)
Q_bad  = OR_z (Phi(z) AND NOT FinalFollow(z))
Q_viol = OR_z (Phi(z) AND FinalViolation(z))
```

The externally observable selected pair is:

```text
follows  = Q_sat AND NOT Q_bad
violates = Q_viol
```

The current historical universal-Violation predicate uses the same relation
with a counterexample channel:

```text
H_sat      = OR_z Phi_hist(z)
H_bad_viol = OR_z [Phi_hist(z) AND NOT FinalViolation_hist(z)]
historical_universal_violation = H_sat AND NOT H_bad_viol
```

Per-rule historical masks require analogous channels at the exact protected
root/epoch coordinate. Empty historical relations remain false, not vacuously
true.

`PROVED BOUND`, conditional on a faithful factorization: these equations are
three marginalize-a-product computations over the Boolean semiring
`({false,true}, OR, AND)`. Distributivity allows legal variable elimination.
An implementation may carry an uncontracted leading query axis, but it must
not combine channels in a way that lets a witness for one channel satisfy
another. The safe reference is three independent relations with one shared
contraction schedule.

For elimination order `pi`, let `B_i` be the joint bucket scope when `z_i` is
eliminated and `S_i=B_i\{z_i}`. With mixed domains:

```text
time entries <= SUM_i PRODUCT_{v in B_i} |D_v|
stored output entries <= SUM_i PRODUCT_{v in S_i} |D_v|
peak live bytes >= bytes_per_entry * maximum live operand/output total
```

These formulas are more informative than `k^(w+1)` because HSM mixes domains
of size 2, 4, 5, 25, and up to 32. An induced-width number without its scope
domain product is not a hard envelope.

### Required HSM factor inventory

A faithful extractor must account for all of the following, even when some
become constants in a narrow solve:

1. observer/evidence/generation/repair coordinate and frame-valid cards;
2. identity Decisions, singleton Decisions, and clue Branch Decisions;
3. Guard, active Source, required Source, and Provenance gates;
4. Convention Applications, Decisions, ordered connections, prerequisites,
   witnesses, owners, progress, and Guards;
5. literal, grounded, remembered, and convention-derived restrictions;
6. physical predicates, predicate sets, formulas, and Semantic Cell atoms;
7. joint residual deck copies, all-different/cardinality, and matching;
8. action licenses, reductions, hierarchy, and terminal Follow/Violation; and
9. every supported-domain projection required by Knowledge, not only one
   existence bit.

`PROVED BOUND`: a supported edge requires
`support(v,a)=OR_{z:z_v=a} Phi(z)`. Multiplying separately computed per-card
marginals would admit combinations with no joint witness and is not equivalent.

## Conditional 25^4 bitset subcase

Assume, solely for this subsection, that independent review proves the new
branch-collapse note's complete-world correspondence, at most four
multi-valued identity variables, and no omitted variable. Encode a base-25
tuple as one bit in a dense bitset.

```text
U = 25^4 = 390,625 assignments
W = ceil(U / 32) = 12,208 uint32 words
bytes(bitset) = 48,832
U mod 32 = 1
```

`PROVED BOUND`: the final word has exactly one valid bit. Every complement must
use `(~x) & tail_mask`, where the final `tail_mask` word is `1`. An unchecked
bitwise NOT creates 31 nonexistent assignments; it can turn an empty relation
into nonempty and can falsify a universal. This is a mandatory adversarial
test, not a layout detail.

At the conditional maximum of 181 guarded queries plus one base query:

```text
word-visits/game for one full pass = 182 * 12,208 = 2,221,856
materialized bitsets/game          = 182 * 48,832 = 8,887,424 bytes
materialized bitsets at batch 8    = 71,099,392 bytes
byte-bool [8,182,25,25,25,25]      = 568,750,000 bytes
uint32 [8,8,12,208] stream chunk   = 3,125,248 bytes
```

These are storage/operation counts, not latency estimates. Streaming fixed
query chunks avoids the 182-relation peak, but all factor construction and
reads remain inside timing. Rows may be grouped only by an exact equality of
their Guard/Source/formula/restriction effect, never by a hash collision or a
similar-looking physical mask.

The exact bitset evaluator would be:

```text
base = universe & domain_masks & exact_copy_mask & all_unguarded_factors
sat = any(base)
bad = any(base & masked_not(final_follow_mask))
viol = any(base & final_violation_mask)
for guarded-query chunks of fixed size q:
    rel = base[None,:] & activated_factor_masks[query,:]
    guarded_viol |= reduce_any(rel & guarded_license_mask[query,:])
return sat & !bad & !guarded_viol, viol | guarded_viol
```

Counterexamples that invalidate this subcase include: a fifth ambiguous
identity variable; an unfused Decision that is not equality-correlated with
its card; a formula variable omitted from the tuple; a residual-copy mask that
ignores identities fixed outside the frontier; a supported-domain query whose
edge set is needed later; or any Guard consumer contradicting the proposed
downward-closure theorem.

## w01-a3-001 — Bucket elimination

Source: [arXiv v1](https://arxiv.org/pdf/1302.3572v1).

**Direct inspection.** Sections 2-3 define buckets by a variable ordering,
combine all functions in the current bucket, eliminate that variable, and
place the resulting function in the bucket of its latest remaining variable.
Figure 3 makes the dependency direction explicit. Theorem 3.2 ties time and
space to the induced width of the chosen ordering.

**Algorithm/data structure.** Ordered factor lists, one bucket per variable,
and produced separator factors. A static HSM compiler can turn this into flat
scope arrays, fixed bucket operand slots, an elimination order, and a bucket
dependency DAG for invalidation.

**Correctness invariant.** Before eliminating the next variable, the product
of retained factors equals the existential projection of the original product
over variables already eliminated. Boolean OR distributes over AND, so the
paper's algebraic recurrence applies to each HSM query channel.

**Complexity.** The source's uniform-domain bound is exponential in induced
width. For HSM the controlling bound is the mixed-domain product above. The
planner and factor construction must also be charged; width does not include
them.

**HSM mapping.** A paper variable maps to a Decision, physical identity, or
proved necessary semantic auxiliary. A factor maps to one exact restriction,
Guard/Source/provenance gate, package, predicate/formula, copy constraint, or
license/hierarchy relation. A separator is exactly the correlated state that
must survive for downstream semantics.

**Invalidation.** Any changed base factor dirties its owning bucket and every
descendant in the bucket DAG. Equal runtime shape is not equality of content.
Observer coordinate, Repair generation, and Source cut must be versioned.

**JAX/batch.** Fixed padded operand slots and a precomputed order can lower to
static gather/reduce kernels. Games with different active masks execute the
same shapes unless C5 compacts tasks. Peak batch memory multiplies live table
bytes by lane count.

**HSM counterexample.** Encoding exact deck copies as one factor over all
represented card identities makes them a clique. Bucket elimination remains
correct but loses the proposed width advantage. A count-chain decomposition
is valid only if its count state preserves every residual multiplicity and all
support queries.

**Consequence.** Retain only as a width-extraction/prototyping candidate. The
source provides no HSM width or latency certificate.

## w01-a3-002 — k-tree CSP

**Direct inspection.** Algorithm W constructs a width-bounded ordering for a
partial k-tree; the paper's theorems connect k-tree structure, consistency,
and exact CSP solution in `O(n d^(k+1))`-type work.

**Algorithm/data structure.** A tree decomposition of variable bags, local
relations per bag, and separator compatibility tables. HSM would use mixed
radix bags rather than one domain size `d`.

**Correctness invariant.** Every retained bag tuple extends to a solution in
its processed subtree, and equal separator assignments join compatible child
solutions. Running intersection is essential.

**Complexity.** With bag `B`, exact work/materialization depends on
`PRODUCT_{v in B}|D_v|`. At domain 25, one extra variable multiplies by 25;
at domain 32, by 32. A nominal width four can therefore already mean millions
of entries depending on whether width counts the eliminated variable.

**HSM mapping.** Bags must contain every HSM variable shared by physical-copy,
package, Guard, formula, and output factors. Dropping a Semantic Cell atom
from the separator because it is not a card identity can merge different
classifier outcomes.

**JAX/batch.** A certified fixed bag family maps cleanly to padded arrays and
tree scans. Different decompositions across turns would require template
selection from a precompiled finite set; host recomputation is outside C3's
timed-path rules.

**HSM counterexample.** A single current identity Decision referenced by many
historical connection packages can create a high-degree hub. Degree alone is
not width, but packages that also share ordered progress/provenance variables
can force a large common bag.

**Consequence.** The theorem gives the right conditional proof shape, not the
missing structural premise. B2 remains conceptual until every plan has a bag
certificate and maximum mixed-product bytes.

## w01-a3-003 — #SAT on incidence treewidth

Source: [arXiv v2](https://arxiv.org/pdf/cs/0610174v2).

**Direct inspection.** The paper converts an incidence decomposition to a
nice tree decomposition and stores exact tables describing clause states and
partial assignments. Theorem 1 gives `O(4^k k l N)` time for width `k`.

**Algorithm/data structure.** Nice-tree node kinds (leaf, introduce, forget,
join), assignment bits for variables in a bag, and satisfaction-state bits for
clauses in a bag.

**Correctness invariant.** Each table entry counts exactly the assignments in
the processed subtree consistent with its boundary variable assignment and
clause-state summary. Join multiplies compatible subcounts; forgetting sums.

**HSM mapping.** Incidence width may avoid turning a high-arity HSM constraint
into a primal clique, but the factor-state summary must retain more than one
clause-satisfied bit: exact copy residuals, ordered package progress, source
gates, and output distinctions may each need multi-valued state.

**Complexity and memory.** The `4^k` source bound comes from its particular
binary assignment/clause state. It cannot be transplanted to HSM. A derived
HSM table bound must multiply the actual state cardinalities in every bag.

**JAX/batch.** Nice-tree node kinds can be bucketed into a static postorder,
but joining variable-size sparse tables conflicts with JAX static allocation.
Dense padding is exact and predictable but may dominate batch memory.

**HSM counterexample.** Replace one CNF clause with an exact-copy constraint
whose summary needs residual counts for 25 identities. A single satisfied bit
cannot decide future extensions or per-edge support.

**Consequence.** Incidence decomposition belongs in the planned width probe as
an alternative certificate, not as a ready HSM algorithm.

## w01-a3-009 — generalized distributive law

**Direct inspection.** Section II defines the marginalize-a-product problem
over a commutative semiring. Section III constructs junction-tree messages.
The exactness qualification requires the junction-tree condition; the paper
does not make loopy message passing exact. Section V analyzes operation count.

**Algorithm/data structure.** Local kernels on declared domains, a junction
tree satisfying running intersection, and directed separator messages.

**Correctness invariant.** A message equals the semiring marginal of the
sender-side product onto the separator. The distributive law permits local
message composition without enumerating the global Cartesian product.

**HSM mapping.** Boolean addition is existential OR; multiplication is
constraint conjunction. `Q_sat`, `Q_bad`, and `Q_viol` are three MPF queries.
Final universal Follow is recovered by absence of the exact bad counterexample,
not by changing semiring addition to universal AND.

**HSM counterexample.** Running ordinary loopy belief propagation on a cyclic
Source/package/copy graph can double-count or miss assignments. Approximate
convergence is irrelevant to exact HSM output.

**JAX/batch.** A static junction-tree schedule maps to fixed arrays and scans.
Three channels can share topology; they cannot share values past a channel-
specific output factor unless the compiler proves the bucket is upstream of
that factor.

**Bitset subcase.** Packed conjunction and existential nonempty reduction are
Boolean-semiring operations. Numeric `einsum` is not automatically the Boolean
semiring, and an integer count encoding needs a no-overflow proof.

**Consequence.** This is the algebraic correctness foundation for C3, but its
exactness premise reinforces the need for an explicit legal decomposition.

## w01-a3-013 — FAQ/InsideOut

Source: [arXiv v7](https://arxiv.org/pdf/1504.04044v7).

**Direct inspection.** The source defines Functional Aggregate Queries,
InsideOut elimination, semantically equivalent variable orderings, and
fractional FAQ width. Its algorithm combines factors involving a variable,
aggregates that variable, and emits a new factor.

**Algorithm/data structure.** Factor scopes, an aggregate operator per
variable, a legal elimination order, and join/projection subqueries accelerated
by worst-case-optimal join methods.

**Correctness invariant.** Reordering is allowed only when the new expression
is semantically equivalent under the source's aggregate-commutation rules.
For HSM, all existentially eliminated variables share OR, while the three
terminal channels remain uneliminated labels.

**Complexity.** Fractional FAQ width can improve bounds for sparse relations,
but a dense 25-valued factor still has its full tuple count. Static sparse HSM
relations need a fixed-capacity representation and a proved overflow path.

**HSM mapping.** Relation joins are conjunctions of observer evidence,
Sources, packages, physical constraints, and licenses. Projection is exact
existential elimination. The three outputs are aggregate queries over the same
joined relation.

**HSM counterexample.** If universal Follow is represented as an AND aggregate
interleaved with existential witness OR, an illegal reorder can swap quantifier
meaning. Use the counterexample channel `exists Phi & !Follow` instead.

**JAX/batch.** Host worst-case-optimal join structures usually allocate
data-dependently. A JAX prototype must use fixed tuple arenas or dense bitsets
and include overflow in the hard path.

**Conditional 25^4 relevance.** A complete-assignment bitset is a materialized
four-way relation. InsideOut contributes little when all four axes are already
flattened, but its legality discipline applies if factors are contracted before
materialization or 181 guarded queries share projected prefixes.

**Consequence.** Retain the legality and sparse-width analysis; no HSM sparse
executor or hard bound exists yet.

## w01-a3-014 — DPMC project-join trees

Source: [arXiv v1](https://arxiv.org/pdf/2008.08748v1).

**Direct inspection.** DPMC separates planning a project-join tree from exact
execution in its Algorithms 1--2, gives project/join recurrences and correctness
results in Theorems 1--2, and compares ADD and dense tensor executors. The
conclusion reports dense tensors losing to sparse ADDs on its single-CPU
experiments; this is not a device theorem. The text's reference to “Algorithm 3
of [48]” is not a third DPMC algorithm.

**Algorithm/data structure.** A rooted project-join tree assigns clauses to
leaves and variables to internal projection nodes. The executor multiplies
child valuations then projects assigned variables.

**Correctness invariant.** Every clause is included exactly once and every
variable is projected only after all clauses containing it lie below that
node. The root valuation is the exact model count.

**HSM mapping.** Leaves are exact HSM factors; an internal node is a bucket.
The root can carry Boolean `sat/bad/viol` channels. The legality rule becomes:
no Decision, card, semantic atom, or Source-dependent auxiliary may be
eliminated before every factor that observes it has joined.

**Complexity/memory.** Project-join width controls intermediate scope, but the
actual HSM cost is mixed-domain. Dense versus sparse representation is an
orthogonal choice; neither changes the exact induced separator.

**JAX/batch.** Plan offline, serialize a finite static tree, bucket internal
nodes by kernel shape, and run fixed loops. Dynamic tree planning is forbidden
on the timed path. Dense tables vectorize but multiply memory; static sparse
arenas risk overflow/divergence.

**HSM counterexample.** A Repair can change a leaf and all ancestor values even
when scopes are unchanged. Reusing an ancestor by shape or path identity alone
is stale.

**Conditional 181-query relevance.** Attach each guarded terminal predicate
near its lowest legal node. Common ancestors below that attachment can be
shared; materializing all 181 root relations is unnecessary. The grouping and
sharing DAG must be derived exactly from factor identity.

**Consequence.** Best concrete architecture source for an offline planner plus
static executor, still conceptual without HSM extraction/prototype.

## w01-a3-015 — contraction complexity and line-graph treewidth

Source: [arXiv v7](https://arxiv.org/pdf/quant-ph/0511069v7).

**Direct inspection.** Theorems 4.5-4.6 relate contraction complexity to
treewidth of the line graph within stated bounds. Section 5 uses expanders to
show tensor networks with unfavorable contraction complexity.

**Algorithm/data structure.** A tensor-network graph, pairwise contraction
sequence, and intermediate tensors indexed by the open edges of contracted
subsets.

**Correctness invariant.** Pairwise exact contraction sums every internal
index while preserving all boundary indices, so the intermediate represents
the contracted subnetwork exactly.

**Complexity.** Maximum intermediate rank is structural. For nonuniform HSM
indices, bytes/work scale with the product of their dimensions, so rank is only
a coarse proxy. A rank-six all-identity intermediate has `25^6` entries.

**HSM mapping.** Tensor vertices are exact factors; shared indices are HSM
variables; open edges are separator state. A contraction path is an elimination
order in line-graph form.

**HSM counterexample.** Many small-arity factors do not imply cheap
contraction. An expander-like incidence pattern among connection/package and
identity variables can force large boundaries even when each factor is tiny.

**JAX/batch.** Fixed pairwise contractions are stageable, but an intermediate
too large for one game becomes worse under vmap. Batch throughput cannot rescue
an over-memory or over-one-second single lane.

**Consequence.** The factor-scope prototype must report primal, incidence, and
line-graph/contraction widths, plus mixed-domain products; factor arity alone
is an invalid screening metric.

## w01-a3-016 — tensor time, space, and parallel parameters

Source: [publisher PDF](https://drops.dagstuhl.de/storage/00lipics/lipics-vol135-tqc2019/LIPIcs.TQC.2019.10/LIPIcs.TQC.2019.10.pdf).
The PDF footer says CC-BY; the owning DROPS record specifies CC-BY-3.0.

**Direct inspection.** The paper distinguishes contraction-tree width-like
parameters, maximum storage, total contraction work, and tree height/parallel
execution. Its theorems make these related but nonidentical resources explicit.

**Algorithm/data structure.** A rooted contraction tree over tensors; each
internal node contracts its children and exposes boundary indices.

**Correctness invariant.** Each tree node equals the exact contraction of its
leaf subtree, with precisely its boundary indices uncontracted.

**Complexity/memory.** Parallel depth does not remove total work or maximum
intermediate storage. Slicing a boundary can lower memory but creates multiple
subcontractions. A qualifying HSM analysis needs all three measures.

**HSM mapping.** Leaves are plan factors. Tree height informs intra-game
parallel rounds; boundary domain products define bytes. Multiple games add an
outer batch dimension and compete for the same device memory.

**HSM counterexample.** A balanced contraction tree can have small height but
one enormous root child. Reporting depth alone would make it look suitable
while it cannot fit a production-relevant batch.

**Conditional bitset case.** Flattening `25^4` into 12,208 words fixes relation
storage, but constructing each factor mask can itself be a contraction or
gather. The full plan-to-mask conversion is part of the path and must be timed.

**Consequence.** Any prototype benchmark must report peak live operands plus
outputs, not only final bitset bytes or arithmetic count.

## w01-a3-019 — tensor WMC through graph decompositions

Source: [arXiv v2](https://arxiv.org/pdf/1908.04381v2).

**Direct inspection.** The source maps weighted clauses/variables into tensors,
defines contraction trees and maximum rank, gives an exact contraction
algorithm, and derives trees from graph decompositions.

**Algorithm/data structure.** Clause tensors, variable/equality structure,
and a contraction tree. For HSM, COPY-style equality can connect a Decision
index to a physical-card index without assuming they may be silently fused.

**Correctness invariant.** Every complete assignment contributes exactly the
product of its local weights; summing all internal indices gives the weighted
model count. Under Boolean OR/AND, the analogous result is existence.

**Complexity.** The maximum-rank and decomposition bounds remain exponential
in structural width. Planner quality is part of the method; empirical good
orders do not prove a maximum.

**HSM mapping.** Clause tensors become arbitrary Boolean factors. Equality/
COPY tensors preserve correlations among repeated uses of the same HSM choice.
Terminal license tensors select bad-Follow or Violation worlds.

**HSM counterexample.** Replacing multiple occurrences of one identity with
independent axes and multiplying their marginals creates impossible mixed
assignments. They must share one index or an exact equality factor.

**JAX/batch.** Dense tensor contractions can be precompiled if every index
extent and path is fixed. Using floating WMC arithmetic for Boolean existence
would add rounding risk; packed logical kernels or proved-width integer counts
are preferable.

**Consequence.** Retain the exact mapping pattern, but independently derive
all HSM tensors and never copy the source implementation.

## w01-a3-020 — exact counting with COPY tensors

Source: [arXiv v2](https://arxiv.org/pdf/1805.00475v2).

**Direct inspection.** Section 2.1 constructs COPY and logical tensors and
shows exact SAT/counting as complete network contraction. Later sections study
contraction strategy and performance.

**Algorithm/data structure.** One tensor per local logical relation, COPY
tensors for a variable's repeated appearances, and a contraction path.

**Correctness invariant.** COPY tensors force all occurrences to the same
value, so each satisfying complete assignment contributes exactly once.

**HSM mapping.** A COPY tensor can relate a stable-card identity Decision,
physical assignment, predicate reference, and package reference. Clause tensors
generalize to Decision/Guard/Source/formula relations.

**HSM counterexample.** Dropping COPY/equality because two axes have identical
domain masks admits assignments in which the same Stable Card has two
identities. Conversely, reusing one axis across observer coordinates can leak
private identity information.

**Arithmetic caveat.** Exact integer model counts can exceed fixed dtype even
when only nonemptiness is needed. Boolean OR/AND or bitsets avoid count
overflow. Ordinary floating contraction cannot establish exact HSM output.

**Conditional bitset case.** Base-25 encoding gives one axis per outer-hand
card, and exact-copy masks remove tuples exceeding residual deck copies. The
tuple encoding must be observer-coordinate specific and generation-versioned.

**Consequence.** Strong evidence for bitset equality/correlation tests; it does
not validate the unreviewed four-variable reduction.

## w01-a3-043 — pinned JAX 0.4.33 source

**Direct inspection.** At immutable commit
`80e1c94de63e7f89667cdf35f38d8fe298e97a50`, `loops.py` contains scan,
while-loop, and associative-scan tracing/shape logic; `scatter.py` contains
segment-sum construction; bitwise and logical reductions are defined in the
corresponding lax/reduction modules. The repository pins JAX/jaxlib 0.4.33.
The inspected `loops.py` ranges are 114--301, 1149--1248, 2012--2124, and
2179--2280; the last range contains the `associative_scan` definition.

**System invariant.** Loop-carried values have fixed abstract shapes/dtypes.
The staged primitive owns runtime iteration; Python cannot manage an HSM queue
or the 181-query stream after tracing.

**C5 data structure.** Static arrays for values, reason identities, versions,
two frontier buffers, membership bits, head/count or compaction flags, and
overflow status. Watcher CSR/ELL topology is compile-time fixed.

**C3 bitsets.** `uint32[B,q,12208]` arrays and bitwise logical primitives are a
plausible exact representation. Numeric `dot_general/einsum` does not by source
inspection establish OR/AND semantics, so the reference kernel should use
bitwise AND/OR plus exact reductions.

**Bounded control.** `lax.while_loop` can stop at quiescence with a static carry,
but qualification still needs a finite `R_max`. `scan` is suitable for a
fixed 181-query maximum and fixed stream chunks. Neither primitive supplies the
semantic bound.

**Batch behavior.** `vmap` provides lane isolation. A flattened global task
array can improve utilization, but task keys must include lane and exact
priority. No event may read another lane's state.

**Counterexamples.** Changing a static queue capacity by turn causes another
compilation. Using segment sum as wordwise OR can corrupt overlapping bit
positions through carries. Omitting final-word masking admits 31 fake worlds.

**Consequence.** JAX transformability is plausible for both prototypes;
performance, queue bounds, and complete semantics remain unmeasured.

## w01-a3-045 — prefix sums, compaction, and split

Source: Blelloch's author-hosted [1993 book-chapter
version](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf), printed pp. 35--60.

**Direct inspection.** Sections 1.2-1.3 derive parallel scan and show
applications to allocation, compaction, and split. Theorem 1.1 gives a PRAM
time bound of the form `O(n/p + log p)` for suitable processor counts.

**Algorithm/data structure.** A static flag vector, associative prefix scan,
and scatter positions. Stable split/compaction retains input order within
classes when positions are constructed accordingly.

**Correctness invariant.** Each active item receives a unique output position
equal to the number of preceding active items. Every active item is emitted
once and no inactive item is emitted.

**HSM mapping.** Items are `(lane, task_kind, rule_id, priority)` watcher tasks
or guarded-query IDs. Flags arise from dirty facts or valid query rows. Stable
compaction preserves the declared deterministic order before bucketing.

**Complexity.** Scan has linear work and logarithmic parallel depth in the
source model. The full static padded input is still read. For small HSM caps,
scan/sort overhead can exceed simply executing padded tasks; only a prototype
can choose.

**Segmented OR.** A segmented scan can carry `(head_flag, value)` with a proved
associative reset operator. For Boolean query flags, segment sum followed by
`>0` is safe; for packed uint32 masks, integer sum is not bitwise OR.

**HSM counterexample.** Compacting tasks by kernel kind before semantic
priority can reorder two nonconfluent updates. Stable compaction is necessary
but not sufficient; the key/order must reproduce protected semantics.

**Consequence.** Retain as the task-compaction primitive, contingent on an
exact watcher census and scheduling proof.

## w01-a3-046 — scalable GPU graph traversal

**Direct inspection.** Sections 3.1-3.3 use prefix sums to allocate expansion
frontiers, compact output, and suppress duplicates. Section 4 argues linear
`O(|V|+|E|)` BFS work under its visited semantics and evaluates load balance.

**Algorithm/data structure.** CSR graph, frontier arrays, per-item expansion
counts, scan-derived scatter offsets, visited/duplicate flags, and next
frontier.

**Correctness invariant.** Every newly discovered vertex is placed in a later
frontier; visited suppression makes repeat discovery irrelevant for BFS.

**HSM mapping.** Facts/semantic records are vertices, watcher dependencies are
edges, and changed facts form a frontier. Expansion finds consumer rules;
duplicate suppression can coalesce a rule only if that rule rereads its entire
current input state.

**Assumption failure.** HSM Source/Mistaken state can retract. A previously
processed rule may need another evaluation after a support disappears, and
two alternative derivations are not a single BFS visited bit. Bare visited
suppression is unsound.

**Exact repair.** Store derivation/reason identity or a complete support
formula, plus versions. On a change, enqueue consumers again in the prescribed
epoch/priority. Coalescing multiple input changes is safe only at a boundary
where recomputation from complete inputs matches the source schedule.

**Complexity.** The paper's linear BFS bound does not transfer. For HSM define
`U_f` as the maximum committed version changes of fact `f`; watcher expansions
are bounded by `SUM_f U_f*outdegree(f)` only after finite `U_f` is proved.

**JAX/batch.** Prefix-sum expansion is compatible with fixed padded arrays.
CUDA speed numbers are neither JAX nor HSM evidence. A global frontier needs a
lane key and exact memory accounting.

**Counterexample.** Fact `x` has supports `a` and `b`; `a` retracts while `b`
remains, then `b` retracts. A visited bit suppressing the second event leaves
`x` true. A support count also fails if two rows share a correlated proof that
must retract together.

**Consequence.** Retain the frontier layout, reject BFS's monotone visited
semantics, and require a source-derived version-change bound.

## Cross-source candidate synthesis

### B2/C3 candidate: certified static project-join executor

`HYPOTHESIS`: compile each supported plan topology into exact factors, extract
primal/incidence/line graphs, choose a project-join/contraction order offline,
and emit a mixed-domain width/bytes certificate. Execute three Boolean channels
with fixed packed or dense kernels; retain only buckets whose complete
observer/repair/Source versions match.

Required promotion conditions:

1. a bidirectional assignment-to-world proof for every factor family;
2. exact supported-domain recovery, not just selected output existence;
3. real and adversarial maximum-capacity factor-scope extraction;
4. a hard maximum mixed-domain bucket product and peak live bytes;
5. a complete dirty-descendant invalidation proof;
6. static paths/templates for every runtime topology;
7. differential/exhaustive prototype evidence; and
8. warmed complete-path and batched latency below the user's gates.

Until then its verdict is `CONCEPTUAL`.

### C5 candidate: deterministic double-buffer watcher scheduler

`HYPOTHESIS`: compile complete reverse dependencies. In each semantic phase,
dirty facts mark consumer rules in a next-frontier bitset. A fixed priority
schedule processes each marked rule once, recomputes its exact output from all
current inputs, records reason identity/version changes, then advances the
frontier. A separate phase/schedule preserves chronological and fixed-point
semantics; games remain lane-isolated.

```text
state = values, exact_reasons, versions, frontier, next_frontier, overflow
for phase in static semantic phases:
    while any(frontier) and round < R_max:
        tasks = stable_compact(frontier, phase_priority)
        proposals = evaluate_bucketed_rule_kernels(tasks, full_state)
        state, changed = deterministic_commit(proposals)
        next_frontier = reverse_watchers(changed)
        frontier, next_frontier = next_frontier, empty
if overflow or round == R_max before quiescence:
    execute proved bounded exact dense schedule
```

This is exact only if the protected semantics are confluent at the coalescing
boundary or the priority/phase schedule reproduces them. Queue capacity can be
`N_rules` per lane when one membership bit coalesces a consumer that always
rereads full inputs; otherwise it must cover distinct semantic event payloads.
Neither `N_rules`, watcher edges, `R_max`, nor event multiplicity has yet been
derived from the HSM source. Its verdict is therefore `CONCEPTUAL`.

### Guarded-query streaming sublens

Conditionally on the unreviewed 25^4 relation reduction, C5 can schedule at
most 181 independent guarded checks in fixed chunks. Three alternatives need
prototype comparison:

1. `vmap` over games and padded `scan` over 181 query slots;
2. stable global compaction of valid `(lane,query)` tasks, bucketed by factor
   shape, with lane-segmented Boolean result reduction; and
3. per-game grouping by exact shared Guard/Source/formula factor identity.

The adversarial batch has one lane with 181 expensive queries and all other
lanes with none; report whole-batch makespan. Another has 181 distinct factor
shapes so bucketing gives no sharing. The baseline must include plan-to-bitset
construction, all word passes, synchronization, and memory—not merely a final
`reduce_any`.

## Deep-source verdict summary

| IDs | Direct consequence |
| --- | --- |
| 001, 002, 003, 013 | Exact elimination is conditionally sound; a structural certificate and actual domain products are mandatory. |
| 009, 014, 019, 020 | Boolean-semiring/project-join/tensor spelling can preserve exact worlds, but only with faithful factors and equality correlations. |
| 015, 016 | Width/rank, peak live memory, total work, and parallel depth are distinct hard-envelope dimensions. |
| 043 | Static JAX control and packed logic are transformable in principle; bounds and latency remain unproved. |
| 045, 046 | Scan-based compaction is useful, but monotone visited semantics does not transfer to HSM retraction. |

No deep source establishes a sub-second complete HSM path, a universal HSM
width bound, or correctness of the new branch-collapse lemma. No candidate is
`VIABLE` without a runnable prototype.
