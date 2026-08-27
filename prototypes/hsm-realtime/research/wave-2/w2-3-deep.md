# W2-3 deep analyses: frontier DP, exact assignment support, and separator joins

Access date: 2026-08-26. Owner: W2-3. Formulations: B4, B5, and C7.
Families: F15 small-frontier/subset DP, F16 flow/b-matching/all-different/GCC,
and F17 meet-in-the-middle/subset transforms/exact separator joins. The
machine-readable records are in [`w2-3-ledger.jsonl`](w2-3-ledger.jsonl).

Evidence labels are `SOURCE FACT`, `PROVED BOUND`, `INFERENCE`, and
`HYPOTHESIS`. None of the external results is a measured HSM result. No
prototype or benchmark was run in this research task.

## Shared HSM boundary and reviewed reductions

Every proposed state below remains subordinate to the common packet. It must
preserve observer/evidence/generation coordinates, Stable Card identity,
FALSE/TRUE/UNKNOWN Applications, correlated Connection routes, Source
activation and dependency retraction, Mistaken Action's ever-disabled history
and final snapshot, convention priority/reduction, Decisions and Guards,
Semantic Cells, exact physical witnesses/copy limits, deterministic behavior,
and unresolved D01--D20 authority and fixed-capacity behavior.

The hard five-player capacities used here include `H=72`, `C=50`, `I=25`,
`D_cap=1,058`, `G_cap=112`, `IR_cap=77,098`, `Z_cap=1,825`, `L_cap=19,862`,
`S_cap=72`, `V_cap=3,600`, `PS_cap=3,360`, and `Phi_cap=400`. The current loose
solver risk remains the product `J_D * Q_max * N_W * (W_card + C^4)` within
many historical and selected queries; accelerating one physical kernel does
not remove the outer factors.

Two independently reviewed source traces narrow the current emitted fragment:

- [`frontier-cardinality-proof-review.md`](../../evidence/reviews/frontier-cardinality-proof-review.md)
  accepts the current-source bound of at most eight nonsingleton physical cards
  in non-ONTIC chronological frames and four in ONTIC action frames, and finds
  that current emitted physical Cardinality rows are the standard singleton-
  identity copy ceilings. This is not an intended-schema theorem.
- [`decision-source-collapse-review.md`](../../evidence/reviews/decision-source-collapse-review.md)
  accepts the all-false clue-branch reduction, and the subsequently reviewed
  [`all-false-decision-quotient-lemma.md`](../../evidence/current/all-false-decision-quotient-lemma.md)
  removes the non-BRANCH Decision axis for the capacity-fit current-emitted
  fragment.
  All selected/historical Action Licenses are currently emitted with
  `decision_id=guard_id=-1`, including Save-response, so `M_sv_guarded=0`.
  The surviving exact relation is over complete physical assignment `x`; this
  is Decision-consumer dormancy, not Identity/physical variable fusion.

`SOURCE FACT`: those reviews establish current-writer facts, not tractability,
full intended convention authority, a runnable differential, or latency.
Every overflow, future/general Cardinality row, authority difference, or
unproved correlation needs an exact bounded route; a `row_family_ok=false`
flag followed by the current catastrophic solver is not a qualifying fallback.

## Common candidate kernel P1: forward/backward frontier subset support

Conditional on the reviewed current emitted physical-row family, compact the
`n<=8` nonsingleton cards. Singleton cards consume fixed copies. For identity
`q`, let `A[q]` be the frontier-card bitmask whose domains contain `q`, and let
`r[q]` be its remaining multiplicity. Define:

```text
valid(q,T) := (T subseteq A[q]) and popcount(T) <= r[q]

F[0,0] = true
F[q+1,U union T] |= F[q,U]
  for T subseteq (ALL xor U) with valid(q,T)

B[I,0] = true
B[q,S union T] |= B[q+1,S]
  for T subseteq (ALL xor S) with valid(q,T)

sat := F[I,ALL]
support[c,q] := OR over U,T:
  F[q,U] and valid(q,T) and c in T and
  B[q+1, ALL xor (U union T)]
```

`PROVED BOUND`: for each identity, summing the submasks of every uncovered set
gives `sum_U 2^(n-|U|)=3^n`. Construction and support extraction take
`O(I*n*3^n)` scalar Boolean work (or `O(I*3^n)` with word-mask accumulation)
and `O(I*2^n)` Boolean state. The base transition counts are
`25*3^8=164,025` and `25*3^4=2,025`; they are not wall-clock measurements.

`PROVED BOUND`: DP paths biject with identity assignments satisfying domains
and residual upper capacities. A path's chosen sets are disjoint and cover
`ALL`, so every card receives exactly one identity; `valid` enforces its domain
and multiplicity. Conversely, group any valid assignment by identity to obtain
one path. Each identity assignment lifts to injective physical copy slots by
arbitrarily numbering at most `r[q]` indistinguishable remaining copies, and
every slot assignment projects back. The forward/backward condition marks an
edge iff it lies on a complete path. Thus P1 exactly matches physical
feasibility and per-edge support only under the reviewed row-family premise.

A static JAX layout can use `[25,256]` forward/backward Boolean arrays,
`[25,256] valid_subset`, fixed subset indices, and `lax.scan` across identities.
For batched games, pad every lane to `n_max=8`; an explicit frontier-valid mask
prevents padded bits from entering `ALL`. All compaction, residual calculation,
overflow checks, and synchronization remain timed. Dense precomputed transition
arrays trade regular work for memory; a fixed 3^8 transition list per identity
is predictable. History length enters only through construction of the current
domains/residuals, not P1's kernel once the frame is present.

The counterexample boundary is sharp: a lower-bounded row, a row whose identity
mask contains several identities, a row over a proper member subset, or any
semantic predicate coupling two cards is not represented by `r[q]`. Projecting
such a factor into unary domains accepts assignments that violate the factor.
P1 also cannot Cartesian-product its supported masks: two edges may each have a
witness but no joint witness. It is a physical-base kernel and does not compile
classifier coverage, accepted-history IR, or incremental invalidation.

## D1. Partitioning into Sets of Bounded Cardinality (B4)

Source: [`w02-a3-007`](https://www.cs.helsinki.fi/u/mkhkoivi/publications/iwpec-2009.pdf),
Section 2, Lemmas 1--2, equations (2)--(4), and Theorems 1--2, printed pages
1--4. The opened paper states no reuse licence.

### Recovered algorithm and invariant

`SOURCE FACT`: Koivisto studies exact partitions of an `n`-element universe
into members of an explicitly supplied family whose members have bounded
cardinality. The relevant-set construction orders blocks through a canonical
representative, avoiding the factorial duplication caused by enumerating the
same unlabeled partition in many orders.

The transferable invariant is:

```text
the processed blocks are pairwise disjoint, their union is exactly the covered
mask, and the canonical least uncovered representative fixes one unique
construction order for every unordered partition.
```

The paper's main bound depends on family size and the constant block limit; it
does not claim polynomial time for arbitrary partitioning.

### Bidirectional HSM mapping

- Universe elements map to compact nonsingleton Stable Cards.
- A permitted block maps to cards that may all take one physical identity
  without exceeding its residual multiplicity.
- Covered mask maps back to cards already assigned exactly once.
- Canonical representative maps to the least unassigned frontier index.
- A complete partition maps to one physical identity assignment only after
  identity labels are restored; the paper's blocks are otherwise unlabeled.

The reverse map requires one family per identity because HSM domains and
residual capacities differ. P1's scan over identities is therefore closer than
the paper's unordered `k`-block counter.

### Bound, JAX, batch, and failure construction

For HSM P1, canonical card-first branching has at most
`prod_c |domain[c]| <= 25^8`, while the identity-layer subset recurrence has the
tighter structural ceiling `O(I3^n)` for singleton copy ceilings. Canonical
pivoting is exact search ordering, not pruning.

Static `least_uncovered[mask]` and permitted-block tables fit `[256]` and
`[25,256]`. A fixed masked loop avoids recursion and batches regularly, though
lanes with small actual frontiers still pay the padded envelope.

Counterexample to literal transfer: identities `r1` and `r2` each accept cards
`{a,b}`, but `r1` has capacity two and `r2` capacity one. Treating `{a,b}` as an
unlabeled valid family block loses which residual it consumes and can combine
two blocks under the wrong capacities.

Consequence: the canonical-order idea supports P1, but the paper does not prove
the HSM row-family premise or whole-path speed. `CONCEPTUAL` component only.

## D2. Fourier Meets Moebius: Fast Subset Convolution (B4)

Source: [`w02-a3-008`](https://www.cs.helsinki.fi/u/mkhkoivi/publications/stoc-2007.pdf),
Section 2, equations (3)--(14), and Theorem 1, printed pages 3--5. The paper
contains an ACM personal/classroom-use notice.

### Recovered algorithm and proof idea

`SOURCE FACT`: subset convolution is
`(f*g)(S)=sum_{T subseteq S} f(T)g(S\T)`. Ranked Moebius transforms separate
terms by cardinality, multiply transformed ranks, and invert; the unwanted
overlap terms cancel. This computes all subset convolutions in
`O(n^2 2^n)` ring operations rather than the direct `O(3^n)`.

Correctness relies on additive inverses during inversion. Ordinary Boolean OR
and AND form a semiring, not a ring. Replacing integer addition by OR destroys
the cancellation proof.

### HSM mapping and exactness obstruction

One convolution layer could map `f(T)` to feasibility of assigning card subset
`T` among the first identity group and `g(S\T)` to feasibility among the next
group. The union/disjointness operation maps exactly. However, P1 needs only
`n<=8`, so `3^8=6,561` subset-pair shapes per identity is already small, while
ranked transforms introduce rank axes, signed arithmetic, and support recovery.

If integer counts are used, nonzero final count establishes existence, and
forcing edge `(c,q)` could be counted separately. But counts can grow at least
as the number of labeled assignments (`25^8` before capacities); a fixed JAX
integer width needs a no-overflow proof. Modular arithmetic is unsound for
existence because a positive count may be zero modulo the modulus.

### Complexity, layout, and counterexample

The source bound is `O(n^2 2^n)` ring operations per convolution, but an
identity scan still performs multiple convolutions and support extraction may
multiply work. Dense `[n+1,2^n]` rank tables are static and vmap-friendly;
signed wide-integer or multi-modulus reconstruction is not natively cheap on
typical JAX accelerators and must be timed end to end.

Counterexample: exactly two HSM physical assignments survive, and a transform
implementation works modulo two. Its final count is zero and it reports
unsatisfiable. Booleanizing the inversion instead can retain overlap terms and
report a non-partition as feasible.

Consequence: mathematically exact ring transforms are valid with proved exact
arithmetic, but are unnecessarily risky at `n<=8`. Retain direct P1; screen out
fast convolution as its primary implementation pending evidence of a larger
proved frontier.

## D3. Set Partitioning via Inclusion-Exclusion (B4)

Source: [`w02-a3-009`](https://doi.org/10.1137/070683933), Sections 2.1--2.3,
Lemma 2, and the set-partition algorithm, printed pages 4--8. SIAM copyright is
stated in the opened paper.

### Recovered algorithm and proof idea

`SOURCE FACT`: inclusion-exclusion assigns alternating signs to violations so
that uncovered/overlapping constructions cancel, while a fast zeta transform
computes every subset sum in `O(n2^n)` additions. Lemma 2 derives the standard
Yates recurrence over subset bits and tracks integer bit width.

The exact invariant is algebraic: the signed contribution of every invalid
object is zero, and every valid partition contributes the intended count. This
is not local consistency or heuristic pruning.

### HSM mapping, bounds, and incompatibilities

Allowed family members could be identity buckets. Inclusion-exclusion could
count complete assignments, but heterogeneous labeled identities, capacities,
per-card support, and arbitrary active Cardinality rows change the polynomial
whose coefficient is sought. The source does not justify collapsing those
dimensions.

At `n=8`, direct P1's 164,025 identity/submask transitions are a hard operation
count. An inclusion-exclusion implementation may use fewer asymptotic subset
operations but signed counts, several transform passes, and separate edge-
support extractions. It has no established JAX latency advantage.

Counterexample: one malformed active HSM row says exactly one of `{a,b}` has
rank-5 (a multi-identity mask). The standard identity-copy polynomial counts
assignments satisfying copy ceilings but has no term for that overlapping row;
inclusion-exclusion over uncovered cards cannot repair the omitted predicate.

Consequence: use the paper as an exhaustive reduced-instance oracle option and
as proof that transforms require exact algebra. It does not supersede P1 or
generalize the current row-family premise. `CONCEPTUAL` support only.

## Common candidate kernel P2: capacitated assignment flow

For `n` current physical frontier cards, create source `s`, card vertices,
identity vertices, and sink `t`:

```text
s -> card c             capacity 1
card c -> identity q    capacity 1 iff q in domain[c]
identity q -> t         capacity r[q]
```

`PROVED BOUND`: an integral flow of value `n` bijects with a P1 identity
assignment. Every saturated card chooses exactly one outgoing integral arc;
identity sink capacities enforce copy ceilings. Conversely, a valid assignment
induces that flow. Integrality follows from integer network capacities.

At the current non-ONTIC maximum, `V<=8+25+2=35` and forward arcs
`E<=8+8*25+25=233`; at the uncompressed `C=50` ceiling, `V<=77` and
`E<=1,325`. At most `n` augmentations, each bounded by a full graph traversal,
give simple recomputation `O(n(V+E))`; support SCC/reachability is another
`O(V+E)` after a feasible circulation construction. These are derived scalar
graph bounds, not JAX timings.

For support, close a saturating flow into a feasible circulation with `t->s`.
An unused assignment arc can carry one unit in another integral circulation iff
it lies on a directed residual cycle; a used arc is already supported. SCCs
therefore classify cycle-supported arcs. The closed residual graph also captures
spare capacity through residual identity/sink arcs. Slot expansion to at most
50 copy vertices provides a simple differential proof if the capacitated SCC
implementation is in doubt.

A fixed JAX representation can store forward/reverse edge arrays at audited
maxima, fixed-width queues, and bounded passes. A deterministic Bellman-style
reachability/SCC closure is more SIMD-regular than recursive DFS. Every lane
runs the fixed maximum or masked iterations; compaction, repairs, copies/trails,
and synchronization stay timed. Retaining a flow across turns or Decision
siblings is sound only with generation/observer/evidence/domain/row version
keys and exact restoration.

P2 is polynomial for the physical singleton-copy kernel but does not compile
classifier coverage, accepted-history IR, Source/Mistaken updates, or the
complete selected-action path. The reviewed physical-only quotient removes the
Decision axis; P2 does not implement that quotient's surrounding factor
compiler.

## D4. Regin's all-different filtering algorithm (B5)

Source: [`w02-a3-016`](https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf),
Theorem 1 and Algorithms 1--2, printed pages 2--6. AAAI copyright is stated.

### Recovered theorem and algorithm

`SOURCE FACT`: for one all-different constraint, generalized arc consistency is
equivalent to every variable-value edge belonging to a matching that covers
all variables. The algorithm finds one covering matching, or proves none;
alternating paths and strongly connected residual components then remove
exactly edges in no covering matching.

This is exact support for one global constraint: a retained edge has a complete
tuple satisfying that constraint, not merely a local neighbor.

### Bidirectional HSM mapping

- Variables map to frontier cards.
- Values map to physical copy slots in the direct unit-capacity version.
- Domain edges map to card-copy compatibility.
- Covering matchings map to complete physical witnesses.
- Allowed edges map back through copy-slot identity to supported identities.

Copy slots of the same identity are semantically interchangeable only for the
standard copy rows. Identity-level support is OR over the corresponding slot
edges. The identity-compressed P2 requires the GCC/flow generalization in D5.

### Bound, JAX, and counterexample

Slot expansion has at most 50 card and 50 copy vertices and at most 2,500
compatibility edges. A fixed matching plus transitive/SCC closure has a
polynomial hard ceiling, but the paper's host DFS implementation is not a JAX
layout. Dense Boolean reachability over at most 102 vertices is static but may
perform much more regular work than P1/P2 at `n<=8`.

Counterexample to promoting GAC to full HSM: cards `a,b` each retain rank-1-red
and rank-2-red edges under deck copies. A correlated Connection route requires
their ranks to be ordered. Every physical edge may belong to a matching, while
some edge has no joint semantic witness once the route factor is applied.

Consequence: the theorem is an exact oracle for the physical global constraint,
not the selected-action relation. It supports P2 and reduced differential tests.

## D5. Regin's GCC flow algorithm (B5)

Source: [`w02-a3-017`](https://cdn.aaai.org/AAAI/1996/AAAI96-031.pdf),
Definition 1, Flow Integrality Theorem 1, Definition 2, Proposition 2,
Corollary 1, Theorem 4, and Corollaries 2--4, printed pages 3--7. AAAI
copyright is stated.

### Recovered theorem and invariant

`SOURCE FACT`: Regin constructs a value network with integer lower/upper
occurrence bounds. A tuple satisfying the GCC maps to an integral feasible
flow saturating every variable; the reverse mapping reads one selected value
arc per variable. Residual graph analysis identifies values that participate in
some feasible flow.

For current HSM copy rows, lower bounds are zero and upper bounds are `r[q]`.
P2 is the same network with orientation reversed. Flow direction does not
change the assignment/flow bijection.

### Exact scope and complexity

`PROVED BOUND`: P2 feasibility plus support is polynomial in the explicit
network, and for `n<=8` the simple ceiling is `O(n(V+E)+V*E)` if static
reachability is implemented by at most `V` relaxation rounds. A proper SCC
kernel gives `O(n(V+E)+V+E)` scalar graph work. The looser closure is easier to
lower but must be benchmarked.

The theorem handles one GCC whose values have occurrence intervals. It does not
turn multiple overlapping constraints into one network. Quimper et al.'s
extended-GCC hardness evidence in ledger row 020 reinforces that scope limit.

### HSM/JAX mapping and counterexample

The retained flow state must be owned by the exact frame and branch. Deleting a
used edge requires repair; adding an edge can expand support despite leaving the
witness unchanged. Source retraction and Repair can widen domains, so a
deletion-only residue is unsound.

Counterexample: a current-compatible standard flow accepts `a=red1,b=blue1`.
An active generalized row over members `{a,b}` and identity mask `rank1` has
maximum zero. This is an overlapping subset/mask constraint, not an identity
sink capacity; P2 accepts a forbidden assignment.

Consequence: P2 exactly handles the reviewed current emitted physical row
family and supplies a general lower/upper GCC route, but not arbitrary schema
rows. It is `CONCEPTUAL`, not a complete HSM candidate.

## D6. Tassa's all-allowed-edges algorithm (B5)

Source: [`w02-a3-019`](https://arxiv.org/abs/1107.4711), Algorithms 1--3,
Theorem 2.2, Proposition 2.4, Definition 2.5, Theorem 2.7, and Section 3,
printed pages 2--8. No reuse licence is stated.

### Recovered algorithm and proof idea

`SOURCE FACT`: given one maximum matching, the paper finds every edge that
belongs to a maximum matching. In a balanced graph with a perfect matching, an
unmatched edge is allowed iff it belongs to an alternating cycle; SCCs recover
those cycles. The general case adds reachability associated with unmatched
vertices. Once a maximum matching is known, support classification is linear in
the graph size.

The proof toggles matching status along alternating cycles/paths. Toggling
preserves vertex degrees and matching cardinality, constructing a witness that
uses the queried edge. Conversely, the symmetric difference of two maximum
matchings decomposes into alternating components.

### HSM mapping, updates, and JAX

The current 50-copy-slot matcher exactly fits the unit-capacity theorem.
Compressing copies into one capacitated identity changes the graph; either use
the circulation proof in P2 or expand slots before applying Tassa.

Incremental use across branch siblings needs immutable parent flow state or a
fixed trail. A child deleting a matched edge and repairing in place cannot leak
its changed witness/support into the next child. Across turns, insertion-only
or deletion-only assumptions fail because births, reveals, Source retraction,
and Repair can both add and remove edges.

For JAX, replace recursive SCC with fixed Boolean reachability or a bounded
iterative SCC labelling. The graph is small, but batch lanes with different
repair depths either diverge under masked loops or all pay the maximum.

Counterexample: insert an unused edge that completes an alternating cycle. The
old witness remains feasible, yet the new edge and other cycle edges become
supported. A cache invalidated only when its witness breaks returns stale
domains.

Consequence: exact support can be derived from one witness without one forced
solve per edge. This strengthens P2's design, but leaves every outer semantic
multiplier untouched.

## Common C7 separator criterion

An exact two-half join is valid only after proving a factorization. Let variables
be partitioned into left-private `L`, right-private `R`, and separator `K`.
Every constraint/factor must be contained in `L union K` or `R union K`; every
observable output contribution must be either wholly local or included in the
join summary. Define exact relations:

```text
Left[k,oL]  := exists L . all left factors and left output summary oL
Right[k,oR] := exists R . all right factors and right output summary oR
Answer[o]   := exists k,oL,oR . Left[k,oL] and Right[k,oR]
                                  and combine(k,oL,oR)=o
```

`PROVED BOUND`: enumerating `b^l` and `b^r` private assignments gives
`O(b^max(l,r) + |join|)` only when the complete key/table representation fits.
With separator domain product `Kdom`, table memory can be
`Theta(Kdom*b^max(l,r))`; no square-root gain follows merely from naming two
halves. Join output itself can be the product of input relation sizes.

For HSM, a candidate key may need generation, outer observer, evidence boundary,
historical actor, Stable Card IDs, all cross-half non-BRANCH Decisions,
three-valued Applications, ordered route continuation, Source and ever-disabled
state, convention priority, physical identity/copy-count vector, and supported
output accumulators. The reviewed branch and frontier lemmas remove some axes,
but neither proves this separator small or the factor graph acyclic.

Static JAX tables require a proved maximum row count, deterministic key encoding
without collisions, fixed sort/join buffers, exact duplicate aggregation, and a
defined overflow route. Hash collision probability is not exactness. Cache
reuse needs the entire key plus dependency versions; Repair can dirty both
halves.

## D7. ABC271 F anti-diagonal XOR join (C7)

Source: [`w02-a3-035`](https://atcoder.jp/contests/abc271/editorial/4941),
official editorial paragraphs 2--5. AtCoder reserves rights under its terms.

### Recovered algorithm and separator proof

`SOURCE FACT`: every monotone path from the upper-left to lower-right corner
crosses exactly one anti-diagonal cell `(x,y)` with `x+y=N+1`. Enumerate prefix
paths and suffix paths. A pair is a valid full path iff its cell keys agree and
`p XOR a[x,y] XOR q = 0`. Sorting or counting equal complementary XORs joins
the two multisets. The total half-frontier population is `2^(N-1)` and the
editorial derives `O(N2^N)` time.

The key `(x,y,XOR)` is sufficient because path choices on opposite sides share
only the crossing cell, and XOR is associative with a known correction for the
cell counted twice.

### Bidirectional HSM mapping and failure

- Crossing cell maps to an HSM separator assignment.
- Prefix/suffix XOR maps to a composable output summary.
- Half paths map to partial semantic/physical models.
- Equality/complement lookup maps to exact compatible-model joining.

The reverse map fails unless every cross-half HSM factor is incident only through
the encoded separator. A single Source on the left that enables a right-side
Interpretation is an unencoded edge; two partial rows can share the same
physical copy counts and still disagree on activation.

### JAX, batch, and consequence

The contest join can use fixed arrays, sort keys, segment counts, and batched
gathers. HSM tables would need a proved row cap; otherwise padding to the full
joint relation merely materializes the current explosion. Heterogeneous games
pay for the largest table or need bucketing outside the timed path.

Consequence: this is a rigorous positive example of a complete separator, not
evidence that HSM has one. C7 remains screened from finalist status.

## D8. Counting Paths and Packings in Halves (C7)

Source: [`w02-a3-038`](https://arxiv.org/abs/0904.3093), Section 2,
Theorem 1, and the path/packing reductions, printed pages 3--8. No reuse
licence is stated.

### Recovered algorithm and invariant

`SOURCE FACT`: the Disjoint Sum problem joins weighted set families `A` and
`B` by summing `alpha(A) beta(B)` over exactly the pairs with `A intersect B`
empty. Zeta/Moebius machinery and trimming compute the join in work governed by
the two families and their subset closures. Path and packing algorithms split a
structure into halves whose only forbidden interaction is reused universe
elements.

Correctness comes from a complete compatibility predicate: disjointness is both
necessary and sufficient after the half structures are fixed. Weighted counts
preserve multiplicity rather than retaining one arbitrary representative.

### HSM mapping and counterexample

Used-card sets could map to physical resources; disjointness then prevents two
halves from consuming the same copy slot. But HSM physical copies are typed and
indistinguishable, so a residual count vector is a better quotient than an
arbitrary named-slot set. More importantly, Source truth, ordered routes,
observer authority, and output masks require equality/compatibility predicates
beyond disjointness.

Counterexample: left partial models `L1,L2` consume identical copy counts and
have the same projected application mask; only `L1` carries Source `s`. A right
partial model requires `s`. Deduplicating `L1,L2` by the projected key and
keeping `L2` makes the exact witness disappear.

### Bound, layout, and consequence

The paper's work includes the down-closures of both families; in the worst case
that is `2^u`. Exact integer aggregation again needs overflow-safe arithmetic.
Static Boolean transforms are regular, but HSM separator keys are structured
and have no reviewed `u` bound.

Consequence: transformed disjoint joins are potentially useful inside P1's
small physical resource kernel. They do not establish a complete C7 split and
are less direct than the `n<=8` DP.

## D9. Yannakakis on acyclic database schemes (C7)

Source: [`w02-a3-045`](https://www.researchgate.net/profile/Mihalis-Yannakakis/publication/200034379_Algorithms_for_Acyclic_Database_Schemes/links/5745c2a708ae9f741b430b62/Algorithms-for-Acyclic-Database-Schemes.pdf),
Properties (1)--(4), Lemmas 4.1--4.3, and Theorem 4.1, printed pages 84--88.
This directly inspected author-uploaded full paper states IEEE copyright; the
[VLDB bibliography page](https://www.vldb.org/dblp/db/conf/vldb/Yannakakis81.html)
is retained only as the canonical work identity.

### Recovered algorithm and proof boundary

`SOURCE FACT`: an acyclic scheme has a join tree with the running-intersection
property: all relations containing an attribute induce a connected subtree.
Semijoin reductions remove tuples lacking support in neighboring relations.
Connected subtrees join losslessly, and projections can be computed from a
minimal covering subtree under the stated conditions.

The transferable invariant is separator completeness: every shared attribute
appears continuously along the join tree, so semijoin messages carry all
information needed across an edge. Dropping one shared attribute invalidates
losslessness.

### HSM factorization test

Compile each exact HSM predicate into a relation over every variable it reads.
Only if the resulting hypergraph is acyclic, or has a separately bounded
separator width, may semijoin messages replace global enumeration. Variables
must include observer/evidence coordinates, three-valued Applications, Source
and ever-disabled facts, route positions, Decision values, physical identities,
copy counts, and output summaries wherever read across factors.

The reviewed current-source reductions do not supply such a join tree. In
particular, the same Stable Card participates in clue interpretation, Source
dependencies, chronological Knowledge, physical copy rows, and selected output;
these can form cycles even with at most four ONTIC physical ambiguities.

### Complexity, JAX, and counterexample

For genuinely acyclic explicit relations, Theorem 4.1 proves that the requested
projection can be computed in time polynomial in the explicit input and output
sizes after full reduction; it does not establish a linear or
output-sensitive-RAM bound. This source result also does not bound the cost of
compiling HSM relations or their maximum row counts. Dense static JAX semijoins
need fixed tables, exact key sorts/segments, and full overflow behavior;
repeated reduction over a fixed join tree is vmap-able.

Counterexample: factors `R(a,s)`, `S(s,b)`, and `T(a,b)` form a cycle. Splitting
at `s` and joining only on `s` accepts `(a,b)` pairs forbidden by `T`; including
`a` or `b` in the separator can restore correctness but enlarges the key. The
HSM analogue is a Source bridge plus an independent physical/correlated-route
factor connecting the private sides.

Consequence: acyclic semijoin evaluation is an exact architecture if a complete
HSM factor compiler and bounded join tree are proved. No such proof exists;
C7 is `CONCEPTUAL` only and likely retains the whole problem in its separator.

## Deep-analysis funnel consequence

P1 and P2 are two exact formulations of the same reviewed current physical
kernel. P1 has the sharper hard parameter (`n<=8`) and the simplest static
layout; P2 provides an independent proof/oracle and a polynomial full-axis
fallback for one GCC. A later prototype should implement both on reduced and
captured plans, require identical feasibility/support, and then integrate P1
behind explicit `frontier_bound_ok` and `row_family_ok` checks. Neither is
`VIABLE` for the primary objective until the complete exact selected-action
path exists and passes timing.

C7 has no proved complete small separator. Exact MITM literature consistently
obtains its gain from a scalar, bounded set, acyclic join tree, or independent
execution boundary. Carrying all HSM cross-half state currently threatens to
recreate the full joint relation. Therefore standalone C7 is `SCREENED OUT` as
the primary architecture; exact separator joins remain a possible internal
composition tool after another formulation proves a bounded factorization.
