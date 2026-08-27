# Wave 2 W2-2 deep analyses: compiled relations and exact quotients

## Scope and evidence discipline

This memo deeply analyzes ten directly opened artifacts: three for `B3`, three
for `C1`, and four for `C2`. Metadata, exact inspection anchors, assumptions,
licence findings, and all 45 accepted artifacts are in
[`w2-2-ledger.jsonl`](w2-2-ledger.jsonl). These are research findings, not
prototype or latency evidence.

The HSM mapping uses the capacity-fit, current-emitted fragment established in
the five independently reviewed proof notes:

- [`decision-branch-collapse-lemma.md`](../../evidence/current/decision-branch-collapse-lemma.md);
- [`source-monotone-mistaken-lemma.md`](../../evidence/current/source-monotone-mistaken-lemma.md);
- [`all-false-decision-quotient-lemma.md`](../../evidence/current/all-false-decision-quotient-lemma.md);
- [`shared-ontic-base-lemma.md`](../../evidence/current/shared-ontic-base-lemma.md); and
- [`license-rectangle-normal-form-lemma.md`](../../evidence/current/license-rectangle-normal-form-lemma.md).

Within that narrow fragment, the physical universe has at most four
25-valued axes (`U=25^4=390,625`), one all-false ONTIC base is shared by all
selected and historical roots in one call, selected license conditions are
unions of at most five four-axis rectangles, there are at most 181 selected
licenses and 905 rectangles, and Mistaken Action needs at most two Source
stages. These are proof-reviewed repository derivations, not measurements and
not claims about future writers, schema-valid inputs outside the emitted
fragment, capacity failures, or the full normative contract.

The recurring exactness oracle is:

```text
For every complete physical assignment x in the declared universe:
    represented_base(x) iff current all-false physical feasibility(x)
    represented_row(r,x) iff current physical gate for license r at x

The selected reductions then use the current hierarchy and quantifiers:
    sat       = exists x: base(x)
    follows   = sat and forall x in base: final_follow(x)
    violates  = exists x in base: final_violation(x)

If base is empty, both public outputs are false.
```

Any quotient or sharing rule that merges assignments with different physical,
Source-stage, classifier, or historical universal-Violation behavior is lossy.

## B3-D1 Kam et al.: native MDDs are exact but Apply is product-bounded

Source: Kam, Villa, Brayton, and Sangiovanni-Vincentelli,
[Multi-valued Decision Diagrams for Logic Synthesis and
Verification](https://digicoll.lib.berkeley.edu/record/137324/files/ERL-96-75.pdf).

Inspection anchors: Definitions 2.1--2.4, Theorem 2.1, and Figure 3 in §2,
printed pp. 2--5; CASE procedure and cache discussion in §3; variable-order
discussion in §7.

### Result and analogous problem

`SOURCE FACT`: A reduced ordered MDD tests one finite-domain variable at each
level and merges nodes with the same ordered child vector. Under a fixed order,
the reduction gives a canonical representation. The CASE operation recursively
combines diagrams and memoizes operand tuples; its worst-case visited tuple set
is a product of operand node counts, with the variable domain contributing the
child work. Variable order can materially change size.

The analogous competitive problem is a four-position, alphabet-25 language:
compile the exact accepted word set and up to 905 rectangle predicates into a
shared deterministic acyclic automaton, then answer nonemptiness and labeled
terminal reachability.

### Bidirectional HSM mapping

| MDD object | HSM object |
| --- | --- |
| level `j` | ambiguous Stable Card frontier axis `u[j]` |
| edge value `q` | physical identity `q in 0..24` |
| root-to-terminal word | one complete physical assignment `x` |
| base terminal | exact copy-respecting membership in `X_shared` |
| multi-terminal label | feasible/Follow/Violation or row-membership payload |
| CASE/APPLY | conjunction, disjunction, difference, and hierarchy composition |
| reduced equal suffix | identical residual relation for all remaining axes |

The reverse mapping is equally important: every MDD valuation must correspond
to one HSM physical world in the padded frontier universe; no path may stand
for an independently supported marginal combination.

### Correctness and bounds

For a fixed axis order, induction on levels proves that a node denotes exactly
the union of value-prefixed child relations. Eliminating a node whose children
are all identical is valid because the suffix result is value-independent;
merging equal `(level, children[25])` nodes is valid only after full child-vector
equality. A hash can select a bucket but cannot establish equality.

`PROVED BOUND` for the four-axis universe: an unreduced full 25-ary trie has at
most `1+25+25^2+25^3=16,276` nonterminals and `406,900` outgoing edges, plus
terminals. This is a finite safe arena for a single Boolean relation. It does
not bound intermediate CASE products or a multi-root graph built by repeatedly
inserting 905 rectangles. A naive CASE between diagrams of `N1,N2` nodes can
visit `O(N1*N2)` operand pairs and inspect up to 25 children per pair.

### JAX, batch behavior, and falsification

A static arena can store `level[N]`, `child[N,25]`, validity, and exact sorted
child-vector keys. Fixed work queues and bounded lexicographic sorting are
transformable in principle. Dynamic hash tables, recursion, garbage collection,
and retry-at-larger-capacity are not. Heterogeneous lanes diverge when their
unique-node or apply-pair counts differ; padding every lane to the full arena
can erase compression's benefit.

Counterexamples to test include parity-like alternating suffixes, rectangle
orders that create then collapse large intermediates, deliberate hash
collisions, and two relations with equal per-axis domains but different joint
words. `INFERENCE`: a four-level MDD is safe as a bounded representation, but
its construction is not yet shown cheaper than one dense 48,832-byte mask.
Verdict: `CONCEPTUAL`, prototype required.

## B3-D2 AOMDDs shift the risk to semantic treewidth

Source: Mateescu, Dechter, and Marinescu,
[AND/OR Multi-Valued Decision Diagrams (AOMDDs) for Graphical
Models](https://arxiv.org/pdf/1401.3448v1).

Inspection anchors: Definitions 11--13 and Theorems 1--2, printed pp. 10--12;
Algorithm 2 `BE-AOMDD`, printed p. 26; Theorem 8 and Proposition 7, printed
pp. 35--36.

### Result and analogous problem

`SOURCE FACT`: AOMDDs factor a graphical model along a pseudo-tree, alternate
OR choices with AND-independent components, and reduce isomorphic/meta-node
redundancy. The cited size bound is `O(n*k^w)` for `n` variables, maximum domain
size `k`, and the relevant semantic treewidth `w`; bucket-elimination
compilation can expose corresponding exponential intermediates. Selecting an
advantageous structure is itself nontrivial.

The analogous problem is exact CSP compilation over physical axes, residual
deck-copy counts, and license clauses with conditional independence exposed by
separators rather than flattened into marginal domains.

### HSM mapping and proof obligation

Variable OR nodes can represent frontier identities; AND children can represent
only factor components whose HSM scopes are disjoint conditional on the
pseudo-tree context. Deck-copy capacities connect every frontier card through
identity counts. A license rectangle factors into four unary masks, but unions,
negative license retraction, Source stages, and the final hierarchy reconnect
those axes at the output.

The exactness obligation is a separator theorem:

```text
after fixing context S,
models(component_1) x ... x models(component_k)
  bijects with complete HSM models below S,
and each selected observable factors through S plus its owning component.
```

Without that theorem, an AND node forms invalid Cartesian products. With it,
the standard inductive AOMDD semantics preserves the complete factor product,
and canonical reduction is safe relative to the fixed pseudo-tree.

### Bounds, JAX, and consequence

For the reviewed four physical axes, `n=4,k=25`; a worst-width native structure
offers no asymptotic advantage over enumeration. If additional semantic axes
are reintroduced to cover the unresolved normative/schema gap, the bound
becomes `O(n*25^w)` or uses mixed arities, and compilation must charge every
bucket intermediate. Static tables and a preselected pseudo-tree could be
lowered, but dynamic bucket formation and unique-table allocation cannot occur
on the timed path. Batch memory is governed by the largest padded bucket, not
the average graph.

Adversarial tests should place exact-copy, negative-license, and Source-sensitive
factors across every frontier axis; compare pseudo-trees and record induced
width and peak intermediate bytes. `INFERENCE`: AOMDD ideas may guide sharing
inside a precompiled evaluator, but the reviewed narrow fragment is too small
for treewidth machinery to be presumed beneficial, while the full contract has
no width certificate. Verdict: `CONCEPTUAL`, not a qualifying fallback.

## B3-D3 Bova and Slivovsky disprove universal compactness

Source: Bova and Slivovsky,
[On Compiling Structured CNFs to OBDDs](https://d-nb.info/1119846765/34).

Inspection anchors: Results 1--2, printed pp. 2--3; Definition 16 and Theorem
17, printed pp. 13--15; Theorem 19, printed p. 16.

### Result and HSM consequence

`SOURCE FACT`: Theorem 4 relates OBDD construction to subterm width; variable-
convex and bounded-treewidth cases admit positive compilation results. Theorem
19 gives a bounded-degree CNF family for which every formula has OBDD size
`2^{Omega(size(F))}` even though each clause has two positive literals and each
variable occurs at most three times.

This does not prove an HSM lower bound: the paper's formula family is not shown
reachable from any H-Group game. It does refute the generic inference
“structured, bounded-degree constraints imply a compact ordered diagram.” An
HSM claim needs a repository-specific residual/subterm-width certificate.

### Exact screening argument

Ordered-diagram nodes at a cut correspond to distinct residual functions after
prefix assignments. If an HSM adversary yields many distinct residual
classifier/copy relations at any chosen fixed order, reduction cannot merge
them. Axis/value marginals reveal none of this count. Thus the required metric
for a prototype is per-level distinct residuals and maximum live/intermediate
nodes, not only final root nodes.

Static JAX arenas can bound failure but cannot repair it: arena overflow either
returns unsupported (violating supported-state coverage) or invokes another
exact algorithm. The only acceptable fallback is independently bounded below
the latency gate; the current nested search is not acceptable. Verdict:
`SCREENED OUT` as a universal compactness argument, while the bounded four-axis
MDD remains `CONCEPTUAL` on its own finite arena.

## C1-D1 O'Neil and Quass: bit slices preserve tuple-level information

Source: O'Neil and Quass,
[Improved Query Performance with Variant
Indexes](https://db.cs.berkeley.edu/cs286/papers/variant-sigmod1997.pdf).

Inspection anchors: bit-sliced definitions and Theorem 2.1 in §2, printed p. 4;
range algorithms in §4, printed p. 7.

### Result and analogous problem

`SOURCE FACT`: A bit-sliced index stores fixed row IDs across value bit planes;
Boolean word operations answer exact predicates while retaining the information
of the encoded values. The paper analyzes index/query tradeoffs, not HSM.

The HSM analogue fixes one row per complete four-card assignment, not one row
per independently possible identity. Predicate masks, copy-capacity masks, and
license rectangles all share that row coordinate.

### Exact dense relation

Choose the at-most-four ambiguous cards plus lowest-ID singleton born cards as
fillers until four real Stable Cards are selected. A five-player selected turn
has at least the initial 20 born cards, so no dummy identity is needed; empty
fixed domains make the base empty. Precompute collision-free row digits
`digit[j,u]` for `j<4,u<U`, unary masks `M[j,q]`, and copy masks `Cap[t,r]`
meaning the four selected axis cards use at most residual capacity `r` of
identity `t`. At a turn:

```text
base = VALID_LAST_WORD
for selected axis j:
    base &= OR_{q in domain[j]} M[j,q]
for identity t in 0..24:
    base &= Cap[t,copies[t] - count_fixed_cards_outside_axes[t]]

rectangle(a[4]) = AND_j OR_{q in a[j]} M[j,q]
```

Induction over the ANDs proves each surviving bit represents exactly one
assignment satisfying every included factor. Because bits never represent
marginals, existential `any(base & condition)` and universal
`not any(base & ~condition)` preserve correlation. Direct and DNF license
normalization supplies the exact rectangle predicate in the reviewed fragment.

### Bounds and JAX

`PROVED BOUND`: `U=390,625`, `W=ceil(U/32)=12,208`, one dense relation is
48,832 bytes, and the final word's valid mask is one. Unary axis/value masks use
`4*25*48,832=4,883,200` shared bytes. If residual capacities are 0--4, 25*5
copy masks use 6,104,000 shared bytes. Rectangle descriptors for 905 rows use
14,480 bytes before metadata.

An alternative avoids OR-ing 25 equality masks per arbitrary subset. In radix
order, axis 3 is a 25-bit pattern repeated across words, so fixed shifts/rotates
expand one 25-bit subset in `O(W)` work. Axes 0--2 have runs of length 15,625,
625, and 25; each output word intersects at most three runs, so precomputed run
IDs and word masks also expand a subset in `O(W)`. This exact periodic expander
is a prototype target, not measured evidence.

Static `uint32` arrays, fixed reductions, `lax.fori_loop`/`scan`, and `vmap`
are natural. At batch 128, one base mask per game is about 6.25 MB; shared
precomputed masks need not be duplicated conceptually, though compiled memory
placement must be measured. Work does not depend on history length once the
shared base and two-stage Source theorem apply; root-specific rectangle work
still depends on valid selected rows and historical roots unless aggregated.

The source supplies no latency evidence for JAX or this workload. Verdict:
`CONCEPTUAL` and the strongest survivor in this lane; a complete prototype must
include base construction, both Mistaken stages, hierarchy, and all roots.

## C1-D2 BitWeaving gives the regular scan shape, not an HSM timing claim

Source: Li and Patel,
[BitWeaving: Fast Scans for Main Memory Data
Processing](https://pages.cs.wisc.edu/~jignesh/publ/BitWeaving.pdf).

Inspection anchors: vertical/horizontal bit-parallel methods in §3; complex
predicates in §4.3; §5.1 and Algorithm 3; Table 1, printed pp. 6--8.

### Result and mapping

`SOURCE FACT`: BitWeaving/V lays column bits vertically and produces a result
bit vector using full-word parallelism; BitWeaving/H packs fields with delimiter
bits. Complex predicates combine result vectors. The scan work is regular in
row count and encoded width; early pruning is an optional data-dependent
optimization.

HSM needs the vertical/result-vector pattern. `M[j,q]` is a one-hot value
slice over complete worlds; a rectangle is a four-mask conjunction, and a
classifier union/difference is Boolean algebra over result vectors. The
horizontal packed-field comparison tricks are less direct because HSM masks
are arbitrary 25-bit subsets, not only scalar ranges.

### Work envelope and counterexample

One literal rectangle evaluation performs four word-vector selections/unions
and intersections over `W`. The straightforward upper count for 905 rectangles
is `905*4*12,208 = 44,192,960` word-level mask contributions. The stable safe
expression is `O(R*K*W)` for `R<=905,K=4`, plus hierarchy reductions. This is
roughly 177 MB of 32-bit operand traffic for the four input streams alone,
before outputs, but actual fusion and cache/device behavior must be measured.

A false optimization is to early-stop a batch once one lane finds a witness:
other lanes may still need universal Follow counterexamples, historical rule
universals, or different Source stages. A fixed full scan is predictable;
masked early pruning may help average work but cannot establish the maximum.

`INFERENCE`: bit-sliced scans match JAX's static tensor strengths better than a
pointer DAG, but the paper's CPU cycles and SIMD results are not transferable
timings. Verdict: `CONCEPTUAL`, subject to integrated benchmarking.

## C1-D3 Roaring shows why adaptive compression is not the hard fallback

Source: Chambi, Lemire, Kaser, and Godin,
[Better bitmap performance with Roaring
bitmaps](https://arxiv.org/pdf/1402.6407v10).

Inspection anchors: container threshold in §2, printed pp. 2--3; conversion in
§3; Algorithms 1--4 in §4, printed pp. 4--6.

### Result

`SOURCE FACT`: Roaring partitions a 32-bit universe into 2^16 chunks and uses
either sorted-array or 65,536-bit bitmap containers according to cardinality.
Operations dispatch on container pairs, use binary/galloping intersection for
sparse arrays, and convert representations as cardinality crosses thresholds.
It is exact and often effective on host workloads.

### HSM incompatibility and safe use

An HSM base or license mask can change abruptly as domains, residual copies,
or Sources change. Container type, loop length, allocation, and conversion are
therefore state dependent. Across `vmap` games, a sparse lane and a dense lane
take different control and memory paths. Padding arrays and containers to their
maximum recovers static shape but approaches or exceeds the dense 48,832-byte
mask while retaining dispatch complexity.

Compression also does not reduce universe construction: each set bit still
needs an exact derivation, and worst-case alternating/dense masks defeat sparse
runs. Sorting worlds to improve compression changes all shared masks and has no
universal bound. The dense mask can serve as the exact fallback for an optional
compression experiment; compressed host containers cannot serve as the hard
JAX fallback. Verdict: `SCREENED OUT` for the primary path.

## C2-D1 Emerson and Sistla: exact quotients require observable-preserving automorphisms

Source: Emerson and Sistla,
[Symmetry and Model Checking](https://link.springer.com/content/pdf/10.1007/3-540-56922-7_38.pdf),
the publisher-hosted CAV 1993 proceedings paper.

Inspection anchors: model and permutation definitions in §2; Correspondence
Lemma 3.1 and Theorems 3.2--3.4, printed pp. 468--470.

### Result and HSM mapping

`SOURCE FACT`: The quotient arguments require permutations that preserve the
transition structure and the atomic propositions relevant to the property.
Under those hypotheses, representatives preserve the temporal observations
established by the correspondence results.

For HSM, vertices/fields must be colored by at least Stable Card ID/birth,
owner and slot, root/observer/boundary, accepted-action chronology, Source and
dependency identity, ordered route/prerequisite/witness role, direct predicate
membership, deck identity/multiplicity, and selected classifier output. A
permutation is safe only if it preserves every relation and output label.

### Proof criterion and counterexample

Let `g` permute a complete current-emitted semantic structure. The quotient is
sound only if:

```text
feasible(g(x), stage, root) = feasible(x, stage, root)
classifier(g(x), stage, root) = classifier(x, stage, root)
transition(g(s), event) = g(transition(s,event))
```

for every selected/historical root, both Source stages, and every allowed
update; the selected outputs then follow because existential and universal
quantifiers are invariant under a bijection. Equality of current identity
domains proves none of the last two equations. Two same-domain cards may have
different clue touches, birth times, Source dependencies, or license roles and
must not be swapped.

Physical copy slots of one identity are already represented by multiplicity
constraints rather than labeled copy variables in `U`; that safe quotient is
already realized. `INFERENCE`: further useful automorphisms may be rare after
complete coloring. Verdict: `CONCEPTUAL` as an optional, proved prepass; not a
core replacement.

## C2-D2 McKay and Piperno: canonization has an instance-sensitive search cost

Source: McKay and Piperno,
[Practical Graph Isomorphism, II](https://arxiv.org/pdf/1301.1493v1).

Inspection anchors: individualization-refinement framework and Theorem 5 in
§2, printed pp. 3--9; canonical search in §4; experiments in §5, printed
pp. 14--22.

### Result

`SOURCE FACT`: nauty/Traces style canonization repeatedly refines a colored
partition, individualizes a vertex when refinement is not discrete, explores
a search tree, and uses automorphisms/certificates to prune it. The canonical
result is exact, but refiners and target-cell rules materially affect work over
hard graph families.

### HSM consequence and JAX boundary

A complete colored HSM graph plus canonical label would be a collision-free
cache key if the graph encoding were proved sound and complete. Building the
graph and running canonization must be charged on every invalidation. Neither a
digest nor a color histogram is a canonical proof; full structure comparison
is required on collisions.

The search tree is recursive and data dependent. A static JAX version would
need fixed arrays for partitions, refinement queues, individualization trail,
certificates, and a proved exploration cap. An all-distinct structure returns
little compression; a highly regular hard structure can maximize search and
batch divergence. Using a host call violates the timed-path contract.

Prototype falsifiers: semantically color every HSM field, generate all-distinct
and maximally regular capacity cases, deliberately collide fingerprints, and
measure build plus canonization. Until a small structural theorem removes the
search, verdict is `SCREENED OUT` as a hard-path canonicalizer.

## C2-D3 Luks and Roy: lex leaders have exponential and hard cases

Source: Luks and Roy,
[The Complexity of Symmetry-Breaking
Formulas](https://ix.cs.uoregon.edu/~luks/symmetry.pdf).

Inspection anchors: natural lex-leader formula in §3; Theorems 5.1--5.4;
exponential essential clauses in §6.1; order sensitivity/hardness in §6.2;
restricted positive result in §7, printed pp. 19--45.

### Result and screening argument

`SOURCE FACT`: natural lex-leader formulas can require exponentially many
essential clauses even for elementary abelian groups. The paper also establishes
hardness for lex-leadership under fixed ordering in restricted cases, while
showing small formulas after special reordering for certain abelian groups.

Lexicographically selecting one HSM world per orbit is exact only after a valid
semantic automorphism group is known. It then adds leader construction/testing
and may destroy the fixed four-axis memory order used by dense masks. A group
generator list alone does not imply a small static leader circuit.

The exact fallback cannot be “try every group element” or current DFS; either
route retains data-dependent work without the sub-second envelope. Because
HSM has no proved restricted group family and complete coloring may make the
group trivial, `C2-LEX-LEADER` is `SCREENED OUT` as the core algorithm.

## C2-D4 Gent et al.: conditional symmetry needs explicit validity and invalidation

Source: Gent et al.,
[Conditional Symmetry
Breaking](https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/CP05CondSymm.pdf).

Inspection anchors: sub-CSP and conditional symmetry definitions in §2,
printed pp. 2--3; conditional constraints in §3; dynamic methods in §5;
conclusion in §7.

### Result and HSM mapping

`SOURCE FACT`: a transformation can be a symmetry only in a conditioned
subproblem; sound symmetry breaking must activate under the condition where
that symmetry actually holds. Dynamic methods track conditions during search.

This is the precise analogue of swapping two Stable Cards only while all
distinguishing HSM facts are absent. A valid condition must mention not just
equal domains but equal owner/slot/birth colors, clue/action incidence, ordered
route roles, Sources/dependencies, physical predicates, and all future-observable
transitions. Source retraction, Repair, reveal, departure, and draw all require
split or invalidation.

### Correctness and failure case

Condition `C` justifies quotienting by permutation `g` only if `C` implies the
three feasibility/classifier/transition equations in C2-D1. If `C` ceases to
hold, retained orbit summaries and cache entries must be discarded before a
query. Merging after information loss needs a new bisimulation proof; merely
coarsening equal domains is not sound.

Counterexample: cards `a,b` have the same 25-bit domain but `a` occurs in a
negative focused-clue license while `b` does not. Swapping them preserves the
base physical relation but changes final classifier truth for assignments that
separate their identities. Equal-domain conditional symmetry is therefore
lossy.

Static bounded color-refinement is implementable, but complete conditional
automorphism and canonicalization retain the costs above. Verdict:
`CONCEPTUAL` only as a conservative no-merge-or-split accelerator; no core
symmetry candidate survives without a prototype and compression evidence.

## Cross-family synthesis

`SOURCE FACT`: all three literatures support exact representations only under
explicit structural hypotheses; none supplies HSM semantic parity or JAX
latency evidence.

`PROVED BOUND` under the reviewed narrow fragment: dense enumeration is finite
at 390,625 complete assignments and 12,208 `uint32` words. The same universe
also bounds a four-level native MDD, but not repeated generic Apply
intermediates. Copy-label symmetry is already absorbed by exact multiplicities.

`INFERENCE`: `C1-DENSE-RELATION` is the most credible lane survivor because it
has fixed memory, fixed control, complete correlation, and no collision or
arena overflow. `B3-STATIC-MDD` may reduce typical bytes but risks higher build
and heterogeneous-batch work. `C2` can at most provide a proved, conservative
auxiliary quotient and may collapse nothing once every semantic color is
present.

All survivors remain `CONCEPTUAL`: no runnable integrated prototype or timed
result was produced in this research lane, so none is `VIABLE`, `FINALIST`,
`QUALIFYING`, or evidence of a sub-second turn.
