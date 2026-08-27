# Wave 2 W2-2 findings: B3, C1, and C2

## Scope, counts, and query log

This lane investigated exact decision-diagram compilation (`B3`), a dense
bit-sliced complete-world relation (`C1`), and lossless Stable-Card/copy
symmetry (`C2`). It did not implement or benchmark a prototype. Therefore no
candidate can advance beyond `CONCEPTUAL`, regardless of analytical promise.

After within-agent canonical-URL and intellectual-work deduplication:

| Formulation | Distinct opened | Deep | Supporting | Screened out |
| --- | ---: | ---: | ---: | ---: |
| B3 | 15 | 3 | 9 | 3 |
| C1 | 15 | 3 | 5 | 7 |
| C2 | 15 | 4 | 11 | 0 |
| **Total** | **45** | **10** | **25** | **10** |

Search-result pages, snippets, abstract-only pages, alternate formats of one
work, and inaccessible artifacts are absent from these counts. Every accepted
row has an inspected internal anchor, assumptions, incompatible assumptions,
licence result, and owner in
[`w2-2-ledger.jsonl`](w2-2-ledger.jsonl). Ten full analyses resolve in
[`w2-2-deep.md`](w2-2-deep.md).

Discovery query families, redirected when a family saturated, were:

| Pass | Query family | What was retained |
| --- | --- | --- |
| B3-1 | multi-valued decision diagram ROMDD CASE operation | native MDD definitions, reduction, and operation bounds |
| B3-2 | AOMDD pseudo-tree semantic treewidth bucket compilation | AND/OR factoring and parameterized size |
| B3-3 | OBDD structured CNF lower bound variable ordering | positive structural classes and exponential lower bounds |
| B3-4 | CUDD MEDDLY Sylvan saturation parallel decision diagram | inspectable package architecture and dynamic-allocation mismatch |
| B3-5 | ZDD enumeration SDD dynamic minimization | alternative reduction rules and order/search costs |
| C1-1 | bit-sliced bitmap index exact Boolean query | tuple-preserving bit planes and index algebra |
| C1-2 | BitWeaving ByteSlice SIMD-Scan | regular word/SIMD scans and result vectors |
| C1-3 | WAH EWAH CONCISE bitmap compression | run/container sensitivity and rebuild costs |
| C1-4 | Roaring bitmap containers implementation | adaptive exact compression and divergent control |
| C1-5 | TEB threshold functions bitmap ordering | aggregation, ordering, and worst-case compression risks |
| C2-1 | symmetry model checking quotient property preservation | automorphism and observable-label obligations |
| C2-2 | graph canonical labeling individualization refinement | exact keys, search trees, and hard families |
| C2-3 | bisimulation partition refinement smaller half | labeled-transition equivalence and explicit-graph costs |
| C2-4 | CSP variable value interchangeability conditional symmetry | local/global symmetry conditions and invalidation |
| C2-5 | lex leader formula complexity | exponential formulas, ordering, and hardness |

The approved HSM reduction boundary is narrow: current-emitted,
capacity-supported selected/historical ONTIC plans satisfying `A_fit`. It has
an independently reviewed all-false/non-BRANCH quotient, at most four ambiguous
physical axes, one shared physical base, at most five rectangles per selected
license and 905 rectangles per root, and at most two Mistaken Source stages.
It does not settle the full normative/schema conflicts D01--D20, future writers,
capacity-truncated packages, non-ONTIC callers, or replacement diagnostics.

## B3 response: exact BDD/ZDD/MDD/shared-DAG compilation

### 1. Formulation investigated

Compile the exact feasible relation and selected classifier functions into a
canonical reduced decision DAG, using a native 25-ary ordered MDD for the four
physical frontier axes. BDD encoding would require invalid-value constraints;
ZDD zero-suppression has no semantic advantage for arbitrary 25-bit identity
sets. AOMDD factoring was assessed as a separate compilation shape within B3.

### 2. Analogous competitive-programming or algorithmic problems

- Build and minimize a trie/DFA over length-four words from an alphabet of 25.
- Maintain a canonical finite-function DAG under AND, OR, difference, restrict,
  and existential projection.
- Compile a finite-domain CSP along a pseudo-tree with complexity controlled by
  induced/semantic treewidth.
- Determine whether two prefix assignments induce the same suffix function;
  this is the residual-language/Myhill--Nerode view of MDD reduction.
- Adversarial variable-order problems where a short formula has exponentially
  many distinct residual functions at one cut.

These are mathematical analogies, not claims that a contest judge workload has
the HSM semantic contract.

### 3. Opened primary-source links and ledger fragment

Primary-owned B3 artifacts are ledger rows `w02-a2-001`--`015`:

- [Multi-Valued Decision Diagrams](https://digicoll.lib.berkeley.edu/record/134075/files/ERL-90-125.pdf)
- [Multi-valued Decision Diagrams for Logic Synthesis and Verification](https://digicoll.lib.berkeley.edu/record/137324/files/ERL-96-75.pdf)
- [Efficient Implementation of a BDD Package](https://www.cs.cmu.edu/~emc/15817-f08/bryant-bdd-1991.pdf)
- [Saturation](https://ntrs.nasa.gov/api/citations/20010022506/downloads/20010022506.pdf)
- [Sylvan: Multi-core Decision Diagrams](https://ris.utwente.nl/ws/files/5321520/sylvan_tacas15.pdf)
- [Sylvan framework](https://www.tvandijk.nl/pdf/2017sttt.pdf)
- [MEDDLY: Multi-terminal and Edge-valued Decision Diagram LibrarY](https://meddly.sourceforge.io/)
- [CUDD](https://github.com/cuddorg/cudd/tree/f54f533303640afd5dbe47a05ebeabb3066f2a25)
- [AOMDDs](https://arxiv.org/pdf/1401.3448v1)
- [Power of Enumeration](https://www.jstage.jst.go.jp/article/transinf/E100.D/8/E100.D_2016LOI0002/_pdf/-char/en)
- [Dynamic Minimization of SDDs](https://cdn.aaai.org/ojs/8690/8690-13-12218-1-2-20201228.pdf)
- [Revisiting Decision Diagrams for SAT](https://cca.informatik.uni-freiburg.de/papers/VanDijkEhlersBiere-ARXIV18.pdf)
- [On Compiling Structured CNFs to OBDDs](https://d-nb.info/1119846765/34)
- [Multi-Core BDD Operations for Symbolic Reachability](https://www.tvandijk.nl/pdf/2012pdmc.pdf)
- [Comparative Study of BDD Packages](https://tneele.com/static/papers/setta2015_bdd_comparison.pdf)

Exact anchors and licence findings are in the ledger; B3 deep analyses are
B3-D1--D3 in the deep memo.

### 4. Proposed algorithm and exact data structures

`B3-STATIC-MDD` is a bounded probe, not yet a recommended complete engine:

```text
axis order := increasing Stable Card ID over four padded frontier slots
node := (level:uint8, child[25]:int32)
terminal := exact observable payload for one root/stage
unique equality := full (level, child[25]) comparison

for each root and required Source stage:
    compile the root's exact per-assignment payload over X_shared
    reduce bottom-up over the fixed four-level 25-ary trie
    retain root ID and terminal-reachability summaries
```

Arrays are fixed `level[N]`, `child[N,25]`, `valid[N]`, sorted full keys, and
bounded work buffers. The full Boolean trie needs at most 16,276 internal nodes
and 406,900 edges. However, a multi-root arena, multi-terminal payloads, and
generic `APPLY` intermediates need separate capacities; the one-root trie bound
does not establish them.

`B3-AOMDD` would instead store OR variables, AND component children, a fixed
pseudo-tree, bucket factors, and canonical meta-node keys. It is retained only
as a comparison because no HSM separator/width certificate exists.

### 5. Bidirectional HSM mapping

| HSM invariant/object | MDD representation | Reverse obligation |
| --- | --- | --- |
| four ambiguous Stable Cards | four ordered MDD levels | each level names the exact Stable Card, not an anonymous marginal |
| one physical identity | one 0--24 edge label | every path value is a legal HSM identity |
| exact deck copies | terminal/base relation over full path | no independently valid edge may create an over-capacity path |
| complete physical world | one root-to-terminal word | every accepted word maps to one feasible assignment and conversely |
| license rectangle DNF | a Boolean root or terminal-map factor | clause correlation and negative retraction remain intact |
| Source stage/root | distinct versioned root/payload | no root or Source-stage result is reused under a different mask |
| Follow/Violation hierarchy | exact terminal labels or roots | Violation suppresses Follow before universal/existential reduction |
| empty feasible set | infeasible terminal only | both public outputs remain false |
| observer/boundary privacy | root key and compile input | no root is shared across coordinates without full equality |

Non-BRANCH Decisions are absent only under the reviewed all-false quotient;
outside it they require explicit variables and can destroy the four-level bound.

### 6. Correctness invariant or proof sketch

For every node at level `j`, its denotation is the disjoint union over values
`q` of prefix `q` concatenated with the child denotation. Induction on remaining
levels proves exact valuation-to-terminal behavior. A node with 25 identical
children is eliminable because its function is independent of that variable.
Two nodes can merge iff their level and all 25 child IDs are exactly equal.

The compiler is correct only if its leaves are generated from the exact shared
base and classifier semantics. Thus a dense leaf compiler followed by MDD
reduction preserves results, but it does not save leaf-construction work. A
direct rectangle/APPLY compiler must separately prove that every intermediate
operation is exact and stays in its arena.

### 7. Executable-style pseudocode

```text
REDUCE_ONE_ROOT(leaf_payload[25^4]):
    child_id := intern_exact_terminals(leaf_payload)
    for level in [3,2,1,0]:
        group child_id into consecutive vectors of length 25
        for each vector v:
            if all_equal(v): parent := v[0]
            else: parent := exact_unique(level, v)
        child_id := parent
    return child_id[0]

QUERY(root):
    terminals := reachable_terminal_labels(root)
    return exact_quantifier_summary(terminals)
```

`exact_unique` may use a hash only as a bucket selector; it verifies all 25
children. Overflow is a hard unsupported result, not a hidden retry. That is
why the candidate cannot cover supported turns until an arena proof exists.

### 8. Worst-case and amortized time

Let `K=4`, `D=25`, `U=D^K`, `N<=sum_{i=0}^{K-1}D^i=16,276` for one full trie,
and `E=D*N=406,900`. Dense bottom-up reduction is `O(U)` leaf ingestion plus
`O(E log N)` for deterministic sort-based uniquing, or expected `O(E)` with a
collision-checked hash table. No qualifying claim may use expected hashing as
the only capacity argument.

Generic binary Apply can visit `O(N1*N2)` operand pairs and inspect `D`
children each. AOMDD size is `O(n*k^w)` under its semantic-treewidth assumptions.
No useful amortized cross-turn bound is proved because Repair, Source changes,
and domain widening can invalidate roots.

### 9. Space and preprocessing complexity

One unreduced structural edge arena is about 406,900 child IDs, roughly 1.63 MB
at 32 bits before node levels, valid bits, keys, terminals, and temporaries.
Multiplying this by roots/stages is not acceptable without sharing evidence.
Static value/radix tables may be shared. Unique/computed tables, free lists,
and garbage collection are per-game mutable state if direct Apply is used.

### 10. Dependence on history length and ambiguity

The four-level bound is ambiguity-independent only inside the reviewed ONTIC
fragment. History still contributes up to 72 root classifiers and two Source
stages; compiling one MDD per root can grow linearly in that count. Full schema
or non-ONTIC use can add variables and restore exponential node growth.

### 11. JAX representation and bounded control

Use fixed integer arrays, bottom-up `lax.scan`, deterministic fixed-size sort,
and explicit overflow flags. Python recursion, host unique tables, pointer
nodes, runtime garbage collection, and shape-growing retry are forbidden.
Static reduction is transformable in principle, but no JAX prototype exists.

### 12. Batch behavior, memory, and divergence

Dense bottom-up construction has regular control but pads all lanes to the full
trie. Direct Apply has lane-dependent unique-node and pair-queue occupancy.
One hard lane therefore sets batch makespan and arena size. Cross-game node
sharing is unsafe unless observer/root descriptors compare fully and mutable
ownership is deterministic.

### 13. Incompatible assumptions and semantic gaps

- General diagrams are not guaranteed compact; Bova--Slivovsky gives explicit
  exponential OBDD families under strong syntactic restrictions.
- MDD packages depend on dynamic allocation, recursion, and hash tables.
- AOMDD independence requires a separator proof absent for HSM copy and output
  factors.
- The narrow proof notes do not cover D01--D20, future formulas, capacity
  failures, or diagnostic counters.
- Dense leaf compilation makes the MDD a post-compression step, not the engine
  that removed evaluation work.

### 14. Counterexamples and adversarial tests

- Same four marginal domains, different correlated word sets.
- Alternating/parity residual functions that defeat suffix merging.
- Rectangle insertion orders with large transient Apply products.
- Deliberate unique-table hash collisions.
- Empty base, singleton base, full base, and every leaf having a distinct
  multi-terminal payload.
- Grounded Repair widening one coordinate after a cached root was built.
- Heterogeneous batch with one maximal-node lane and otherwise trivial lanes.

### 15. Proposed isolated prototype and differential oracle

Create `prototypes/hsm-realtime/b3-static-mdd/` only if this candidate remains
in the funnel. Compare a fixed-arena reducer with a direct dense truth table on
all assignments for reduced `D,K`, then at `D=25,K=4`. Differentially compare
captured capacity-fit root outputs against the read-only current HSM on bounded
cases. Record final and peak intermediate nodes, build time, query time, arena
overflow, batch makespan, and collision tests. Include every required build in
the timed region.

### 16. Verdict

`CONCEPTUAL`. The four-axis MDD has a finite one-root structural bound, but no
runnable prototype, end-to-end semantics result, multi-root arena bound, or
latency evidence exists. Generic decision-diagram compactness and host packages
are screened out as qualification arguments.

## C1 response: bit-sliced complete correlated model relation

### 1. Formulation investigated

Represent every complete four-card physical assignment by one fixed bit
position. Construct one exact shared all-false physical base, evaluate each
root/stage's normalized license rectangles over that same coordinate, apply the
current hierarchy pointwise, and use word reductions for the exact existential
and universal queries.

### 2. Analogous competitive-programming or algorithmic problems

- Fixed-universe subset algebra with AND/OR/NOT and `any` queries.
- Bitset acceleration of many set-intersection and counterexample queries.
- A four-dimensional Boolean tensor with arbitrary subset filters per axis.
- Exact database bitmap indexes where row IDs denote complete tuples.
- Offline precomputation of digit/value masks and capacity-feasible rows.

The crucial distinction from ordinary marginal bitsets is that a bit denotes
a complete joint assignment.

### 3. Opened primary-source links and ledger fragment

Primary-owned C1 artifacts are rows `w02-a2-016`--`030`:

- [Bit Transposed Files](https://www.vldb.org/conf/1985/P448.PDF)
- [Improved Query Performance with Variant Indexes](https://db.cs.berkeley.edu/cs286/papers/variant-sigmod1997.pdf)
- [Bitmap Index Design and Evaluation](https://sigmodrecord.org/?download_id=7489&smd_process_download=1)
- [WAH](https://sdm.lbl.gov/~kewu/ps/LBNL-49626.pdf)
- [BitWeaving](https://pages.cs.wisc.edu/~jignesh/publ/BitWeaving.pdf)
- [SIMD-Scan](https://www.vldb.org/pvldb/vol2/vldb09-327.pdf)
- [Better Roaring](https://arxiv.org/pdf/1402.6407v10)
- [Consistently Faster Roaring](https://arxiv.org/pdf/1603.06549)
- [Roaring implementation](https://arxiv.org/pdf/1709.07821)
- [CONCISE](https://arxiv.org/pdf/1004.0403)
- [Tree-Encoded Bitmaps](https://db.in.tum.de/~lang/papers/tebs.pdf)
- [Threshold and Symmetric Functions over Bitmaps](https://arxiv.org/pdf/1402.4073)
- [ByteSlice](https://github.com/fzqneo/ByteSlice/tree/48a6e54da66795ffec8d649cd5be3fec01436f9f)
- [Sorting improves word-aligned bitmap indexes](https://r-libre.teluq.ca/228/1/0901.3751v5.pdf)
- [FastBit Indexing Options](https://sdm.lbl.gov/fastbit/doc/indexSpec.html)

Deep analyses are C1-D1--D3 in the deep memo.

### 4. Proposed algorithm and exact data structures

Candidate `C1-DENSE-RELATION` uses:

```text
U = 25^4 = 390625
W = ceil(U/32) = 12208
fast_axis_offset[W] uint8                 # repeated 25-bit pattern offset
segment_id[3,W,3] uint8                   # radix runs touching each word
segment_word_mask[3,W,3] uint32           # those runs' bit positions
cap_mask[25,5,W] uint32                   # count(identity)<=r, r=0..4
base[W] uint32                            # per game/request
rect_mask[root,license,5,4] uint32        # 25-bit allowed values
rect_count/source/polarity/kind/classifier metadata
```

Select every ambiguous card, then add lowest-ID singleton born cards as fillers
until all four axes name real Stable Cards. A five-player selected turn has at
least the initial dealt cards, so this avoids dummy identities; any empty
non-axis domain makes the base empty and any extra nonsingleton rejects the
specialization. The cap table counts the four axis cards, while fixed cards
outside those axes consume copies before lookup. `r=4` is the no-effective-
bound case; a negative residual makes `base` empty.

For each root and required Source stage, exact rectangle conditions feed
positive/negative classifier unions. `RULE=POS & ~NEG`, then final Violation is
the union of rule Violations and final Follow is the union of rule Follows with
Violation removed. Historical queries retain per-rule universal Violation bits
needed by Mistaken Action.

### 5. Bidirectional HSM mapping

| HSM object/invariant | Dense relation | Reverse obligation |
| --- | --- | --- |
| frontier Stable Card | one radix digit axis | axis map preserves exact card ID |
| physical identity | digit value 0--24 | bit's digit is the assigned identity |
| complete physical world | one bit index | no bit denotes a marginal combination |
| ONTIC domains | unions of equality masks | surviving bits satisfy every domain |
| exact deck copies | 25 selected cap masks | every surviving bit respects residual multiplicity |
| license signed DNF | union of <=5 rectangle masks | negative atoms and clause correlation are exact |
| Source stage | row-active mask/version | disappeared Save rows are recomputed, not stale |
| hierarchy | bitwise POS/NEG/RULE/F/V | Violation suppresses Follow pointwise |
| Follow quantifier | absence of `base & ~F` | empty base separately returns false |
| Violation quantifier | presence of `base & V` | witness remains a complete world |
| historical rule proof | absence of counterexample per rule | synchronous stage recurrence is preserved |

### 6. Correctness invariant or proof sketch

Radix encoding is a bijection between `u in [0,U)` and four identity values.
Every domain and capacity mask is defined extensionally on this coordinate.
AND therefore leaves exactly assignments satisfying all factors. Rectangle
normalization is pointwise exact by the reviewed proof; unions retain DNF
alternatives and `POS & ~NEG` retains assertion/retraction. The hierarchy is
then evaluated per complete assignment before across-world quantification.

The shared-base theorem justifies reusing `base` within one selected call, not
across turns. The two-stage Source theorem justifies a bounded stage schedule,
not reuse of Source-sensitive classifier masks after disablement.

### 7. Executable-style pseudocode

```text
BUILD_BASE(dom[4], fixed_identity[50], axis_card[4]):
    require every axis_card is a distinct born Stable Card
    require every born non-axis domain is singleton or empty
    if any born domain is empty: return ZERO
    residual := standard_copies - histogram(fixed_identity outside axis_card)
    if any residual < 0: return ZERO
    b := VALID_UNIVERSE
    for j in 0..3:
        axis := ZERO
        for q in 0..24: axis |= value_mask[j,q] if q in dom[j]
        b &= axis
    for q in 0..24: b &= cap_mask[q, clamp(residual[q],0,4)]
    return b

EVAL_ROOT_STAGE(base, rows, source_active):
    pos[class,kind] := ZERO; neg[class,kind] := ZERO
    for each valid selected row r:
        cond := ZERO
        if row_source_ok(r, source_active):
            for rectangle t < rect_count[r]:
                m := VALID_UNIVERSE
                for j in 0..3: m &= AXIS_SUBSET_MASK(j, rect_mask[r,t,j])
                cond |= m
        target := pos if row.positive else neg
        target[row.classifier,row.kind] |= cond
    rule := pos & ~neg
    V := OR_class rule[class,VIOLATION]
    F := OR_class rule[class,FOLLOW] & ~V
    sat := any(base)
    follows := sat & !any(base & ~F)
    violates := any(base & V)
    return exact selected and historical rule summaries

SELECTED_CALL(input):
    validate A_fit and specialization preconditions
    base := BUILD_BASE(...)
    stage0 historical summaries := EVAL all eligible roots on base
    disabled := exact synchronous disable update(stage0)
    stage1 summaries := EVAL affected roots with disabled Sources
    current := EVAL current root with final Source mask
    return current outputs and exact retained Mistaken state
```

`AXIS_SUBSET_MASK` needs its own measured implementation. It may OR up to 25
precomputed equality masks, but the proposed fixed radix expander is cheaper:
for fast axis 3, rotate the 25-bit subset by `fast_axis_offset[w]` and repeat
its first seven bits to fill word `w`; for axes 0--2, OR the at-most-three
precomputed `segment_word_mask` entries whose `segment_id` bit is allowed.
Mask the final word. This is exact `O(W)` work per subset. Treating one 25-bit
descriptor as if it were already a world mask remains an invalid cost omission.

### 8. Worst-case and amortized time

Let `Q<=2B+1<=145` be root/stage evaluations before any proved unchanged-root
reuse, `L_s<=181`, `R_q<=5L_s<=905`, `K=4`, and `W=12,208`.

Base construction with the radix expander and capacity masks is `O((K+I)*W)`
word positions. Rectangle expansion/conjunction is
`O(sum_q R_q*K*W)`, plus row/classifier unions and reductions. For one maximum
root this leading rectangle term is `44,192,960` 32-bit word positions, each
with a small fixed expansion/intersection constant. Naively multiplying by 145
is too large to hide and is a central prototype falsification target.

The bound is independent of Decision DFS, Semantic Cells, witness DFS, and
history-dependent physical rebuilding. It is not independent of the number of
historical classifier rectangles. No amortized cross-turn result is proved;
rebuild is the safe baseline after each event/Repair.

### 9. Space and preprocessing complexity

- one base: 48,832 bytes per game;
- radix expansion plan, padded to three segments for axes 0--2:
  `3*W*3*(1+4)+W = 561,568` bytes shared;
- capacity masks: 6,104,000 bytes shared;
- maximum normalized rectangle payload per root: 14,480 bytes plus metadata;
- optional exhaustive-oracle digit table: 1,562,500 bytes as `uint8`, excluded
  from the proposed timed representation.

Materializing every root/rectangle world mask would be roughly
`905*48,832 ~= 44.2 MB` per root and is rejected. Chunked scratch buffers must
be included in peak memory. Static shared tables are offline preprocessing;
root descriptors, base build, invalidation, and classifier evaluation are
inside the timed boundary.

### 10. Dependence on history length and ambiguity

Within the proof-reviewed fragment, physical universe width is constant at
four axes and base construction does not grow with `B`. Historical classifier
work can still grow linearly up to 72 roots and two stages. Ambiguity changes
bit density but not dense scan work, which gives predictable worst-case control.
Outside the four-axis theorem, universe size is `25^n` and becomes unacceptable.

### 11. JAX representation and bounded control

Use static `uint32` tensors, masked final word, fixed loops/scans, chunked
broadcasts, and `lax` control. Validate `A_fit`, active card IDs, low-25-bit
masks, frame family, formulas, and emitted row shapes on device; specialization
failure must route only to another independently bounded exact kernel. No host
callback, dynamic set-bit list, compressed container, or data-dependent shape
is allowed. Backend support and performance for every chosen bit primitive
must be measured rather than inferred.

### 12. Batch behavior, memory, and expected divergence

`vmap` over games yields identical `W` and row capacities, so dense control is
regular even when bit density differs. At batch 128, one base per lane is about
6.25 MB, excluding descriptors and scratch. Whole-batch makespan, not divided
latency, is the metric. Chunking rectangles trades peak memory against launches
and loop work. Rows/root counts are masked but one maximum lane determines the
padded work unless a separately proved segmented schedule is integrated.

### 13. Incompatible assumptions and semantic gaps

- Bitmap papers assume rows already exist; HSM exact universe/base construction
  is required work.
- Arbitrary subset-to-world-mask construction has a nonzero cost.
- Up to 145 root/stage rectangle workloads may retain a large multiplier.
- Compressed WAH/Roaring/TEB representations have data-dependent containers,
  conversion, and branch behavior; none is the hard JAX fallback.
- The proof reductions cover only current-emitted `A_fit` plans and do not
  settle full conventions, future formula writers, or diagnostics.
- No timing evidence establishes even an isolated kernel result, much less a
  complete sub-second selected turn.

### 14. Counterexamples and adversarial tests

- Empty domain and negative residual-copy count: base empty, both outputs false.
- Full four-axis ambiguity with duplicate identities at exact copy limits.
- Same axis marginals but different joint capacity-feasible relations.
- Five clauses whose union correlation is lost by marginalization.
- Positive Follow paired with negative focused-clue Violation retraction.
- Source-sensitive Save row active in stage 0 and inactive in stage 1.
- All 72 roots, 181 rows, five nonempty rectangles each, disjoint enough to
  prevent descriptor deduplication.
- Deliberate malformed out-of-range active predicate and orphan unguarded
  relationship: specialization must reject.
- Heterogeneous batches at widths 1,2,4,8,... with one maximum row lane.

### 15. Proposed isolated prototype and differential oracle

Create `prototypes/hsm-realtime/c1-dense-relation/` with an original JAX
implementation, fixed-seed exhaustive reduced tests, captured-plan adapters,
and raw synchronized benchmarks. First prove radix/copy/rectangle/hierarchy
equivalence against a simple scalar enumerator for `n<=4`. Then run bounded
targeted differential queries against the read-only current HSM for each
convention family and both Mistaken stages. Benchmark complete root/stage work,
base build, descriptor normalization, transfers, compilation, batches, maximum
history, and fresh-process reruns. If maximum exceeds the gate, redesign root
aggregation or abandon the candidate; do not fall back to current nested DFS.

### 16. Verdict

`CONCEPTUAL`, strongest W2-2 survivor. It removes the three nested search axes
and gives fixed complete-world memory, but no runnable prototype exists and the
worst historical rectangle workload may still be unacceptable. It is not yet
`VIABLE`, sub-second, or semantically qualified beyond the narrow proof scope.

## C2 response: lossless Stable-Card/copy symmetry quotient

### 1. Formulation investigated

Determine whether physical copies, Stable Cards, or the four frontier axes can
be quotiented by exact automorphisms without losing selected-action semantics.
General graph canonization, transition-system bisimulation, CSP value
interchangeability, lex leaders, and conditional symmetries were assessed.

### 2. Analogous competitive-programming or algorithmic problems

- Canonical labeling of a colored relational graph.
- Orbit representatives under a permutation group.
- DFA/LTS minimization by partition refinement.
- Detecting interchangeable CSP values by equal constraint neighborhoods.
- Symmetry breaking with lexicographically minimal orbit representatives.
- For this narrow fragment, testing all `4! = 24` frontier-axis permutations
  against an exact fixed-capacity descriptor.

### 3. Opened primary-source links and ledger fragment

Primary-owned C2 artifacts are rows `w02-a2-031`--`045`:

- [Symmetry and Model Checking, CAV 1993](https://link.springer.com/content/pdf/10.1007/3-540-56922-7_38.pdf)
- [Exploiting Symmetry in Temporal Logic Model Checking](https://www.cs.cmu.edu/~emc/papers/Conference%20Papers/Exploiting%20Symmetry%20In%20Temporal%20Logic%20Model%20Checking.pdf)
- [Symmetry Reductions in Model Checking](https://www.cs.cmu.edu/~emc/papers/Conference%20Papers/Symmetry%20Reductions%20in%20Model%20Checking.pdf)
- [Practical Graph Isomorphism, II](https://arxiv.org/pdf/1301.1493v1)
- [Canonical Labeling of Graphs](https://ix.cs.uoregon.edu/~luks/CanLabel.pdf)
- [Conflict Anticipation in Search for Graph Automorphisms](https://arxiv.org/pdf/1208.6269)
- [bliss](https://users.aalto.fi/~tjunttil/bliss/)
- [Hopcroft automaton minimization](https://www.cs.cmu.edu/~cdm/resources/Hopcroft1971.pdf)
- [Stuttering/branching bisimulation](https://awijs.win.tue.nl/articles/CSR-15-06.pdf)
- [State-based branching bisimilarity](https://drops.dagstuhl.de/storage/00lipics/lipics-vol348-concur2025/html/LIPIcs.CONCUR.2025.18/LIPIcs.CONCUR.2025.18.html)
- [Complexity of Symmetry-Breaking Formulas](https://ix.cs.uoregon.edu/~luks/symmetry.pdf)
- [Automatic Detection of Variable and Value Symmetries](https://www.researchgate.net/publication/221633541_Automatic_Detection_of_Variable_and_Value_Symmetries)
- [Eliminating Interchangeable Values](https://cse.unl.edu/~choueiry/Documents/FreuderAAAI91.pdf)
- [Conditional Symmetry Breaking](https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/CP05CondSymm.pdf)
- [Symmetry in Constraint Programming](https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/GentPetriePugetFinalDraft.pdf)

Deep analyses are C2-D1--D4 in the deep memo.

### 4. Proposed algorithm and exact data structures

General-purpose `C2-COLOR-AUTOMORPHISM` is rejected from the hard path because
canonization has instance-sensitive search. The bounded survivor is a
conservative `C2-S4-DESCRIPTOR-AUTOMORPHISM` auxiliary for the reviewed
four-axis fragment:

```text
permutations[24,4]                # offline S4
descriptor := (
    ordered frontier validity/domains,
    fixed-card/copy residuals,
    for every root/stage/row: source, polarity, kind, classifier,
                              canonical sorted rectangle clauses,
    all output/historical rule coordinates)

valid_perm[p] := exact full descriptor equality after applying p to every axis
G := all valid permutations; reject if closure/equality checks fail
```

The normalized descriptor must preserve complete row metadata, not just the
physical base. Canonical clause/row sorting uses full values, never an unchecked
hash. Because conservative syntactic equality can miss extensional symmetries
without creating false ones, a failed equality simply leaves the identity
group.

For a proved group `G`, precompute one representative per orbit of the
390,625 assignments and retain multiplicity if any downstream count needs it.
Existence and universality of a `G`-invariant predicate may examine one
representative per orbit. Physical copy labels are not present: exact residual
multiplicity already quotients indistinguishable copies.

### 5. Bidirectional HSM mapping

| Symmetry object | HSM mapping | Required color/equality |
| --- | --- | --- |
| permuted vertex/axis | Stable Card frontier slot | ID, owner, slot, birth, validity |
| identity value | physical identity | suit/rank and deck multiplicity preserved |
| graph/relation edge | clue/action/Source/route/predicate incidence | edge type, order, root, boundary preserved |
| atomic proposition | license/classifier/historical output | polarity, kind, class, rule bit preserved |
| orbit | complete worlds related by valid permutation | feasibility and every output constant on orbit |
| representative | one exact complete world | stands for no world outside its orbit |
| quotient transition | event/update under permutation | Repair, reveal, draw, Source change commute |

Reverse mapping: every merged HSM state must have a witnessed automorphism or
bisimulation of the full observable structure. Equal domains or equal current
physical feasibility alone are insufficient.

### 6. Correctness invariant or proof sketch

If every `g in G` bijectively preserves the base, every pointwise final
classifier/historical rule function, and update transitions, those functions
are constant on each orbit. Existential and universal Boolean quantifiers over
the full set equal the same quantifiers over one representative per orbit.
This is the standard observable-preserving quotient argument.

Exact descriptor equality is a sufficient proof only because the descriptor
must already be proved extensionally complete for the specialized evaluator.
It is not a proof for the full HSM schema. Conservative false negatives affect
compression, not exactness. Unchecked fingerprints, equitable color classes,
or equal neighborhoods in an incomplete encoding are not proofs.

### 7. Executable-style pseudocode

```text
FIND_GROUP(desc):
    for p in S4:
        transformed := permute_every_axis_reference(desc,p)
        valid[p] := full_equal(canonical_sort(transformed),
                               canonical_sort(desc))
    assert identity valid
    assert composition/inverse closure of valid
    return valid

QUERY_WITH_QUOTIENT(base, classifier, G):
    assert base and classifier invariant under every g in G
    reps := precomputed_representative_mask[group_id(G)]
    qbase := base & reps
    sat := any(qbase)
    follows := sat & !any(qbase & ~classifier.follow)
    violates := any(qbase & classifier.violation)
    return follows, violates
```

There are only 30 subgroups of `S4`, so representative masks can be precomputed
if a checked 24-bit group signature maps exactly to one known subgroup. This
does not reduce the fixed dense word count unless the evaluator uses a safe
compressed representative schedule; padding to the identity group's 390,625
rows retains the original work.

### 8. Worst-case and amortized time

Full descriptor testing is `O(24*D_desc log D_desc)` if canonical sorting is
required, or `O(24*D_desc)` with a proved canonical row order. Orbit-map
construction can be offline for the 30 subgroups. General graph canonization
retains an instance-dependent individualization/refinement search; no bounded
small worst case was found. Partition refinement is `O(m log n)` only after an
explicit labeled transition graph of `m` edges and `n` states is built.

Worst case for the bounded S4 quotient is the identity group: no world or
classifier work is removed. Therefore it cannot improve the hard latency
envelope. No cross-turn amortization is safe after descriptor-changing events.

### 9. Space and preprocessing complexity

Store 24 permutations, 24 validity bits, full collision-free canonical
descriptor scratch, and optionally 30 representative masks of 48,832 bytes
each (about 1.47 MB shared). General colored-graph structures, partition queues,
search trails, and canonical certificates are rejected from the timed path.

### 10. Dependence on history length and ambiguity

Descriptor size includes all root/stage license rows and therefore can grow to
the fixed history capacities. Ambiguity is fixed at four axes in scope. As
history differentiates cards through actions, Sources, and predicates, the
group tends to split toward identity. Repair or new evidence invalidates the
group; no monotone-only refinement assumption is safe across turns.

### 11. JAX representation and bounded control

All 24 permutations can be tested with fixed gathers, lexicographic fixed-size
sorts, equality reductions, and a static subgroup lookup. Full equality follows
any hash. General nauty/bliss host calls, recursive canonization, dynamic
partitions, and condition-triggered recompilation are excluded.

### 12. Batch behavior, memory, and expected divergence

Testing 24 permutations is regular across lanes. Compression benefit is highly
heterogeneous: an identity-group lane nullifies representative-list padding
benefits for the batch. Shared subgroup tables are small; per-lane descriptors
and sort scratch dominate. Whole-batch makespan must include group detection.

### 13. Incompatible assumptions and semantic gaps

- Stable Cards are not interchangeable merely because their physical domains
  match; chronology, owner, clue incidence, routes, Sources, and licenses color
  them.
- Copy slots are already quotient-represented by multiplicity; relabeling them
  cannot remove further HSM search in the proposed universe.
- General canonical labeling and lex-leader construction have irregular or
  hard cases.
- Equitable partition/bisimulation requires a complete labeled transition
  structure whose construction may exceed the work saved.
- The narrow rectangle descriptor is not proved complete for future writers,
  normative D01--D20, or production diagnostics.

### 14. Counterexamples and adversarial tests

- Two equal-domain cards, only one named by a negative focused-clue license.
- Same physical base, different Source ownership or historical rule outputs.
- Same color histogram, non-isomorphic incidence structure.
- Equitable but non-orbit-equivalent graph cells.
- All four cards uniquely colored: identity group and zero compression.
- High-symmetry descriptor whose general canonicalizer explores a large search
  tree.
- Deliberate hash collision followed by unequal full descriptors.
- Source retraction or Repair that invalidates a previously valid swap.

### 15. Proposed isolated prototype and differential oracle

Create `prototypes/hsm-realtime/c2-s4-quotient/` only as an auxiliary probe.
Exhaustively compare full and orbit-representative quantifiers for randomized
reduced descriptors where valid groups are planted; mutate every semantic color
one at a time and require the group to split or the output to remain invariant.
Differentially compare captured current-emitted roots with and without the
quotient. Record group distribution, descriptor-build time, sort time, saved
worlds, batch makespan, and all-distinct maximum. Do not use general host
canonization on the timed path; it may be an offline oracle only.

### 16. Verdict

`CONCEPTUAL` auxiliary, `SCREENED OUT` as the core speed solution. The bounded
S4 test can be exact within the specialized descriptor, but the identity-group
case removes no work and general symmetry machinery has no acceptable hard
envelope. No runnable prototype or measured compression exists.

## Candidate funnel and recommendation to the next wave

| Candidate | Exactness screen | Hard-cost screen | Prototype state | Verdict |
| --- | --- | --- | --- | --- |
| B3 static four-level MDD | exact with full keys and exact leaves | unresolved multi-root/build/Apply work | none | `CONCEPTUAL` |
| B3 AOMDD | conditional on separator proof | no HSM width certificate | none | `CONCEPTUAL` |
| generic BDD/MDD compactness | false in general | exponential families | n/a | `SCREENED OUT` |
| C1 dense complete relation | preserves full physical correlation in reviewed fragment | fixed base, unresolved history/rectangle traffic | none | `CONCEPTUAL` |
| WAH/Roaring/TEB hard fallback | exact sets | variable containers/control and bad dense cases | n/a | `SCREENED OUT` |
| C2 bounded S4 automorphism | exact if descriptor-complete equality passes | identity group saves nothing | none | `CONCEPTUAL` auxiliary |
| general canonization/lex leader | exact only after full encoding/group proof | irregular/hard construction | n/a | `SCREENED OUT` core |

The next implementation wave should prototype `C1-DENSE-RELATION` first and
measure the complete all-root/two-stage rectangle path, not only base bitset
construction. A B3 reducer can be compared on the same exact truth tables; C2
should be attempted only after the dense path exposes repeated invariant
descriptors worth quotienting. Failure of C1 on maximum-history rectangle work
must trigger a new aggregation formulation, not an old nested-search fallback.
