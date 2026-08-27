# W2-3 findings: B4 frontier DP, B5 exact copy support, C7 separator joins

Access date: 2026-08-26. Owner: W2-3. Primary families: F15, F16, F17.

## Result first

No W2-3 candidate is `VIABLE`: this task did not build a prototype, run a
test, or measure latency. B4's forward/backward subset DP is the strongest
`CONCEPTUAL` physical kernel under the independently reviewed current-emitted
frontier and Cardinality restrictions. B5's capacitated flow is an exact
alternative and differential oracle for the same restricted kernel. Neither
compiles classifier coverage, accepted-history IR, Source/Mistaken updates, or
the full selected-action path. The independently reviewed all-false Decision
quotient already reduces the capacity-fit current-emitted terminal relation to
physical `x`; P1/P2 are kernels inside that relation, not proofs of the
surrounding compiler.

C7 is `SCREENED OUT` as the primary architecture because no complete bounded
HSM separator has been proved. Every successful source obtains its gain from a
small sufficient scalar/set key, an acyclic join tree, or an independence
property. Carrying observer, Source/Mistaken, route, priority, Decision,
physical-copy, and output correlations can make the separator the whole
problem.

Detailed source reconstructions and proofs are in
[`w2-3-deep.md`](w2-3-deep.md). The schema-valid source rows are in
[`w2-3-ledger.jsonl`](w2-3-ledger.jsonl).

## 1. Formulations investigated

### B4: exact small-frontier physical support

Compact only genuinely nonsingleton physical cards and partition them among 25
identities subject to domains and remaining deck multiplicities. Return exact
feasibility and each card-identity edge that occurs in a complete assignment.
The independently reviewed current source bound is `n<=8` for non-ONTIC
chronological frames and `n<=4` for ONTIC action frames. Current emitted
physical Cardinality rows are singleton-identity copy ceilings. Neither fact is
an intended-schema guarantee.

### B5: capacitated matching/GCC support

Build a card-to-identity integral flow, saturate all cards, and classify every
assignment arc supported by some saturating flow using the residual graph.
Compare compressed identity capacities with the current duplicated-copy-slot
matching formulation. Explicitly reject overlapping generalized rows that are
not one GCC.

### C7: exact two-half semantic/physical joins

Split a compiled exact factor relation and join partial rows on a separator that
is sufficient for every cross-half constraint and observable. Search for a
provably small key and static table bound. The investigation found useful exact
join machinery but no HSM separator theorem.

## 2. Analogous problems and transferable cores

| Formulation | Direct analogues | Transferable core | Assumption that cannot be imported silently |
| --- | --- | --- | --- |
| B4 | exact set partition; clique/group subset DP; Steiner terminal DP; fast subset convolution; inclusion-exclusion exact cover | covered-mask invariant, disjoint submask transitions, forward/backward support, canonical least-uncovered pivot | general HSM rows and semantic predicates do not reduce to one residual capacity per identity |
| B5 | all-different GAC; GCC flow; allowed edges in maximum matchings; Hall sets; residual SCCs | one integral witness plus exact alternating-cycle/path support; polynomial explicit-network ceiling | ordinary all-different is unit-capacity; one GCC does not encode arbitrary overlapping member/mask rows or semantic correlations |
| C7 | subset-sum MITM; anti-diagonal path join; disjoint-set transform; acyclic database semijoins; worst-case-optimal joins | enumerate exact half relations, carry a complete key, join without losing multiplicity, bound output and buffers | a projected or hashed key is not complete; HSM's factor graph is not proved acyclic or small-separator |

## 3. Opened source corpus and inspection evidence

### Corpus accounting after within-agent deduplication

| Metric | B4 | B5 | C7 | Total |
| --- | ---: | ---: | ---: | ---: |
| primary-assigned directly opened artifacts | 15 | 16 | 16 | 47 |
| deep analyses | 3 | 3 | 3 | 9 |
| supporting | 12 | 13 | 9 | 34 |
| screened out after substantive inspection | 0 | 0 | 4 | 4 |

All 47 IDs and canonical locators are unique. The protocol counting-unit raw
artifact count is 47 and the within-agent-deduplicated count is 47: same-work
HTML/PDF/search representations, publisher metadata, inaccessible pages, and
discovery summaries were excluded before they became artifacts rather than
being written as duplicate rows. Deep artifacts are a subset of opened totals.
No abstract-only or metadata-only source is counted. Cross-tagged sources 008,
009, and 015 have one primary owner and count once.

### Direct-inspection evidence table

| ID | Primary | Direct artifact and exact inspected anchor | Paraphrased finding and claim consequence |
| --- | --- | --- | --- |
| [001](https://atcoder.jp/contests/abc187/tasks/abc187_f) | B4 | ABC187 F statement/constraints | N<=18 exact partition task; reduced coverage-mask analogue |
| [002](https://atcoder.jp/contests/abc187/editorial/502?lang=ja) | B4 | official recurrence and O(3^N) paragraphs | valid-submask transition is exhaustive, not heuristic |
| [003](https://atcoder.jp/contests/abc332/tasks/abc332_e?lang=ja) | B4 | ABC332 E statement/constraints | every item belongs to exactly one labeled group |
| [004](https://atcoder.jp/contests/abc332/editorial/7916?lang=ja) | B4 | layered DP and O(D3^N) | identity-layer covered-mask shape transfers to P1 |
| [005](https://atcoder.jp/contests/abc318/tasks/abc318_d?lang=en) | B4 | ABC318 D statement/constraints | disjoint endpoint choices supply small exact adversaries |
| [006](https://atcoder.jp/contests/abc318/editorial/7081?lang=en) | B4 | lowest-unfinished pivot algorithm | canonical ordering removes duplicate paths without pruning models |
| [007](https://www.cs.helsinki.fi/u/mkhkoivi/publications/iwpec-2009.pdf) | B4 | Sec.2, Lemmas 1-2, eqs.(2)-(4), Theorems 1-2, pp.1-4 | bounded-block exact partitions and least-uncovered relevant-set ordering; deep D1 |
| [008](https://www.cs.helsinki.fi/u/mkhkoivi/publications/stoc-2007.pdf) | B4 | Sec.2, eqs.(3)-(14), Theorem 1, pp.3-5 | ranked transform gives ring-operation O(n^2 2^n), but needs subtraction; deep D2 |
| [009](https://www.cs.helsinki.fi/u/mkhkoivi/publications/sicomp-2009.pdf) | B4 | Sec.2, Lemma 2, partition theorem, pp.4-8 | exact cancellation/zeta transform; arithmetic premise blocks naive Boolean use; deep D3 |
| [010](https://www.cs.helsinki.fi/u/mkhkoivi/publications/stacs-2008.pdf) | B4 | abstract and Secs.1-2, pp.1-4 | trimming helps only if down-closure is provably small |
| [011](https://www.cs.helsinki.fi/u/mkhkoivi/publications/focs-2006.pdf) | B4 | main inclusion-exclusion recurrence, pp.1-6 | exact partition count can avoid explicit block order, but not support recovery |
| [012](https://web.vu.lt/mif/s.jukna/tropical/Dreyfus-Wagner.pdf) | B4 | decomposition equations, pp.1-5 | subset state composes only through an explicit shared vertex |
| [013](https://atcoder.jp/contests/dp/tasks/dp_u) | B4 | Educational DP U statement/constraints | N<=16 exact grouping is a reduced exhaustive test family |
| [014](https://arxiv.org/pdf/1304.1122) | B4 | transform algorithms, pp.1-12 | poset transforms require exact incidence algebra |
| [015](https://arxiv.org/pdf/0904.3251) | B4 | introduction and Theorem 1, pp.1-4 | permanent counting can cross-check reduced unit matching, not direct support |
| [016](https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf) | B5 | Theorem 1, Algorithms 1-2, pp.2-6 | edge support iff it belongs to a covering matching; deep D4 |
| [017](https://cdn.aaai.org/AAAI/1996/AAAI96-031.pdf) | B5 | Defs.1-2, Flow Integrality Thm.1, Prop.2, Thm.4, Corollaries 1-4, pp.3-7 | GCC tuple/flow bijection, residual filtering, and deletion repair; deep D5 |
| [018](https://www.cs.cmu.edu/~cdm/resources/Tarjan1972-sccs.pdf) | B5 | DFS/SCC algorithm, pp.1-8 | SCC is linear on host graph, but recursive layout is not JAX |
| [019](https://arxiv.org/pdf/1107.4711) | B5 | Algs.1-3, Thm.2.2, Prop.2.4, Def.2.5, Thm.2.7, §3, pp.2-8 | one matching plus alternating structure yields all allowed edges; deep D6 |
| [020](https://cs.uwaterloo.ca/~vanbeek/Publications/cp04b.pdf) | B5 | GCC algorithms and extended-GCC hardness, pp.2-10 | one capacitated network is tractable; richer overlaps are not automatic |
| [021](https://www.lirmm.fr/~bessiere/Site/stock/ijcai09-alldiff.pdf) | B5 | Hall/GCC decomposition theorems, pp.1-7 | solution-equivalent decomposition may lose GAC support strength |
| [022](https://www-users.york.ac.uk/peter.nightingale/gac-alldifferent.pdf) | B5 | algorithms/experiments, pp.2-18 | CPU empirical tradeoffs are not HSM hard bounds |
| [023](https://cquimper.github.io/publications/wordram.pdf) | B5 | bitset/SCC Algorithms 3-5, pp.2-9 | 25-value bitsets are attractive, but Word-RAM is not XLA evidence |
| [024](https://drops.dagstuhl.de/storage/00lipics/lipics-vol307-cp2024/LIPIcs.CP.2024.27/LIPIcs.CP.2024.27.pdf) | B5 | cost-GCC filtering theorem, pp.3-10 | additive-cost GCC remains flow only under its exact network model |
| [025](https://www.ijcai.org/proceedings/2018/0194.pdf) | B5 | Theorems 1-2, Algorithm 2, pp.2-6 | another exact residual/SCC implementation reference |
| [026](https://github.com/Gecode/gecode/blob/3e0e8ee76fb4ba01c53616dce02c0bb1a53f159e/gecode/int/distinct/dom.hpp) | B5 | pinned `dom.hpp` 467-688 and LICENSE | matching repair/control state is concrete but dynamic C++ is not reusable JAX |
| [027](https://github.com/chocoteam/choco-solver/blob/05e356a859cc3363453ae1cfc5d8f2118264f005/solver/src/main/java/org/chocosolver/solver/constraints/nary/alldifferent/algo/AlgoAllDiffAC.java) | B5 | pinned matching/SCC/filter methods and LICENSE | clean-room behavioral reference, not static implementation |
| [028](https://docs.minizinc.dev/en/stable/lib-globals-alldifferent.html) | B5 | Handbook 2.10 all-different headings | declarative relation is clear; no algorithmic bound |
| [029](https://docs.minizinc.dev/en/stable/lib-globals-counting.html) | B5 | Handbook 2.10 GCC headings | lower/upper occurrence vectors match GCC, not arbitrary HSM rows |
| [030](https://atcoder.jp/contests/dp/tasks/dp_o) | B5 | Educational DP O statement/constraints | small perfect-matching counts form a reduced oracle family |
| [031](https://arxiv.org/pdf/cs/0105015) | B5 | Hall/matching/GAC survey, pp.2-15 | reconciles exact support terminology; not performance evidence |
| [032](https://atcoder.jp/contests/abc184/tasks/abc184_f) | C7 | ABC184 F statement/constraints | scalar-sum separator makes classical MITM possible |
| [033](https://atcoder.jp/contests/abc184/editorial/354) | C7 | half enumeration/sorted join | square-root exponent depends on complete scalar key |
| [034](https://atcoder.jp/contests/abc271/tasks/abc271_f?lang=ja) | C7 | ABC271 F statement/constraints | every path has a unique anti-diagonal separator cell |
| [035](https://atcoder.jp/contests/abc271/editorial/4941) | C7 | anti-diagonal proof and O(N2^N) | cell plus XOR is necessary/sufficient join key; deep D7 |
| [036](https://atcoder.jp/contests/abc326/tasks/abc326_f) | C7 | ABC326 F statement/constructive output | MITM must retain witness choices, not only existence |
| [037](https://atcoder.jp/contests/abc326/editorial/7543) | C7 | axis reduction and sum dictionaries | representative dedup is safe only because one witness suffices |
| [038](https://arxiv.org/pdf/0904.3093) | C7 | Sec.2, Theorem 1, pp.3-8 | transformed Disjoint Sum needs a complete set-compatibility predicate; deep D8 |
| [039](https://arxiv.org/pdf/1303.0609) | C7 | Theorems 1.3-1.4, pp.2-13 | worst-case randomized dissection has explicit memory/parallel premises |
| [040](https://www.joux.biz/publications/Knapsacks.pdf) | C7 | sorted-list/representation algorithms, pp.3-13 | improved exponent relies on numeric representation multiplicity; screened out |
| [041](https://eprint.iacr.org/2011/474.pdf) | C7 | overlap/modular filters, pp.2-20 | probabilistic representations can miss unique HSM explanations; screened out |
| [042](https://eprint.iacr.org/2012/217.pdf) | C7 | execution-matrix independence, pp.3-18 | bicomposite row/column independence is absent; screened out |
| [043](https://drops.dagstuhl.de/storage/00lipics/lipics-vol030-stacs2015/LIPIcs.STACS.2015.48/LIPIcs.STACS.2015.48.pdf) | C7 | Theorem 1/Sec.3, pp.48-57 | bounded concentration is an unproved average-structure premise; screened out |
| [044](https://pages.cs.wisc.edu/~chrisre/papers/paper49.Ngo.pdf) | C7 | Sec.2, Theorem 3.1/Example 2, pp.3-6 | exact join work can be output/fractional-cover sized |
| [045](https://www.researchgate.net/profile/Mihalis-Yannakakis/publication/200034379_Algorithms_for_Acyclic_Database_Schemes/links/5745c2a708ae9f741b430b62/Algorithms-for-Acyclic-Database-Schemes.pdf) | C7 | Properties 1-4, Lemmas 4.1-4.3, Theorem 4.1, pp.84-88 | running-intersection enables lossless reduction with a polynomial input/output bound, not a cited linear bound; deep D9 |
| [046](https://arxiv.org/pdf/1210.0481) | C7 | Algorithms 1-5/Theorem 4.2, pp.2-8 | variable-oriented multiway join avoids some intermediates, not result size |
| [047](https://arxiv.org/pdf/1711.03860) | C7 | upper/lower bounds, pp.4-16 | tight join result can be exponentially larger than factors |

### Query-family log and exclusions

| Query family | Distinct accepted artifacts | What the query family resolved |
| --- | ---: | --- |
| official subset-partition contest statements/editorials | 6 | direct O(3^n), layered masks, and canonical pivots |
| exact cover, zeta/Moebius, subset convolution, permanent | 7 | algebraic alternatives and cancellation requirements |
| bounded-cardinality and terminal-subset DP | 2 | small-frontier structural parameters |
| Regin all-different/GCC and allowed-edge descendants | 8 | exact feasibility/support theorems and scope |
| Hall/decomposition/Word-RAM/solver implementations | 8 | support strength, bit layouts, and implementation hazards |
| official MITM contest statements/editorials | 6 | complete scalar/frontier keys and witness retention |
| subset-sum representation/dissection/concentration | 5 | time-memory improvements and incompatible probability premises |
| acyclic and worst-case-optimal relational joins | 5 | separator completeness, output-size and cyclic-join risk |

Search snippets, Wikipedia, DBLP-only records, duplicate arXiv/DOI/PDF forms,
an inaccessible SIAM full text, and a scanned Horowitz--Sahni PDF whose text
anchors could not be recovered were discovery aids only and were excluded.
Later synonymous queries in subset-sum cryptanalysis mostly returned the same
Schroeppel--Shamir/Howgrave--Graham--Joux lineage; the search was redirected to
join theory and official constructive MITM problems rather than padding it.

## 4. Proposed algorithms and data structures

### P1: frontier subset support

```text
Input status:
  frontier_bound_ok, row_family_ok, capacity_ok
State:
  card_id[8], frontier_valid[8], domain25[8]
  singleton_used[25], residual[25], allows[25] as uint8 masks
  valid_subset[25,256], F[26,256], B[26,256]
Output:
  sat, support[8,25], explicit status flags
```

Compaction scans all valid cards, accounts singleton domains, and fails
explicitly if a multiplicity is exceeded. `valid_subset[q,T]` is true iff `T`
is contained in identity `q`'s allowed-card mask and its population does not
exceed residual copies. Forward and backward covered-mask tables establish
complete support paths.

### P2: capacitated-flow cross-check/general GCC

Use fixed source/card/identity/sink vertices, explicit forward/reverse edges,
one deterministic saturating flow, a closed-circulation residual graph, and
SCC/reachability support. At `n=8`, use at most 35 vertices and 233 forward
edges. Keep parent state immutable or use a bounded exact trail for branch
repair. P2 should initially be an independent oracle, not a simultaneous
production dependency.

### P3: separator join

No retained complete design. A legitimate future P3 must first compile a
factor hypergraph, exhibit a join tree or bounded separator, encode the full
separator collision-free, and derive maximum table/output sizes. Only then can
fixed sort/segment/gather kernels be proposed.

## 5. Bidirectional mapping to exact HSM

| Candidate object | HSM object | Reverse-map obligation |
| --- | --- | --- |
| frontier bit | nonsingleton valid Stable Card in one exact frame | compaction preserves Stable Card identity and coordinate |
| identity bucket / flow sink | one of 25 rank-suit identities and its residual standard copies | every active Cardinality row is exactly represented or rejected |
| DP path / saturating integral flow | complete physical identity assignment | lift/project bijection with 50 copy slots |
| supported transition/arc | `(card,identity)` in some complete physical witness | never Cartesian-product independently supported edges |
| half relation row | one exact partial semantic/physical model | contains every local constraint and output contribution |
| separator key | all variables/facts read by both halves | equality/compatibility is necessary and sufficient, collision-free |
| table invalidation version | generation, observer, evidence, history, Source/Repair ownership | widening/retraction and sibling restoration cannot reuse stale rows |

P1/P2 do not represent observer-relative clue interpretation, Applications,
Connections, Sources, Mistaken Action, convention hierarchy, Decision/Guard
logic, or selected Follow/Violation. Their seam is only the physical witness
predicate inside one already correlated solver residual.

## 6. Correctness invariants and proof sketches

### P1

Invariant after identity `q`: `F[q,U]` iff exactly cards `U` can be assigned
among identities `<q` without violating domains or residual capacities. The
transition is exhaustive over identity `q`'s card subset. Induction proves the
invariant. Backward state is symmetric. A transition marks `(c,q)` only when a
forward prefix and backward suffix cover disjoint complements, so it is on a
complete assignment path.

Quotienting physical copy slots is exact for standard identity capacities:
every identity assignment using at most `r[q]` copies can be injected into the
remaining slots; every slot matching projects to one identity assignment.

### P2

Integral saturating flow and identity assignment are bijective. Closing the
flow with `t->s` creates a feasible circulation. An unused arc belongs to some
feasible integral circulation iff adding it can be balanced along a residual
cycle; used arcs already have support. SCC/reachability therefore gives exact
support. Slot expansion is a conservative independent proof route.

### P3

Only a factor-separation theorem suffices: every factor is wholly in
`L union K` or `R union K`, and every observable combines from exact half
summaries. Then existentially joining equal `K` assignments is logically
equivalent to the full relation. No such theorem is yet proved for HSM.

## 7. Pseudocode

```text
prepare_frontier(frame):
  residual = standard_multiplicity
  frontier = []
  for each valid card in deterministic order:
    if domain is singleton:
      residual[identity] -= 1
    else:
      append card to frontier
  capacity_ok = all residual >= 0
  frontier_bound_ok = len(frontier) <= 8 (or ONTIC <= 4)
  row_family_ok = every active physical row is the reviewed standard copy row
  return padded frontier, residual, flags

subset_support(frontier,residual):
  build allows[q] and valid_subset[q,T]
  F = false; F[0,0] = true
  for q in 0..24:
    for U in subsets(ALL):
      for T in submasks(ALL xor U):
        F[q+1,U|T] |= F[q,U] & valid_subset[q,T]
  B = symmetric reverse recurrence
  support = false
  for q,U,T in the same fixed transition schedule:
    ok = F[q,U] & valid_subset[q,T] & B[q+1,ALL xor (U|T)]
    support[c,q] |= ok for each c in T
  return F[25,ALL], support

flow_support(frontier,residual):
  build fixed capacitated network
  run at most n deterministic augmentations
  if flow_value != n: return unsat, empty
  close circulation; build residual graph
  compute bounded exact SCC/reachability
  mark used assignment arcs and unused arcs on residual cycles
  return sat, identity-level support
```

## 8. Worst-case and amortized time

| Component | Worst-case scalar work | Amortized claim |
| --- | --- | --- |
| P1 DP | `O(I*n*3^n)` support work, `n<=8`; 164,025 base transitions at n=8 | none; recompute after any relevant domain/residual change unless full version key matches |
| P1 state preparation | at least `O(CI+Z_logical)` for domains/active rows if not already materialized | no work may be hidden outside timed boundary |
| P2 feasibility | `O(n(V+E))` with at most n augmentations | repair may be cheap on friendly deltas, but adversarial deletion can force full repair each update |
| P2 support | `O(V+E)` with a proper SCC, or `O(VE)` for simple fixed relaxation | no safe amortized bound across widening, Repair, observer or sibling changes established |
| P3 MITM | `O(b^l+b^r+join)` only after a complete split; table/output can attain product bounds | dirty-half reuse only when complete dependency key is unchanged |

These are component bounds. They do not bound plan preparation, chronological
Knowledge, Sources/Mistaken, classifier-factor compilation, incremental
history maintenance, or all selected counterexample folds. There is no
sub-second claim.

## 9. Space, preprocessing, and invalidation

P1 stores about 52*256 Boolean forward/backward entries plus valid transitions,
domains and support. A fully dense `[25,256,256]` transition tensor is avoidable;
precompute a fixed 3^8 schedule of `(U,T)` pairs and mask by actual frontier.
Static popcounts/submask schedules may be compiled before gameplay.

P2 stores at most 35 frontier-network vertices and 233 forward arcs plus reverse
arcs at `n=8`; full-axis fallback maxima are 77 and 1,325. Queue and trail
capacities must be explicit. Any overflow is a semantic status, not Python
allocation or recompilation.

P1/P2 caches require exact versions for generation, observer/evidence frame,
Stable Card set, domains, all row gates, and residual copies. Birth/reveal/
remove, Source/Guard change, Repair, or singleton/frontier migration invalidates
the corresponding materialization. P3 additionally keys both half factors and
the full separator schema/order.

## 10. Dependence on history and ambiguity

P1/P2 kernel work depends on current frontier ambiguity `n`, not directly on
turn index or `H`. That is useful for both Turn 0 and late turns, but the work
needed to reconstruct each historical frame and correlated solver residual can
still grow with `H`. Reinvoking P1 under `J_D*Q_max*N_W` does not remove the
nested multiplier, although its small hard ceiling may reduce one factor.

At maximum reviewed physical ambiguity, P1 remains bounded by `n=8`. Semantic
ambiguity remains potentially large through non-BRANCH Decisions, route
correlations, Source states and authority questions. C7 table size depends on
that unresolved ambiguity and separator width, not merely `n`.

## 11. Static-shape JAX representation

- Use fixed `[batch,25,256]` Boolean tables, uint8 frontier masks, uint32
  identity-domain masks, and fixed transition indices for P1.
- Implement identity and transition loops with `lax.scan`/bounded loops; no
  Python loops or data-shaped compilation on the timed path.
- For P2, use fixed edge arrays and deterministic bounded relaxation/augment
  passes. Avoid recursive DFS, host graph libraries, and dynamic adjacency.
- Status flags for malformed rows/frontier overflow are device values. An exact
  bounded route must consume them; host callback fallback is not acceptable.
- For any P3, use fixed sortable keys, deterministic radix/sort capacity,
  segment reductions that retain exact multiplicity, and collision-free packed
  fields. Probabilistic hashes are forbidden.
- Synchronize complete outputs for timing. Compilation can be excluded only if
  all shapes/topologies are precompiled and later turns cannot recompile.

## 12. Batch behavior, memory, and divergence

P1 is regular: every lane can pay the `n_max=8` schedule while actual frontier
bits are masked. This favors `vmap` and predictable memory; ONTIC-only batches
could use a separately precompiled `n_max=4` bucket only if routing overhead is
inside the timed boundary and no new shape appears.

P2 lanes vary in augment/repair depth. Fixed maximum passes avoid host control
but waste work on easy lanes; masked `while_loop` still has whole-batch
termination behavior. Report whole-batch makespan and throughput, never divided
latency as a measured turn latency.

P3 is vulnerable to heterogeneous table population and sort occupancy. Padding
to the maximum can dominate memory, while dynamic buckets can add routing and
compilation variants. No production-relevant batch width is yet demonstrated.

## 13. Incompatible assumptions and semantic gaps

- Reviewed current physical row restrictions do not settle intended/general
  Cardinality semantics or D01--D20 authority.
- The reviewed physical-only quotient removes the Decision axis by dormancy,
  not fusion. P1/P2 consume one physical residual and cannot independently
  compile classifier coverage, history, or safe incremental invalidation.
- All-different/GCC GAC is exact only for that global constraint, not for the
  conjunction with routes, Sources, convention priority, or output predicates.
- Fast subset transforms need exact ring arithmetic; Boolean substitution or
  fixed-width overflow can change satisfiability.
- Randomized subset-sum representations, concentration assumptions and hash
  collisions violate exact HSM requirements.
- Acyclic-join and MITM theorems require a complete factor/separator proof; HSM
  has no reviewed bounded separator.
- Current-emitted branch collapse and `M_sv_guarded=0` do not prove the
  residual joint relation tractable or bound the full selected-action path.

## 14. Counterexamples and adversarial tests

1. Singleton counts already exceed an identity's deck multiplicity.
2. Every card-identity edge is individually legal, but a Hall-tight subset is
   infeasible.
3. Two edges are each supported but cannot co-occur; Cartesian mask product
   invents a world.
4. A lower-bound, multi-identity-mask, proper-member, Guarded, or Source-gated
   Cardinality row reaches the physical kernel.
5. A selected ONTIC frame and historical non-ONTIC frame use the maximum four
   and eight frontiers respectively; actor equals and differs from observer.
6. Delete a used flow edge; then insert an unused edge that changes support
   without breaking the retained witness.
7. Mutate P2 in one Decision child and restore the parent before a sibling.
8. Source retraction widens a domain after a cached deletion-only result.
9. Two half rows have identical physical counts/application projection but
   differ in a Source needed by the other half.
10. A correlated Connection route crosses the proposed separator twice.
11. Exact half tables are maximally concentrated under one key, causing a
    Cartesian join.
12. Batch lanes mix empty, singleton, Hall-tight, full-domain, malformed-row,
    and frontier-overflow states.

## 15. Proposed prototype and differential-oracle plan

If promoted by the coordinator, create a uniquely owned prototype directory
for P1 containing a pure exhaustive reference, an original JAX fixed-shape
implementation, fixed-seed property tests, raw benchmark output, and explicit
modeled/unmodeled semantics. Add P2 as an independently implemented oracle:

1. Exhaust every reduced domain/capacity instance through `n<=6` and compare
   brute assignments, P1, P2, and slot-expanded matching.
2. Randomize full `I=25,n=8` domains and residuals, including Hall-tight cases.
3. Capture bounded current plans and compare feasibility/support with the
   read-only production matcher under resource guardrails.
4. Assert explicit rejection for every generalized-row counterexample and
   frontier overflow; do not silently approximate.
5. Prove or differentially validate Stable Card compaction and identity-copy
   quotienting.
6. Only after a complete exact physical-relation and classifier design exists,
   with accepted-history/invalidation semantics,
   integrate P1 into
   every physical query channel and time the whole selected-action path.
7. Benchmark fresh-process compile/first/warm execution and batches
   `1,2,4,8,...`, including maximum-history and heterogeneous adversaries.

No prototype should attempt P3 until it emits a machine-checkable factor graph,
complete separator fields, and hard table bounds. An MITM microbenchmark would
not answer the primary question.

## 16. Funnel verdicts

| Candidate/family | Verdict | Reason |
| --- | --- | --- |
| P1 forward/backward frontier subset support | `CONCEPTUAL` | exact and sharply bounded for the reviewed current physical fragment, but unprototyped and only one nested kernel |
| P2 capacitated flow/residual support | `CONCEPTUAL` | exact polynomial alternative/oracle for one GCC; static JAX and integration untested |
| ring subset convolution/inclusion-exclusion as primary P1 | `SCREENED OUT` | unnecessary exact-arithmetic/cancellation risk at n<=8 and harder support recovery |
| generic overlapping-cardinality flow | `SCREENED OUT` | arbitrary member/mask overlaps are not one GCC and may require a larger exact CSP |
| randomized representation/dissection/concentration MITM | `SCREENED OUT` | probabilistic loss/average structure violates exact adversarial contract |
| P3 whole-HSM separator MITM | `SCREENED OUT` as primary, internal tool only | no complete bounded separator or table/output ceiling; likely retains the whole joint relation |

The next algorithmic decision should therefore be whether a full exact relation
compiler can expose P1 as a bounded terminal physical factor while eliminating
the current outer enumeration. Improving matching alone is not success.
