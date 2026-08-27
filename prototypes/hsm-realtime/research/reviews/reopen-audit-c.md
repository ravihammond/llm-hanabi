# Coverage-gap direct-source reopen audit C

Audit date: 2026-08-26

## Scope and decision rule

This is an independent audit of the frozen fragments
`wave-1/w1-2-ledger.jsonl` and `wave-2/w2-3-ledger.jsonl` and their resolving
deep memos. I directly reopened:

- all 12 W1-2 `deep` artifacts;
- all 9 W2-3 `deep` artifacts;
- seven deterministic `supporting` samples; and
- four deterministic `screened-out` samples.

The non-deep sample rule was fixed before reopening. For supporting evidence I
selected the lowest ID in each primary formulation stratum represented by these
fragments (`B1`, `B6`, `C6`, `B4`, `B5`, and `C7`) and added the pinned MiniSat
upstream-source row as the implementation stratum. This selected
`w01-a2-001`, `w01-a2-002`, `w01-a2-017`, `w01-a2-033`, `w02-a3-001`,
`w02-a3-018`, and `w02-a3-032`. For screened evidence I selected the two
lowest IDs in each represented screened stratum, `C6` and `C7`: `w01-a2-038`,
`w01-a2-039`, `w02-a3-040`, and `w02-a3-041`. The sample exceeds both requested
minima.

I counted only a complete paper, proceedings article, official statement or
editorial, authoritative book, or pinned upstream file that I opened directly.
Search snippets, bibliography records, and abstract-only pages were not used as
substantive evidence. When the browser PDF reader failed, I fetched the exact
PDF by direct HTTP and inspected the returned artifact locally. In particular,
the St Andrews, J-STAGE, and polymorphic-inline-cache PDFs were complete PDF
responses. `w01-a2-017` and `w01-a2-039` instead need replacement locators
because their frozen URLs no longer expose their papers.

Verdicts have the protocol's conservative count semantics:

- `PASS`: the row remains one accepted opened artifact; a deep row remains one
  accepted deep artifact. Count effect `0`.
- `REVISE`: the underlying work is substantive, relevant, and recoverable, but
  the frozen row or deep memo fails an exact identity, anchor, licence, or claim
  contract. Subtract one opened artifact, and one deep artifact for a deep row,
  until the stated correction is integrated; then restore it.
- `REMOVE`: the artifact cannot count after a metadata-only or memo correction.

Canonical locators were also compared across both complete fragments. I found
no within-fragment or cross-fragment duplicate canonical locator. This audit did
not edit either ledger, either deep memo, any prototype, or any report.

## Count result

| Fragment and disposition | Audited | PASS | REVISE | REMOVE |
| --- | ---: | ---: | ---: | ---: |
| W1-2 deep | 12 | 7 | 5 | 0 |
| W1-2 supporting sample | 4 | 1 | 3 | 0 |
| W1-2 screened sample | 2 | 1 | 1 | 0 |
| W2-3 deep | 9 | 4 | 5 | 0 |
| W2-3 supporting sample | 3 | 3 | 0 | 0 |
| W2-3 screened sample | 2 | 2 | 0 | 0 |
| **Total** | **32** | **18** | **14** | **0** |

Pending correction, this audited slice contributes 18 reviewer-verified opened
artifacts, of which 11 are deep. Applying all exact corrections below restores
all 32 opened artifacts and all 21 deep artifacts. No permanent removal or
duplicate-count effect was found. These totals concern only the audited slice,
not the merged corpus.

## W1-2 deep artifacts

### w01-a2-006 — REVISE

- Reopened: [author-hosted full paper](https://ofers.dds.technion.ac.il/publications/sat14.pdf).
  It is the original SAT 2014 article by Nadel, Ryvchin, and Strichman.
- Identity: the frozen `canonical_locator` incorrectly repeats the author-copy
  URL. The stable work identity is
  [DOI 10.1007/978-3-319-09284-3_16](https://doi.org/10.1007/978-3-319-09284-3_16).
- Anchor failure: Algorithms 1--2 are preprocessing and variable elimination;
  they are not the T2P recovery algorithm emphasized by the row and memo. The
  relevant source is §3, Invariants 1--3, Algorithms 3--6, especially Algorithm
  5 `UndoAssumptions` and Algorithm 6's integration. Algorithm 5 traverses the
  resolution graph from invalid assumptions, creates dependency-guarded
  pervasive clauses, and restores subsumed clauses.
- Claim/mapping/memo: the generation/authority dependency warning and Repair
  counterexample are appropriate, but the recovered algorithm is too abstract
  to meet the deep-anchor contract without those concrete structures. The
  paper gives no conflict or retained-arena bound, as the memo correctly says.
- Licence: no open reuse licence was stated in the opened author copy.
- Exact correction: set `canonical_locator` to the DOI; replace the ledger and
  D1 anchors with `§3, Invariants 1--3, Algorithms 3--6, especially Algorithms
  5--6, printed pp. 5--10`; add the resolution-DAG, temporary-clause,
  `SubsumedClauses`, breadth-first invalid-assumption, T2P, and restoration
  state to D1's recovered algorithm. Count effect: `-1` opened, `-1` deep until
  corrected.

### w01-a2-008 — PASS

- Reopened: [author-group full paper](https://fmv.jku.at/papers/FazekasBiereScholl-SAT19.pdf);
  canonical DOI and work identity agree.
- Anchor/claim: §§3--4, Figure 5, Example 1, and Propositions 2--4 support the
  unsound-addition example, reconstruction stack, cleanliness conditions, and
  equisatisfiability/equivalence claims.
- Scope/mapping/memo: the memo correctly makes reconstruction observable for
  HSM labels and supported domains, distinguishes source-theory conditions from
  HSM widening and retraction, supplies a route-label counterexample, and gives
  no unsupported latency bound. Its deep path resolves.
- Licence: no open reuse licence is stated in the opened manuscript. Count
  effect: `0`.

### w01-a2-014 — REVISE

- Reopened: [Springer full article](https://link.springer.com/article/10.1007/s10601-026-09390-9),
  an original CC BY 4.0 paper with matching DOI and identity.
- Anchor/claim failure: §§2--4 support explanation clauses and LCG architecture,
  and §6/Table 1 supports reported family-specific performance and proof-system
  discussion. The frozen row and D3 instead say the paper establishes “proof
  strength” with “families with exponential separations/gains.” The inspected
  paper discusses exponentially many partial sums and empirical/factorial
  examples, but does not present the claimed formal exponential-separation
  theorem.
- Scope/mapping/memo: the exact-reason invariant, Hall-style HSM counterexample,
  finite-arena requirements, and lack of a general polynomial bound are sound.
- Exact correction: anchor the architecture to §§2--4 and the comparative
  evidence to §6/Table 1; replace the exponential-separation language in both
  the row and D3 with “reports large, problem-family-specific empirical and
  explanatory-language gains, without a universal polynomial guarantee.”
  Retain CC BY 4.0. Count effect: `-1` opened, `-1` deep until corrected.

### w01-a2-018 — PASS

- Reopened: [institutional full PDF](https://research-repository.st-andrews.ac.uk/bitstream/10023/4132/1/Gent13a.pdf);
  DOI and article identity agree.
- Anchor/claim: Procedure 3, Theorems 10, 12, and 13, and Proposition 14 prove
  the circular-watch correctness and the `2N-2` per-list/per-branch scan bound
  under downward DFS and monotone acceptability.
- Scope/mapping/memo: the memo explicitly limits transfer to one local support
  list, preserves HSM widening/re-enable incompatibility, and does not turn the
  bound into a total search-tree or complete-HSM bound. Counterexample, caps,
  JAX layout, and consequence are present; its deep path resolves.
- Licence: the repository copy displays AI Access copyright/all rights
  reserved, consistent with the row. Count effect: `0`.

### w01-a2-022 — PASS

- Reopened: [author-hosted full PDF](https://www.lirmm.fr/~bessiere/Site/stock/aij05-ac2001.pdf);
  canonical DOI and identity agree.
- Anchor/claim: Figure 3 and Theorems 2--3 establish `Last` residues,
  equivalence to AC-3, `O(ed^2)` time, and `O(ed)` space.
- Scope/mapping/memo: binary constraints, shrink-only domains, stable ordering,
  and local-arc-consistency incompleteness are retained. D5 explicitly rejects
  stale residues after HSM widening and supplies caps/JAX implications. Its
  deep path resolves.
- Licence: no open reuse licence is stated in the opened copy. Count effect:
  `0`.

### w01-a2-025 — PASS

- Reopened: [arXiv full article](https://arxiv.org/html/1604.06641); canonical
  arXiv work identity agrees.
- Anchor/claim: §5's Algorithm 1 (`RSparseBitSet`) and §6's Algorithm 2
  (`Compact-Table`) support the `currTable` valid-tuple invariant, mask
  intersections, and exact support filtering for one extensional table.
- Scope/mapping/memo: the row and D6 preserve the positive-table premise,
  possible exponential materialization, local-versus-global distinction, HSM
  correlation counterexample, fixed word arrays, and batch consequences. Its
  deep path resolves.
- Licence: arXiv distribution terms were observed; no software licence is
  inferred. Count effect: `0`.

### w01-a2-034 — REVISE

- Reopened: the frozen UT-hosted PDF is a complete copy of *Partial Evaluation
  and Automatic Program Generation*, not a metadata page.
- Identity/authority failure: both locator fields point to a non-owner course
  mirror despite an [author-maintained book page](https://www.itu.dk/~sestoft/pebook/)
  and [author-hosted PDF](https://www.itu.dk/~sestoft/pebook/jonesgomardsestoft.pdf).
  The published authors are Neil D. Jones, Carsten K. Gomard, and Peter Sestoft;
  the stable print identity is ISBN 0-13-020249-5.
- Anchor/claim: Chapters 4--8 support offline binding-time analysis,
  specialization, termination/generalization, memoization/polyvariance, the
  semantic equation, and code-growth risk. The HSM collision/exhaustiveness
  counterexample and absence of a class-count or runtime bound are appropriate.
- Licence: the book is copyrighted; no open reuse licence is stated.
- Exact correction: use the author PDF as `locator`, the author-maintained book
  page as `canonical_locator`, record the three authors and ISBN in `notes`, and
  update D7's source link. No substantive claim change is required. Count
  effect: `-1` opened, `-1` deep until corrected.

### w01-a2-036 — REVISE

- Reopened: [institutional technical-report PDF](https://projectsweb.cs.washington.edu/research/projects/unisw/DynComp/www/Papers/tr-97-03-03.pdf);
  title, authors, and canonical journal DOI agree.
- Anchor failure: D8 says “its limitations section” states both exponential
  binding-time analysis and static-structure restrictions. The source has no
  single section supporting that phrasing. Relevant locations are §5.3,
  printed pp. 7--8, for partially static data and unsafe assertions; §7.5,
  p. 16, for potentially exponential linearization; §8.3, p. 18, for stated
  weaknesses; and §9, p. 19, for the comparison that calls DyC's
  intraprocedural analysis exponential.
- Scope/mapping/memo: dynamic code generation, caches/polyvariance, exact key
  and invalidation warning, JAX incompatibility, and absence of a bounded exact
  fallback are supported.
- Licence: no reuse licence is stated in the opened report.
- Exact correction: replace the row's generic `Secs. 3-8 and Sec. 9 limits`
  anchor and D8's “limitations section” sentence with the precise locations
  above; distinguish exponential code linearization from the separate
  exponential-analysis comparison. Count effect: `-1` opened, `-1` deep until
  corrected.

### w01-a2-048 — REVISE

- Reopened: [arXiv v2 full article](https://arxiv.org/html/2606.30854v2);
  identity and CC BY 4.0 record agree.
- Anchor failure: “v2 Secs. 2--5, main theorems” is not an exact deep anchor and
  omits the paper's crucial effects boundary. The relevant locations are §5.2
  Theorem 5.5 (PDF p. 16/printed p. 17); §5.3 Lemma 5.7 and Theorems 5.8 and
  5.10 (PDF p. 17/printed p. 18); §6.1's unrestricted-reference counterexample
  (PDF pp. 17--18/printed pp. 18--19); and §§6.2--6.3's restricted second-stage
  reference result (printed pp. 19--22).
- Scope/mapping/memo: contextual equivalence, route-by-route HSM observable
  equality, static `lax.switch` outline, JAX-effect mismatch, and no performance
  inference are otherwise careful.
- Exact correction: replace the ledger and D9 source anchors with the locations
  above and state explicitly that the base theorem is for the paper's pure
  calculus, unrestricted first-stage stores break erasure, and the restricted
  reference calculus restores the result. Count effect: `-1` opened, `-1` deep
  until corrected.

### w01-a2-049 — PASS

- Reopened: [full original STOC paper](http://www.khoury.northeastern.edu/home/lieber/courses/csg260/f06/materials/papers/max-sat/p216-schaefer.pdf)
  on an academic host; canonical ACM DOI and identity agree.
- Anchor/claim: the introduction, Theorem 2.1, and the one-in-three example on
  printed pp. 216--218 support the fixed-relation dichotomy and the warning that
  positive-looking syntax does not establish tractability.
- Scope/mapping/memo: D10 distinguishes asymptotic Boolean CSP families from
  fixed-capacity, finite-domain HSM, gives a downward-family counterexample,
  retains audited caps, and makes its candidate consequence conditional. Its
  section-fragment deep path resolves.
- Licence: ACM copyright is visible; no open reuse licence is stated. Count
  effect: `0`.

### w01-a2-050 — PASS

- Reopened: [institutional full paper](https://www.seas.upenn.edu/~cis5110/Dowling-Gallier-Horn-sat.pdf);
  title and canonical DOI agree.
- Anchor/claim: Theorem 1, Algorithm 2, and §4.2 establish the least-model
  procedure, clause counters, queue discipline, and linear occurrence bound.
- Scope/mapping/memo: D11 conditions transfer on a proved Horn compilation,
  preserves all-different/copy/correlation obstacles, gives an HSM
  counterexample and bounded-array design, and does not promote the component.
  Its deep path resolves.
- Licence: publisher copyright; no open reuse licence stated. Count effect:
  `0`.

### w01-a2-051 — PASS

- Reopened: [arXiv full paper](https://arxiv.org/pdf/1106.1819); canonical JAIR
  DOI and identity agree.
- Anchor/claim: Definitions 5.4--5.5 and Tables 5 and 7 support conditioning,
  consistency/entailment queries, succinctness comparisons, and the distinction
  between query time and compilation size.
- Scope/mapping/memo: D12 uses conditioning only as a counterexample-query
  pattern, carries full HSM coordinates, identifies compilation-size and update
  gaps, supplies fixed fallback/cap/JAX consequences, and does not claim an HSM
  latency result. Its deep path resolves.
- Licence: the paper's AI Access Foundation/Morgan Kaufmann notice is consistent
  with the row. Count effect: `0`.

## W1-2 sampled non-deep artifacts

### w01-a2-001 — REVISE

- Reopened: [full MiniSat paper](https://ai.dmi.unibas.ch/research/reading_group/een-sorensson-sat2003.pdf);
  canonical DOI and identity agree.
- Anchor failure: the note reverses the source organization. §2, printed
  pp. 1--2, defines the interface and unit assumptions; §3, p. 3, introduces
  solver architecture; §4.5, pp. 15--16, discusses root-level/incremental
  search; Figure 16, p. 19, gives the solve loop.
- Claim/scope: assumptions and retained learned clauses are supported; no HSM
  encoding or worst-case bound is supplied, as the row says.
- Exact correction: replace the notes anchor with the four locations above.
  Licence remains publisher copyright/no open reuse statement. Count effect:
  `-1` opened until corrected.

### w01-a2-002 — PASS

- Reopened: pinned upstream
  [`Solver.h`](https://github.com/niklasso/minisat/blob/37dc6c67e2af26379d88ce349eb9c4c6160e8543/minisat/core/Solver.h)
  and the pinned repository `LICENSE` at the same commit.
- Identity/anchor/claim: commit
  `37dc6c67e2af26379d88ce349eb9c4c6160e8543`, `Solver.h` lines 54--235,
  directly exposes clauses, watches, assumptions, trail, conflict/model API,
  budgets, and mutable dynamic vectors. The immutable source and repository
  identity are exact.
- Scope/licence: the row correctly rejects the C++ structures as JAX-static or
  capacity-bounded. The pinned licence is MIT. Count effect: `0`.

### w01-a2-017 — REVISE

- Reopen failure: the frozen `ipg.host.cs.st-andrews.ac.uk` locator no longer
  resolves. I directly reopened the same full published paper from the
  [authors' St Andrews institutional site](https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/CP06WatchedLiteralsPublishedVersion.pdf).
- Identity: the stable canonical identity is
  [DOI 10.1007/11889205_15](https://doi.org/10.1007/11889205_15), not the dead
  author URL.
- Anchor/claim: §§2--5, Figure 1, the Boolean-sum, `Element`, and `Table`
  material, printed pp. 182--197, support dynamic triggers, backtrack-stable
  supports, and the stated monotonicity limitations.
- Exact correction: replace `locator` with the institutional PDF,
  `canonical_locator` with the DOI, replace the page/algorithm anchor as above,
  and record `licence:not-stated (© Springer-Verlag 2006)`. Count effect: `-1`
  opened until corrected.

### w01-a2-033 — REVISE

- Reopened: the exact [J-STAGE PDF](https://www.jstage.jst.go.jp/article/jssst/21/5/21_5_343/_pdf/-char/en)
  is a complete substantive artifact.
- Work-identity failure: it is the 2004 JSSST republication, volume 21(5),
  pp. 343--351, published and copyrighted in 2004. The row combines that 2004
  DOI/artifact with `publication_year:1971` and “reprint pp. 14--17,” so its
  bibliographic identity and internal anchors cannot both be true.
- Claim/scope: §§2--4 and equations (1)--(2) in the opened republication support
  the partial-evaluation and compiler-generation claim; HSM class-count and
  residual-size gaps remain explicit.
- Exact correction, preferred: keep the J-STAGE locator and DOI, set year 2004,
  anchor `§§2--4, equations (1)--(2), journal pp. 343--351`, and note that it
  republishes the 1971 work. Alternatively, if the ledger intends the 1971
  artifact, replace both identity fields with the directly inspectable
  [1971 original](https://fi.ftmr.info/PE-Museum/PE-Original-English1971.pdf),
  record *Systems, Computers, Controls* 2(5):45--50 (1971), and re-anchor it.
  Do not mix these identities. Count effect: `-1` opened until corrected.

### w01-a2-038 — PASS

- Reopened: [complete original ECOOP paper](https://brenocon.com/self%20-%20polymorphic%20inline%20caching%20-%20ecoop91.pdf)
  by direct HTTP; canonical Springer DOI and identity agree.
- Anchor/claim/scope: §§3--8 and the conclusion support PIC chains, miss
  handling/runtime patching, type feedback, and empirical speedups. The row's
  rejection is concrete: runtime patching and predictive hit rates do not give
  an exact static-JAX worst-case route or collision-free HSM class key.
- Licence: Springer copyright/no open reuse licence stated. Count effect: `0`.

### w01-a2-039 — REVISE

- Reopen failure: the frozen UW course URL now returns a Shibboleth login rather
  than the paper. I directly reopened the same work from the official
  [Self bibliography PDF](https://bibliography.selflanguage.org/_static/implementation.pdf).
- Identity/anchor: DOI 10.1145/74877.74884 remains canonical. §§3--6, printed
  pp. 49--70, support customization, message splitting, lookup fallback, code
  size, and measured performance.
- Scope: the rejection remains valid because runtime compilation, receiver-map
  assumptions, and average performance do not establish HSM exactness or a
  bounded JAX fallback.
- Exact correction: replace only `locator` with the Self bibliography PDF,
  retain the DOI, re-anchor to §§3--6/pp. 49--70, and record the paper's ACM
  1989 limited personal/classroom copying notice rather than “no reuse licence.”
  Count effect: `-1` opened until corrected.

## W2-3 deep artifacts

### w02-a3-007 — REVISE

- Reopened: [author-hosted full paper](https://www.cs.helsinki.fi/u/mkhkoivi/publications/iwpec-2009.pdf),
  the original Koivisto IWPEC article.
- Identity failure: the frozen canonical locator repeats the author PDF. The
  stable work identity is
  [DOI 10.1007/978-3-642-11269-0_21](https://doi.org/10.1007/978-3-642-11269-0_21).
- Anchor/claim: §2's relevant sets, its canonical representative recurrence,
  Lemmas 1--2/equations (2)--(4), and Theorems 1--2 support duplicate-free
  bounded-block partition counting. The row and D1 properly retain unlabeled
  blocks versus HSM labeled identities, residual-capacity differences,
  correlation counterexample, static bounds, and no whole-HSM inference.
- Licence: no open reuse licence is stated in the author copy.
- Exact correction: set `canonical_locator` to the DOI and sharpen both anchors
  to `§2, Lemmas 1--2, equations (2)--(4), Theorems 1--2, printed pp. 1--4`.
  The deep source may remain the directly inspected author PDF. Count effect:
  `-1` opened, `-1` deep until corrected.

### w02-a3-008 — REVISE

- Reopened: [author-hosted full STOC paper](https://www.cs.helsinki.fi/u/mkhkoivi/publications/stoc-2007.pdf).
  Title and published author order agree.
- Identity failure: the canonical locator repeats the author PDF despite stable
  [DOI 10.1145/1250790.1250801](https://doi.org/10.1145/1250790.1250801).
- Anchor/claim: §2, equations (3)--(14), and Theorem 1 establish ranked
  zeta/Moebius transforms and `O(n^2 2^n)` ring operations. D2 correctly keeps
  the additive-inverse premise, Boolean-semiring obstruction, exact-integer
  width issue, modulo counterexample, HSM support cost, and JAX implications.
- Licence: the ACM personal/classroom-use notice is present.
- Exact correction: set `canonical_locator` to the DOI and extend the note's
  equation endpoint from (11) to (14); the deep direct-source link and
  substantive analysis can remain. Count effect: `-1` opened, `-1` deep until
  corrected.

### w02-a3-009 — PASS

- Reopened: [author-hosted full SIAM paper](https://www.cs.helsinki.fi/u/mkhkoivi/publications/sicomp-2009.pdf);
  canonical DOI and identity agree.
- Anchor/claim: §2.1--2.3, Lemma 2, §3.2, Lemma 4, and Theorem 2 support the
  fast zeta transform, integer-bit bound, and exact set-partition reduction.
- Scope/mapping/memo: D3 keeps counting/ring arithmetic separate from Boolean
  existence, records cancellation/overflow and malformed-row counterexamples,
  and supplies HSM/JAX/cap consequences. Its deep path resolves.
- Licence: SIAM copyright is stated. Count effect: `0`.

### w02-a3-016 — PASS

- Reopened: [official AAAI full paper](https://cdn.aaai.org/AAAI/1994/AAAI94-055.pdf).
- Anchor/claim: Theorem 1, Algorithms 1--2, Proposition 1, and the residual
  alternating-path/SCC argument support all-different GAC and its matching-edge
  characterization.
- Scope/mapping/memo: unit capacities, a single global constraint, HSM copy-slot
  expansion, semantic-correlation counterexample, explicit graph bound, and
  static-JAX limitations are retained. Its deep path resolves.
- Licence: AAAI copyright is present. Count effect: `0`.

### w02-a3-017 — REVISE

- Reopened: [official AAAI full paper](https://cdn.aaai.org/AAAI/1996/AAAI96-031.pdf);
  title, author, and primary status agree.
- Anchor failure: the ledger and D5 cite “Propositions 2--4.” The paper has no
  Propositions 3 or 4. The exact chain is Definition 1 (GCC), Flow Integrality
  Theorem 1, Definition 2 (value network), Proposition 2 and Corollary 1 for
  the assignment/flow correspondence and construction, Theorem 4 for the
  fixed-flow residual condition, Corollaries 2--3 for support/SCC, and
  Corollary 4 for deletion repair.
- Claim/mapping/memo: the feasible-flow bijection and one-GCC boundary are
  sound. D5 correctly rejects overlapping arbitrary HSM rows and provides the
  counterexample, bounds, invalidation, and JAX representation.
- Licence: AAAI copyright is present.
- Exact correction: replace the nonexistent proposition range in the row and
  D5 with the theorem/corollary chain above; keep printed pp. 3--7 and all
  scoped HSM conclusions. Count effect: `-1` opened, `-1` deep until corrected.

### w02-a3-019 — REVISE

- Reopened: [arXiv full paper](https://arxiv.org/pdf/1107.4711); identity and
  canonical arXiv record agree.
- Anchor failure: `Theorem 2.5` does not exist; 2.5 is a definition. The exact
  anchors are Theorem 2.2 for perfect matchings/alternating cycles, Algorithm 2,
  Proposition 2.4 for lower edges, Definition 2.5 for vertex types, Theorem 2.7
  for augmented paths, Algorithm 3 for a general bipartite graph, and §3 for
  dynamic maintenance.
- Claim/mapping/memo: the linear classification after a maximum matching,
  copy-slot/capacitated boundary, sibling-state ownership, insertion
  counterexample, and JAX SCC caveat are supported.
- Licence: no open reuse licence is stated.
- Exact correction: replace `Theorems 2.2 and 2.5` in the row and D6 with the
  exact anchor chain above; preserve printed pp. 2--8. Count effect: `-1`
  opened, `-1` deep until corrected.

### w02-a3-035 — PASS

- Reopened: [official AtCoder editorial](https://atcoder.jp/contests/abc271/editorial/4941).
- Anchor/claim: the editorial's anti-diagonal crossing, two half enumerations,
  exact XOR join, and `O(N2^N)` calculation are directly present.
- Scope/mapping/memo: D7 makes separator completeness explicit, rejects a
  scalar key for HSM cross-half Sources/routes/copies, discusses static tables
  and batch padding, and does not assert that HSM has a bounded separator. Its
  deep path resolves.
- Licence: AtCoder Terms are linked and accurately scoped. Count effect: `0`.

### w02-a3-038 — PASS

- Reopened: [arXiv full paper](https://arxiv.org/pdf/0904.3093); work identity
  and canonical arXiv record agree.
- Anchor/claim: §2's Disjoint Sum definition, Theorem 1, and the path/packing
  reductions support the closure-sensitive exact ring computation.
- Scope/mapping/memo: D8 preserves disjointness/ring premises, enumerates HSM's
  missing equality/provenance/chronology/copy coordinates, supplies a concrete
  insufficient-summary counterexample, and gives layout/cap consequences. Its
  deep path resolves.
- Licence: no open reuse licence is stated. Count effect: `0`.

### w02-a3-045 — REVISE

- Reopened: the row's author-uploaded
  [full paper](https://www.researchgate.net/profile/Mihalis-Yannakakis/publication/200034379_Algorithms_for_Acyclic_Database_Schemes/links/5745c2a708ae9f741b430b62/Algorithms-for-Acyclic-Database-Schemes.pdf)
  is substantive and bears the IEEE proceedings identity. The canonical VLDB
  bibliography page is useful for work identity but is not the inspected text.
- Deep-source failure: D9 links only the metadata bibliography page while
  saying it inspected an author copy. Its Source link must resolve to the
  substantive PDF.
- Claim-scope failure: D9 says semijoin reduction and join are
  “linear/output-sensitive.” The 1981 source's Theorem 4.1 establishes a
  polynomial bound in input plus output for acyclic schemes; it does not prove
  that stronger RAM/indexed linear claim. Lemmas 4.1--4.3 do support full
  reduction, connected-subtree losslessness, and projection.
- Mapping/memo: the running-intersection requirement, complete HSM factor
  variables, cyclic `R(a,s),S(s,b),T(a,b)` counterexample, relation-size/JAX
  caveat, and `CONCEPTUAL` verdict are sound.
- Licence: IEEE copyright is stated in the opened author-uploaded copy.
- Exact correction: link D9's Source to the row's direct PDF while retaining
  the VLDB page as canonical identity; replace “linear/output-sensitive” with
  “polynomial in explicit input and output size under Theorem 4.1.” A separate
  primary source would be required to claim a sharper indexed implementation
  bound. Count effect: `-1` opened, `-1` deep until corrected.

## W2-3 sampled non-deep artifacts

### w02-a3-001 — PASS

- Reopened: [official ABC187 F statement](https://atcoder.jp/contests/abc187/tasks/abc187_f).
- Anchor/claim: the English statement directly gives `N <= 18`, pairwise edge
  compatibility inside each group, and minimum clique partition. The row uses
  it only as an exact-partition analogue and lists the absence of HSM domains,
  residual capacities, supported edges, and semantics.
- Licence: AtCoder Terms are linked. Count effect: `0`.

### w02-a3-018 — PASS

- Reopened: [academic-hosted full original paper](https://www.cs.cmu.edu/~cdm/resources/Tarjan1972-sccs.pdf);
  title, author, year, and canonical SIAM DOI agree.
- Anchor/claim: §§2--4 establish DFS numbering, lowlink, stack invariants, SCC
  extraction, and the linear vertex/edge scan.
- Scope: the row confines this to a residual-graph primitive and rejects
  recursive mutable DFS as a ready-made JAX kernel or a flow constructor.
- Licence: SIAM copyright/no open reuse licence stated. Count effect: `0`.

### w02-a3-032 — PASS

- Reopened: [official ABC184 F statement](https://atcoder.jp/contests/abc184/tasks/abc184_f).
- Anchor/claim: the English statement gives `N <= 40`, subset selection, and
  the scalar target bound. The row accurately treats this as a two-half
  enumeration analogue and explicitly rejects its scalar summary as an HSM
  separator.
- Licence: AtCoder Terms are linked. Count effect: `0`.

### w02-a3-040 — PASS

- Reopened: [author-hosted full paper](https://www.joux.biz/publications/Knapsacks.pdf);
  canonical Springer DOI and work identity agree.
- Anchor/claim/scope: §§2--4 support Shamir--Schroeppel/sorted-list joining and
  the representation technique. The source's distributional/representation
  premises and non-worst-case gains are precisely the row's HSM mismatch;
  false-negative or typical-case reasoning cannot establish exact coverage.
- Licence: no open reuse licence is stated in the preprint. Count effect: `0`.

### w02-a3-041 — PASS

- Reopened: [IACR ePrint full paper](https://eprint.iacr.org/2011/474.pdf);
  canonical Springer DOI and identity agree.
- Anchor/claim/scope: §§2--4 and their probability analysis explicitly depend
  on multiple representations, modular filtering, a hard/random-knapsack
  setting, and probabilistic success. The row's unique/adversarial HSM route
  counter-assumption and exactness rejection are direct and appropriately
  narrow.
- Licence: no open reuse licence is stated in the ePrint. Count effect: `0`.

## Audit conclusion

No audited artifact warrants removal, and none is a hidden duplicate. The
frozen slice cannot currently claim all 32 opened or all 21 deep artifacts
under the protocol because 14 rows require exact repair. Five are principally
work-identity or access repairs (`w01-a2-034`, `w01-a2-017`, `w01-a2-033`,
`w01-a2-039`, plus canonical normalization within `w01-a2-006`), two more need
DOI canonicalization (`w02-a3-007`, `w02-a3-008`), and the remainder need exact
anchors or narrower source claims. The HSM mappings, counterexamples, static
capacity cautions, JAX/batch qualifications, invalidation boundaries, and
non-promotion verdicts are otherwise consistently conservative.

## Superseding applied corrections and revalidation

Applied and revalidated: 2026-08-26. This section supersedes the pending-count
language above. It records the repairs made to the two audited research
fragments; it does not change any artifact ID, disposition, or count.

### W1-2 repairs

- `w01-a2-001`: replaced the reversed MiniSat section summary with the exact
  §2 interface/unit-assumption, §3 architecture, §4.5 root/incremental-search,
  and Figure 16 solve-loop anchors.
- `w01-a2-006`: canonicalized the work to DOI
  `10.1007/978-3-319-09284-3_16`; anchored the row and D1 to §3, Invariants
  1--3, and Algorithms 3--6; and restored the resolution DAG,
  `SubsumedClauses`, invalid-assumption BFS, T2P, and clause-restoration state.
  Direct reopening refined the relevant printed range to pages 7--10.
- `w01-a2-014`: narrowed the row, D3, and findings to the architecture in
  §§2--4 and the family-specific empirical comparison in §6/Table 1. They now
  expressly deny a formal exponential-separation theorem or universal
  polynomial guarantee.
- `w01-a2-017`: replaced the dead host with the complete St Andrews
  institutional PDF, canonicalized to DOI `10.1007/11889205_15`, and recorded
  §§2--5/Figure 1/printed pages 182--197 and the Springer copyright boundary.
- `w01-a2-033`: made the row consistently describe the 2004 JSSST
  republication: year 2004, journal pages 343--351, §§2--4, equations (1)--(2),
  and 2004 society copyright, while noting the 1971 antecedent.
- `w01-a2-034`: recorded all three authors and ISBN, retained the current ITU
  author page as canonical identity, and linked the ledger, D7, and findings to
  a directly reopened author-uploaded full copy. The obsolete audited `www.itu`
  PDF path returned 404 and the current `studwww` PDF endpoint did not yield a
  directly inspectable response, so neither is falsely recorded as opened.
- `w01-a2-036`: replaced the generic limits citation with §5.3, §7.5, §8.3,
  and §9 and separated potentially exponential static-path linearization from
  the distinct exponential-worst-case intraprocedural-analysis comparison.
- `w01-a2-039`: replaced the inaccessible UW locator with the directly opened
  official Self bibliography PDF and retained the ACM DOI. Direct inspection
  also corrects this audit's proposed licence text: the located full text is a
  1991 Kluwer journal republication, identifies the original OOPSLA 1989 paper,
  carries © 1991 Kluwer Academic Publishers, and states no open reuse licence.
- `w01-a2-048`: anchored the pure-calculus result to Theorem 5.5, Lemma 5.7,
  and Theorems 5.8/5.10, then made §6.1's unrestricted first-stage-store
  counterexample and §§6.2--6.3's restricted second-stage-store result explicit
  in the row, D9, and findings.

### W2-3 repairs

- `w02-a3-007`: canonicalized the work to DOI
  `10.1007/978-3-642-11269-0_21` and anchored the row, D1, and findings to §2,
  Lemmas 1--2, equations (2)--(4), and Theorems 1--2.
- `w02-a3-008`: canonicalized the work to DOI
  `10.1145/1250790.1250801` and extended the exact transform chain through
  equation (14) in the row, D2, and findings.
- `w02-a3-017`: replaced the nonexistent proposition range with Definition 1,
  Flow Integrality Theorem 1, Definition 2, Proposition 2, Corollary 1,
  Theorem 4, and Corollaries 2--4 in the row, D5, and findings.
- `w02-a3-019`: replaced nonexistent “Theorem 2.5” with Theorem 2.2,
  Algorithm 2, Proposition 2.4, Definition 2.5, Theorem 2.7, Algorithm 3, and
  §3 in the row, D6, and findings.
- `w02-a3-045`: changed D9's source to the directly inspected author-uploaded
  paper, retained the VLDB bibliography only as canonical identity, and
  narrowed the result to Theorem 4.1's polynomial bound in explicit input and
  output size. D9 now expressly denies a linear/output-sensitive RAM bound.

### Revalidation and count effect

- `jq` parsing and the protocol/schema field, type, controlled-vocabulary,
  required-key, canonical-locator, and deep-path contracts pass for all 103
  rows across the two fragments.
- IDs, direct locators, and canonical locators are each unique across the two
  fragments. No within-agent or cross-fragment duplicate was introduced.
- All 21 deep memo paths exist; their three explicit fragments resolve to the
  corresponding D10--D12 headings; each deep ID and its direct or canonical
  source link resolves in its memo. All 103 ledger locators resolve from their
  corresponding findings table.
- The W1-2 fragment remains 56 opened artifacts: 12 deep, 38 supporting, and
  6 screened out. The W2-3 fragment remains 47: 9 deep, 34 supporting, and 4
  screened out. There are no `duplicate` rows.
- The audited slice is therefore restored from the provisional 18 opened/11
  deep count to all 32 opened artifacts and all 21 deep artifacts. No audited
  row remains unresolved or removed.
- All seven checked artifacts remain below 1,000 physical lines, contain no
  Python callables, have final newlines, and pass the trailing-whitespace and
  patch-whitespace checks. `source-ledger-index.md` was not edited.
