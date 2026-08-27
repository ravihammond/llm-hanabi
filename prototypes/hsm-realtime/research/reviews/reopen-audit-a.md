# Coverage-gap direct-source reopen audit A

Audit date: 2026-08-26

## Scope and decision rule

This is an independent audit of the two frozen fragments
`wave-1/w1-1-ledger.jsonl` and `wave-2/w2-1-ledger.jsonl`. I directly reopened:

- all 12 `deep` rows in W1-1;
- all 9 `deep` rows in W2-1; and
- a deterministic stratified sample of six `supporting` and six
  `screened-out` rows.

The sample rule was fixed before reopening: within each primary formulation
stratum owned by these fragments (`A1`, `A3`, `A4`, `A2`, `A5`, `C4`), choose
the lexicographically smallest non-deep row of each requested disposition when
one exists. This selected supporting rows `w01-a1-004`, `w01-a1-017`,
`w01-a1-032`, `w02-a1-003`, `w02-a1-019`, and `w02-a1-031`, and screened rows
`w01-a1-005`, `w01-a1-023`, `w01-a1-045`, `w02-a1-009`, `w02-a1-027`, and
`w02-a1-044`. The sample therefore exceeds both requested minima.

I treated an author-hosted manuscript, official proceedings copy, official
journal copy, institutional report, or arXiv manuscript as a direct substantive
artifact. I did not use a result snippet or abstract-only page as evidence.
Where the browser PDF parser failed (`w02-a1-002`, `w02-a1-031`) or later met a
Cloudflare interstitial (`w02-a1-044`), I also reopened the exact ledger URL by
direct HTTP and inspected the returned PDF with a local PDF renderer/text
extractor. These are accessibility observations, not substitutes for opening
the source.

Verdicts have the following count semantics:

- `PASS`: the row remains one accepted opened artifact; a deep row remains one
  accepted deep artifact. Accepted-count effect: `0`.
- `REVISE`: the underlying artifact is substantive and relevant, but the frozen
  row fails the exact ledger/anchor contract. Conservatively subtract one
  opened artifact (and one deep artifact when applicable) until the specified
  correction is integrated. The artifact is restored after correction.
- `REMOVE`: the artifact cannot count even after a metadata-only correction.

No frozen ledger or deep memo was edited by this audit.

## Count result

| Fragment and disposition | Audited | PASS | REVISE | REMOVE |
| --- | ---: | ---: | ---: | ---: |
| W1-1 deep | 12 | 10 | 2 | 0 |
| W1-1 supporting sample | 3 | 0 | 3 | 0 |
| W1-1 screened sample | 3 | 0 | 3 | 0 |
| W2-1 deep | 9 | 6 | 3 | 0 |
| W2-1 supporting sample | 3 | 1 | 2 | 0 |
| W2-1 screened sample | 3 | 0 | 3 | 0 |
| **Total** | **33** | **17** | **16** | **0** |

Pending correction, this audited slice contributes 17 reviewer-verified
opened artifacts, of which 16 are deep. Applying the listed corrections
restores all 33 opened artifacts and all 21 deep artifacts. There is no
permanent removal or duplicate-count effect in this slice. These numbers apply
only to the 33 audited rows, not to the full merged corpus.

## W1-1 deep artifacts

### w01-a1-001 — PASS

- Reopened: [author-hosted PDF](https://dekleer.org/Publications/Problem%20Solving%20with%20the%20ATMS.pdf), 2026-08-26. The complete journal article is substantively accessible.
- Identity/authority: exact title, Johan de Kleer, 1986; original paper in the
  author's publication archive.
- Anchor/claim: journal §3, pp. 201–204 (especially the consumer agenda on
  p. 203), and §4, pp. 204–207, support alternative environments and
  agenda-driven propagation. The ledger does not turn this into an HSM
  complexity result.
- Scope/mapping/memo: finite propositional justifications and potentially
  exponential minimal environments are stated; observer/world relativity and
  HSM disablement remain incompatible. The deep memo supplies the HSM state
  mapping, concrete correlation counterexample, bounds, invalidation, and JAX
  limitations consistently.
- Licence: the printed Elsevier/North-Holland copyright and absence of an open
  reuse licence agree with the row. Count effect: `0` opened, `0` deep.

### w01-a1-002 — PASS

- Reopened: [author-hosted PDF](https://dekleer.org/Publications/Exploiting%20Locality%20in%20a%20TMS.pdf), 2026-08-26. The full article and proof statements are accessible.
- Identity/authority: exact title, Johan de Kleer, 1990; original paper.
- Anchor/claim: §3 Theorems 1–4, PDF p. 4; §5's numbered lazy-compilation
  procedure, PDF p. 5; and §7's module-merging completeness condition, PDF
  pp. 6–7, support local compilation while explicitly retaining BCP
  incompleteness and NP-complete exact consequence.
- Scope/mapping/memo: the ledger and memo correctly reject incomplete local
  propagation as an exact HSM decision procedure and treat locality only as a
  conditional component. The HSM counterexample, full-formula fallback risk,
  static layout, and batch implications are consistent.
- Licence: publisher copyright is visible; no open reuse licence is stated.
  Count effect: `0` opened, `0` deep.

### w01-a1-003 — PASS

- Reopened: [arXiv PDF](https://arxiv.org/pdf/1105.2397), 2026-08-26. The full
  manuscript is accessible.
- Identity/authority: exact title and published author order; original paper.
- Anchor/claim: §3 Figure 4 and Theorem 3.1, article pp. A:7–A:8, and Theorem
  3.3, pp. A:8–A:9, establish compatible search and its traversal bound for
  insertion-only graph maintenance.
- Scope/mapping/memo: the row accurately limits the result to graph insertions;
  it does not equate cycle/reachability maintenance with formula truth,
  physical witnesses, or Source retraction. The memo's dirty-queue use,
  counterexample, full-sweep cap, and JAX discussion are consistent.
- Licence: arXiv distribution was observed; no additional open-content licence
  was inferred. Count effect: `0` opened, `0` deep.

### w01-a1-009 — REVISE

- Reopened: [arXiv PDF](https://arxiv.org/pdf/cs/0104001), 2026-08-26. The full
  52-page manuscript is accessible and is an original paper.
- Identity failure: the published title is **“Mantaining Dynamic Matrices for
  Fully Dynamic Transitive Closure”** (including the source's spelling
  “Mantaining”), not “Dynamic Matrices and the Complexity of Dynamic
  Transitive Closure.” The wrong title is repeated in the deep memo.
- Anchor/claim: §4.1's data structures and Theorem 4 and §5's closure
  construction are substantive and support the stated matrix-maintenance
  tradeoffs. The source contains both an exact deterministic quadratic-update
  route and a separate subquadratic randomized one-sided-error route; the memo
  only transfers an independently exact bit-matrix component and does not rely
  on probabilistic HSM semantics.
- Scope/mapping/memo: graph reachability remains explicitly weaker than HSM
  world-predicate truth; deletion provenance and static batched memory are
  addressed. Other than the work-title error, the deep analysis is consistent.
- Licence: arXiv distribution only; no open-content licence was inferred.
- Exact correction: replace the `title` field and the deep memo's source label
  with the published title above; retain the same locator, authors, anchors,
  claim scope, and verdict. Count effect: `-1` opened and `-1` deep pending
  correction; both restored afterward.

### w01-a1-016 — PASS

- Reopened: [author-hosted PDF](https://dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf), 2026-08-26. Complete AIJ article accessible.
- Identity/authority: exact title, Johan de Kleer, 1986; original paper.
- Anchor/claim: §4.3, journal pp. 144–145, defines label soundness,
  completeness, consistency, and minimality; pp. 151–152 give label update; and
  §4.9, p. 153, addresses retracting justifications.
- Scope/mapping/memo: the ledger preserves propositional/nogood assumptions,
  exponential antichain risk, and HSM's stronger false/absent/disable
  distinctions. The memo maps formulas and supports without collapsing
  correlated routes and gives an HSM-specific retraction counterexample.
- Licence: printed Elsevier/North-Holland copyright agrees with the row. Count
  effect: `0` opened, `0` deep.

### w01-a1-024 — PASS

- Reopened: [author-hosted PODS PDF](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf), 2026-08-26. Complete proceedings paper accessible.
- Identity/authority: exact title and published author order; original paper.
- Anchor/claim: Definitions 3.1–3.2 and Proposition 3.3, p. 33; Definition 4.1
  and Theorem 4.3, pp. 34–35; and Theorem 6.4, pp. 37–38, establish the
  addition/alternative and multiplication/joint-derivation provenance model.
- Scope/mapping/memo: the row restricts the result to positive algebra and does
  not use it as a correctness theorem for HSM negation, Source disablement, or
  physical feasibility. The memo's provenance-circuit mapping, expression-size
  risk, JAX representation, and counterexample are consistent.
- Licence: ACM author-copy notice permits personal/classroom use and restricts
  republication, as recorded. Count effect: `0` opened, `0` deep.

### w01-a1-027 — PASS

- Reopened: [arXiv PDF](https://arxiv.org/pdf/1105.2255), 2026-08-26. Full
  original paper accessible.
- Identity/authority: exact title and author order.
- Anchor/claim: §2 Figure 1 and axioms A1–A8, PDF p. 2, and §3 Propositions
  3.2/3.4 with their corollaries, pp. 3–4, establish the incompatibility of
  familiar provenance desiderata under relational difference.
- Scope/mapping/memo: the ledger uses this as a negative design constraint,
  not as an HSM algorithm. The memo correctly separates relational difference
  from operational disablement and supplies HSM state, nonmonotone
  counterexample, bound, and JAX consequences.
- Licence: arXiv distribution only; no extra open-content licence inferred.
  Count effect: `0` opened, `0` deep.

### w01-a1-029 — PASS

- Reopened: [arXiv PDF](https://arxiv.org/pdf/1910.07910), 2026-08-26, plus the
  arXiv article licence control. Full original manuscript accessible.
- Identity/authority: exact title and published author order.
- Anchor/claim: §5 Proposition 18/Definition 19, p. 14; Theorem 24,
  pp. 16–18; and Corollary 29, pp. 20–21, establish finite-antichain
  representations and fixed-point provenance under the paper's absorptive and
  continuity assumptions.
- Scope/mapping/memo: “finite” is not stretched to “small”; the memo preserves
  operational HSM pass scheduling and ever-disabled state as additional
  requirements and gives a growth adversary and static-memory analysis.
- Licence: arXiv links CC0 1.0 for the opened version, agreeing with the row.
  Count effect: `0` opened, `0` deep.

### w01-a1-031 — PASS

- Reopened: [direct full PDF](https://www.cs.columbia.edu/~gravano/Qual/Papers/13%20-%20Maintaining%20Views%20Incrementally.pdf), 2026-08-26. Complete original paper accessible.
- Identity/authority: exact title and published author order.
- Anchor/claim: Definition 4.1, Algorithm 4.1, and Theorem 4.1, proceedings
  pp. 159–160, and the DRed procedure/Theorem 7.1, pp. 163–164, establish exact
  count maintenance and overdelete/rederive behavior.
- Scope/mapping/memo: the row and memo preserve the positive/stratified setting
  and do not identify DRed with the HSM Mistaken Action schedule. The memo gives
  the explicit synchronous-pass mapping, duplicate-support counterexample,
  work bound, invalidation, and JAX queue design.
- Licence: ACM personal/classroom-use notice is recorded accurately. Count
  effect: `0` opened, `0` deep.

### w01-a1-038 — PASS

- Reopened: [Oxford-hosted journal PDF](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2019/MNPH19a.pdf), 2026-08-26. Full article accessible.
- Identity/authority: exact title and author order; original paper.
- Anchor/claim: Algorithms 3–5 and Theorems 12, 19, and 25, journal
  pp. 93–103, plus §8.3, pp. 105–106, substantiate the comparative maintenance
  algorithms and their source-specific work bounds.
- Scope/mapping/memo: the ledger does not transfer Datalog monotonicity or its
  empirical results to HSM. The memo preserves proof obligations for HSM
  three-valued applications, Source/Mistaken passes, capacities, and batch
  behavior.
- Licence: CC BY 4.0 is printed in the paper and accurately recorded. Count
  effect: `0` opened, `0` deep.

### w01-a1-039 — REVISE

- Reopened: [CIDR proceedings PDF](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf), 2026-08-26. Full original paper accessible.
- Identity/authority: exact title and published author order.
- Anchor/claim: §3.1 Equations 1–2/Figure 3, PDF p. 3; §3.2's product
  timestamp/Figure 4, p. 4; and §§4.2–4.4, pp. 6–8, substantiate differences,
  partially ordered epochs, iteration, traces, and scheduling. The memo
  correctly treats applicability to HSM as a design analogy, not a measured or
  worst-case result.
- Scope/mapping/memo: the memo preserves observer coordinates, synchronous
  Mistaken passes, invalidation, growing retained traces, fixed-shape JAX
  constraints, and a same-pass counterexample.
- Licence failure: PDF p. 1 explicitly publishes the article under **Creative
  Commons Attribution 3.0** and links
  `http://creativecommons.org/licenses/by/3.0/`. The ledger says no explicit
  open-content licence; the deep memo omits the artifact licence.
- Exact correction: set the note to `licence: CC BY 3.0, stated on PDF p. 1,
  http://creativecommons.org/licenses/by/3.0/` and add the same artifact-licence
  fact to the deep memo. Count effect: `-1` opened and `-1` deep pending
  correction; both restored afterward.

### w01-a1-042 — PASS

- Reopened: [PVLDB PDF](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf),
  2026-08-26. Full original paper accessible.
- Identity/authority: exact title and author order; official proceedings copy.
- Anchor/claim: Theorem 2.20, Definition 3.1/Theorems 3.3–3.4, Algorithm 4.6,
  Proposition 4.7, Algorithm 5.3/Theorem 5.4, and §6, PVLDB pp. 1604–1609,
  substantiate the stream calculus, differentiation, integration, and recursive
  incrementalization. The Lean discussion on p. 1611 is also present.
- Scope/mapping/memo: the ledger and memo keep algebraic equivalence separate
  from a translation of HSM nonmonotone schedules and physical queries; bounds,
  retained state, JAX layout, batch behavior, and a deletion counterexample are
  all explicit.
- Licence: CC BY-NC-ND 4.0 is printed and accurately recorded. Count effect:
  `0` opened, `0` deep.

## W1-1 sampled non-deep artifacts

### w01-a1-004 — REVISE

- Reopened: [arXiv PDF](https://arxiv.org/pdf/1112.0784), 2026-08-26. Full
  original paper accessible; exact title/authors match.
- Evidence failure: neither the inspected text nor algorithm names use
  “soft-threshold search.” That technique label belongs to a different dynamic
  topological-order line of work. The row's unnumbered anchor is not specific
  enough to recover a result.
- Supported scope: this paper does give insertion-only two-way search with
  numbered insertion Steps 1–5 and topological reindexing, and a separate
  dense one-way method. Those remain relevant only as graph dirty-region
  scheduling; the HSM incompatibility fields are otherwise sound.
- Exact correction: replace the technique `soft-threshold search` with
  `two-way sparse topological-number search` (and, if retained, `one-way dense
  topological-number search`); use anchor `§2, insertion Steps 1–5, printed
  pp. 3–4, and Theorem 4, p. 5`. Do not attribute soft-threshold search to this
  work. Licence remains arXiv distribution only. No deep memo is expected.
  Count effect: `-1` opened pending correction; restored afterward.

### w01-a1-005 — REVISE

- Reopened: [arXiv PDF](https://arxiv.org/pdf/1810.03491), 2026-08-26. Full
  original paper accessible; exact title/authors match.
- Anchor/assumption failure: the ledger's generic result/update anchor is not
  reproducible enough. The source states an expected randomized bound but a
  direct full-text check did not locate an “oblivious update sequence”
  precondition; the ledger must not add that assumption without an exact proof
  anchor.
- Claim scope: Theorem 1.1 does establish expected total update time
  `O-tilde(m^(4/3))` for incremental cycle detection. It remains insertion-only,
  randomized, amortized/total work on graph structure, and therefore correctly
  screened out for exact deterministic HSM semantics.
- Exact correction: anchor `Theorem 1.1, printed p. 2; §2, especially the four
  phases in §2.2 and pseudocode in §2.4, printed pp. 4–14; full proof in
  Appendix A, pp. 16–30`. Remove `Oblivious update sequence for randomized
  guarantee` unless a direct theorem/proof passage is supplied. Licence remains
  arXiv distribution only. Count effect: `-1` opened pending correction;
  restored afterward.

### w01-a1-017 — REVISE

- Reopened: [author-hosted AIJ PDF](https://dekleer.org/Publications/AIJ%20Version%20Light%20Copy.pdf), 2026-08-26. Complete original paper accessible; identity is exact.
- Anchor failure: “four label properties and disjunction/nonmonotonic
  extensions” names topics but no sections or pages, so another reviewer cannot
  reproduce the inspection from the note alone.
- Claim scope: the paper does cover the four label properties and documents
  where completeness is deliberately lost, primitive disjunctions, arbitrary
  propositional encodings, nonmonotonic justifications, and implementation
  costs. The ledger's finite-propositional and capacity caveats are appropriate.
- Exact correction: anchor `§1.1, journal pp. 166–167 (four properties and
  qualifications); §3, pp. 170–173 (primitive disjunctions); §6, pp. 175–185
  (propositional formulations); §7, pp. 185–189 (nonmonotonic justifications);
  §8.2, p. 190 onward (interpretation cost)`. Licence remains publisher
  copyright/no open licence. Count effect: `-1` opened pending correction;
  restored afterward.

### w01-a1-023 — REVISE

- Reopened: [official AAAI PDF](https://cdn.aaai.org/AAAI/1986/AAAI86-003.pdf),
  2026-08-26. Complete proceedings paper accessible and substantively relevant.
- Identity failure: the published title is **“Representing Actions with an
  Assumption-Based Truth Maintenance System,”** not “Representing Actions in
  an Assumption-Based Truth Maintenance System.”
- Anchor failure/scope: the generic note should point to §2 “Worlds,”
  proceedings pp. 13–14, for the world DAG and add/delete effects, and the merge
  analysis with Theorems 1–3, pp. 14–15. These sections support the row's
  rejection: merge safety depends on action-order conditions and does not
  preserve HSM observer/history semantics by default.
- Exact correction: replace the title with the published title above and use
  the section/page anchors just listed. The AAAI proceedings copyright note is
  accurate. Count effect: `-1` opened pending correction; restored afterward.

### w01-a1-032 — REVISE

- Reopened: [direct full PDF](https://homepages.inf.ed.ac.uk/wenfei/qsx/reading/gupta95maintenance.pdf), 2026-08-26. The artifact is a complete original survey; its embedded text encoding is damaged, as the ledger says, but pages are renderable.
- Identity/authority: exact title, Ashish Gupta and Inderpal Singh Mumick,
  1995; DOI identity agrees.
- Anchor failure: “taxonomy pp. 3–16 and auxiliary-view/self-maintenance
  discussion” spans nearly the whole artifact and gives no exact section or
  printed page for either claimed concept. Damaged text encoding makes a
  precise visual page anchor more important, not optional.
- Scope/mapping: the broad classification of maintenance, auxiliary state, and
  self-maintenance is relevant, but it is only supporting context; the row
  correctly says it supplies no HSM semantics or JAX bound.
- Exact correction: visually reopen the rendered PDF and replace the
  whole-paper span with the exact section heading and printed page containing
  the retained auxiliary-view claim and the exact section heading/page
  containing the retained self-maintenance claim. If those anchors cannot be
  recorded, drop those claims and the row from opened counts. The IEEE
  copyright/no-open-licence note is otherwise sound. Count effect: `-1` opened
  pending an exact anchor; restored only after it resolves.

### w01-a1-045 — REVISE

- Reopened: [arXiv PDF](https://arxiv.org/pdf/2004.03716), 2026-08-26. Complete
  47-page original manuscript accessible; title matches.
- Metadata failure: the published author order is Ahmet Kara, Milos Nikolic,
  Hung Q. Ngo, Dan Olteanu, Haozhe Zhang. The row swaps Ngo and Nikolic.
- Anchor failure: the note lists concepts but no sections, propositions, or
  pages. The source has query-specific `ApplyUpdate` definitions in §§3.3,
  3.4, 4.3, 5.3, and 6.3, the rebalancing procedures and Proposition 32 in §7
  around printed pp. 31–33, and its conditional lower-bound results in the
  paper's lower-bound section. These are dynamic join results, not an HSM
  incrementalization theorem.
- Scope/mapping: the row correctly screens the work out because fixed triangle
  joins and OMv-conditional tradeoffs do not encode HSM Source repair,
  observer-relative semantics, or physical witnesses.
- Exact correction: restore published author order and replace the topic list
  with exact section/proposition/printed-page anchors for whichever update,
  rebalancing, bound, and lower-bound claims are retained. Licence wording is
  conservative. Count effect: `-1` opened pending correction; restored
  afterward.

## W2-1 deep artifacts

### w02-a1-001 — PASS

- Reopened: [CWI report PDF](https://ir.cwi.nl/pub/4497/04497D.pdf), 2026-08-26.
  Complete original report accessible.
- Identity/authority: exact title and published author order; institutional
  report copy.
- Anchor/claim: §2.1's action structures and §2.2's semantics, report
  pp. 11–13, especially equation (2.2), establish the world/event product and
  product accessibility relation.
- Scope/mapping/memo: the row and memo retain finite Kripke/action assumptions,
  explicit multiplicative state growth, observer coordinate, and the absence
  of HSM Stable Cards, copies, Sources, hierarchy, and Repair. The memo gives a
  bisimulation/correlation counterexample and JAX/batch consequences.
- Licence: no reuse licence is stated; the report carries institutional
  copyright. `licence:not-stated` is therefore accurate under the protocol.
  Count effect: `0` opened, `0` deep.

### w02-a1-002 — PASS

- Reopened: [DTU-hosted PDF](https://www2.compute.dtu.dk/~tobo/bolaea_epis.pdf),
  2026-08-26. The browser parser returned an internal error, but direct HTTP
  returned a substantive PDF (HTTP 200, `application/pdf`), whose rendered text
  and cited pages were inspected.
- Identity/authority: exact title, Thomas Bolander and Mikkel Birkegaard
  Andersen, 2011; original paper.
- Anchor/claim: Definitions 8–10, printed pp. 15–16, define epistemic states,
  designated-world product update, and applicability. These support exact
  observer/world recurrence, not an HSM performance claim.
- Scope/mapping/memo: the ledger and memo preserve explicit finite-state/event
  assumptions and identify convention priority, physical witnesses, Repair,
  and static-JAX latency as missing. The designated-world counterexample and
  state-growth analysis are consistent.
- Licence: the PDF bears 2011 Lavoisier copyright but states no reuse licence;
  `licence:not-stated` is accurate. Count effect: `0` opened, `0` deep.

### w02-a1-005 — PASS

- Reopened: [arXiv v1 PDF](https://arxiv.org/pdf/2307.15451v1), 2026-08-26.
  Complete original manuscript accessible.
- Identity/authority: exact title, author order, and pinned version.
- Anchor/claim: §3.3 Definition 19, Lemma 1, and Theorem 1, printed pp. 9–10,
  establish union update, sharing of unchanged subpossibilities, and the stated
  relation to product update. The paper itself preserves a worst-case caveat.
- Scope/mapping/memo: the row does not convert reported practical advantages
  into a bound. The memo maps recursive possibilities to observer-keyed state,
  preserves physical/Source/Repair gaps, and gives history, ambiguity, JAX,
  batch, and invalidation analysis with a correlation counterexample.
- Licence: no reuse licence is stated in the manuscript; the row does not infer
  one. Count effect: `0` opened, `0` deep.

### w02-a1-016 — PASS

- Reopened: [author-hosted POPL PDF](https://www.cis.upenn.edu/~alur/Popl11.pdf),
  2026-08-26. Complete original paper accessible.
- Identity/authority: exact title and author order.
- Anchor/claim: §2.2, §2.5 Propositions 1–2, printed pp. 2–4, and §5.4,
  pp. 11–12, establish the single-pass copyless transducer model and its stated
  expressiveness/decidability boundaries.
- Scope/mapping/memo: the memo does not conflate deterministic finite control
  with correlated HSM route sets, backward repair, or physical feasibility. It
  supplies route-state mapping, a route-correlation counterexample, conditional
  bound, fixed arena, and batch implications.
- Licence: ACM copyright/permission notice is present; no separate open reuse
  licence is stated. Count effect: `0` opened, `0` deep.

### w02-a1-017 — REVISE

- Reopened: [LMCS PDF](https://fsl.cs.illinois.edu/publications/rosu-chen-2012-lmcs.pdf), 2026-08-26. Complete original article accessible; title/authors exact.
- Anchor/claim: §8 Figure 3 Algorithm `B<X>` and Corollary 4, printed
  pp. 32–34, plus Definitions 15, 20, and 21, support the compatible-binding
  table invariant and its finite-but-not-constant scope. The HSM mapping,
  append-only incompatibility, Repair counterexample, route-growth bound, and
  JAX arena discussion in the memo are consistent.
- Licence failure: the article's first page explicitly displays a Creative
  Commons notice. The row says `licence:not-stated`; the memo narrows this to
  “no reusable software licence,” which does not record the article's content
  licence status. The PDF text does not identify the exact CC variant, so the
  audit does not invent one.
- Exact correction: change the ledger note to `licence: Creative Commons
  notice on article p. 1; exact variant not identified in the opened PDF` and
  make the memo distinguish that article licence notice from any absent
  software-specific licence. Count effect: `-1` opened and `-1` deep pending
  correction; both restored afterward.

### w02-a1-018 — REVISE

- Reopened: [author-hosted PDF](https://www.cs.man.ac.uk/~regerg/papers/fm12.pdf),
  2026-08-26. Complete original conference paper accessible.
- Identity failure: the published title is **“Quantified Event Automata:
  Towards Expressive and Efficient Runtime Monitors,”** not the shortened
  “Quantified Event Automata.” Published authors are Howard Barringer, Yliès
  Falcone, Klaus Havelund, Giles Reger, and David Rydeheard; the optional author
  field is absent.
- Anchor/claim: §3.1 Definitions 2–5, §3.2 Definitions 6–7, and §4,
  printed pp. 3–8, do support guarded parameter bindings, assignments,
  nondeterministic configurations, and quantified aggregation.
- Scope/mapping/memo: the memo preserves append-only operation, active-binding
  growth, missing physical/Source/hierarchy semantics, Stable-Card keys,
  provenance, Repair counterexamples, and fixed-arena overflow. It is
  substantively consistent after the title correction.
- Licence: no reuse licence is stated in the opened author manuscript.
- Exact correction: use the full published title above; add authors in published
  order for metadata completeness. Count effect: `-1` opened and `-1` deep
  pending title correction; both restored afterward.

### w02-a1-032 — REVISE

- Reopened: [UCI-hosted PDF](https://ics.uci.edu/~dechter/publications/r218.pdf),
  2026-08-26. Complete original AAAI paper accessible; title exact.
- Metadata failure: the paper is ©/published **2015**, not 2014. Published
  authors are Rina Dechter, Levi H. S. Lelis, and Lars Otten; the optional author
  field is absent.
- Anchor/claim: Definitions 1–2 and Propositions 1–2, printed pp. 1–3, support
  context separator sufficiency and dead/active cache analysis. The memo
  correctly strengthens the HSM analogue to a full normalized residual rather
  than claiming an ordinary fixed pseudo-tree context is sufficient.
- Scope/mapping/memo: no-sharing adversaries, complete Source/observer/route
  keys, exact equality, invalidation, key cost, JAX memory, and dynamic-order
  distinctions are explicit and consistent. Empirical cache effectiveness is
  not presented as a guarantee.
- Licence: ©2015 AAAI, all rights reserved; no open reuse licence is stated, so
  `licence:not-stated` is acceptable but the copyright can be made explicit.
- Exact correction: set `publication_year` to `2015`; add the published author
  order for metadata completeness. Count effect: `-1` opened and `-1` deep
  pending year correction; both restored afterward.

### w02-a1-035 — PASS

- Reopened: [Waterloo-hosted AAAI PDF](https://cs.uwaterloo.ca/~vanbeek/Publications/aaai06.pdf), 2026-08-26. Complete original paper accessible.
- Identity/authority: exact title; authors Wei Li, Peter van Beek, and Pascal
  Poupart; 2006. The schema makes the omitted author field optional.
- Anchor/claim: “Dynamic Decomposition” and the component-cache discussion,
  PDF/printed pp. 2–4, plus Experiments 2–3, pp. 5–6, support cross-instance
  component reuse and also expose overhead/negative cases.
- Scope/mapping/memo: the ledger and memo accurately limit the result to
  empirical behavior of CNF-encoded Bayesian inference. Full residual equality,
  observer and Source changes, Repair, invalidation, no-hit cases, JAX table
  memory, and batch conflict are explicit.
- Licence: ©2006 AAAI, all rights reserved; no open reuse licence is stated.
  Count effect: `0` opened, `0` deep.

### w02-a1-037 — PASS

- Reopened: [author-hosted PDF](https://homes.cs.washington.edu/~beame/papers/cachet.pdf), 2026-08-26. Complete original paper accessible.
- Identity/authority: exact title and published author order.
- Anchor/claim: Table 1/component definition, printed pp. 21–22; Lemma 1 and
  Theorem 1, pp. 23–24; Tables 3–4/Theorem 2, pp. 24–25; and §4, p. 25,
  establish the stale-cache example, the paper's sibling/descendant invalidation
  rule, and implementation/cache behavior.
- Scope/mapping/memo: the ledger and memo do not apply the theorem outside its
  learned-clause/CNF preconditions. HSM Source/Repair changes, complete keys,
  branch-width risk, eviction/recomputation, JAX representation, batch memory,
  and a concrete stale-entry mapping are all explicit.
- Licence: no open reuse licence is stated in the author manuscript. Count
  effect: `0` opened, `0` deep.

## W2-1 sampled non-deep artifacts

### w02-a1-003 — REVISE

- Reopened: [official AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/9665/9524), 2026-08-26. Complete original proceedings paper accessible; title exact.
- Anchor failure: the row says “§3 epistemic states and §4 compilation.” In the
  source, §2 is “Specification,” §3 is “A Classical Encoding,” and §4 is
  “Conditioned Mutual Awareness.” The current anchor reverses/mislabels the
  relevant sections.
- Claim scope: §2 and §3 support a perspectival restricted multi-agent
  epistemic planning problem and its classical fluent/operator encoding. The
  row's finite modal-depth/restricted-language assumptions and HSM physical,
  Source, online-query, and correction gaps remain sound.
- Exact correction: anchor `§2 Specification, proceedings pp. 3327–3328, and
  §3 A Classical Encoding, pp. 3328–3330, especially Definition 2`; add the
  published authors Christian Muise, Vaishak Belle, Paolo Felli, Sheila
  McIlraith, Tim Miller, Adrian R. Pearce, and Liz Sonenberg. Record ©2015 AAAI,
  all rights reserved, rather than generic `not-stated` if copyright provenance
  is desired; no open reuse licence is stated. Count effect: `-1` opened pending
  anchor correction; restored afterward.

### w02-a1-009 — REVISE

- Reopened: [arXiv v1 PDF](https://arxiv.org/pdf/2203.06744v1), 2026-08-26.
  Complete 61-page original manuscript accessible; title/authors exact.
- Anchor failure: the paper has seven numbered sections; the ledger cites a
  nonexistent “§9 action iteration.” Its contents list places update/action
  operations in §§2.2–2.7, completeness in §§5–6, and expressivity in §7.
- Claim scope: the manuscript does substantiate sharp completeness,
  decidability, finite-model, and expressivity distinctions for its stated DEL
  languages. Those metalogical results still provide no small canonical HSM
  online state or latency bound, so screening out remains correct.
- Exact correction: replace the anchor with `§§2.2–2.7, printed pp. 7–12
  (updates, action/program models, operations, signatures); §§5–6, pp. 26–51
  (action rule and completeness); §7, pp. 52–60 (expressivity and finite-model
  boundary)`. Remove all reference to §9. Licence remains not stated for the
  opened arXiv manuscript. Count effect: `-1` opened pending correction;
  restored afterward.

### w02-a1-019 — PASS

- Reopened: [author-hosted SIGMOD PDF](https://people.cs.umass.edu/~yanlei/publications/sase-sigmod08.pdf), 2026-08-26. Complete original paper accessible.
- Identity/authority: exact title and published author order.
- Anchor/claim: §§3.1–3.2, proceedings pp. 149–151; §§4.1–4.2,
  pp. 151–152; and §§5.1–5.2, pp. 153–155, support the buffered NFA,
  simultaneous nondeterministic runs, and shared versioned buffer.
- Scope/mapping: the row explicitly rejects event-selection policies as HSM
  pruning and records append-only ordering, unbounded runs, no Repair, and no
  physical/observer semantics. The shared immutable-layout analogy is therefore
  narrowly and accurately scoped. No deep memo is expected.
- Licence: ACM permission notice is present on p. 1 and accurately recorded.
  Count effect: `0` opened.

### w02-a1-027 — REVISE

- Reopened: [arXiv/LMCS PDF](https://arxiv.org/pdf/1202.3957v2), 2026-08-26.
  Complete original article accessible.
- Identity failure: the published title is **“Alternating register automata on
  finite data words and trees,”** not “...finite words and trees.”
- Anchor failure: the automata model is introduced in the data-word part,
  especially §3; the data-tree automaton begins in §5, not §4. The present
  “§4 tree extension” anchor is false.
- Claim scope: the article's one-register decidable fragments and severe
  complexity/undecidability boundaries support the rejection of a direct
  multi-register HSM route machine. The row does not claim bounded HSM state.
- Licence failure: the article displays a Creative Commons notice, so
  `licence:not-stated` is inaccurate; the exact variant is not identified in
  the opened PDF text and must not be guessed.
- Exact correction: use the full title above; anchor `§3, especially Definition
  3.1 and Theorem 3.5, printed pp. 10–14 (data-word automaton/emptiness), and
  §5, beginning p. 25 (data-tree automaton)`, with any complexity statement
  tied to its exact theorem. Record `Creative Commons notice on article p. 1;
  exact variant not identified`. Count effect: `-1` opened pending correction;
  restored afterward.

### w02-a1-031 — REVISE

- Reopened: [Wisconsin technical-report PDF](https://research.cs.wisc.edu/techreports/1970/TR88.pdf), 2026-08-26. Direct HTTP returned the complete 12-page scanned report; the browser recognized the PDF but exposed no text, so the cited pages were visually rendered and inspected.
- Identity/authority: exact title, Albert L. Zobrist, 1970; official
  institutional report.
- Anchor failure: “General Description” is not the report's heading. The
  rendered heading is “Description of the Method.” The existing note is thus
  not an exact recoverable anchor.
- Claim scope: the introduction/report p. 2 explicitly permits collision-caused
  wrong values, while “Description of the Method,” report p. 3, gives the
  feature-key XOR update. This supports only an incremental fingerprint
  accelerator; the row correctly requires full HSM residual equality and
  rejects unchecked collisions.
- Exact correction: anchor `Introduction, report pp. 1–2 (collision/error
  qualification), and Description of the Method, report p. 3 (feature-key XOR
  update)`. Licence is not stated. Count effect: `-1` opened pending correction;
  restored afterward.

### w02-a1-044 — REVISE

- Reopened: [direct journal PDF](https://spinroot.com/spin/Doc/fmsd98.pdf),
  2026-08-26. A later browser attempt encountered a Cloudflare interstitial,
  but direct HTTP returned the substantive PDF and its full text was inspected.
- Identity/authority: exact title, Gerard J. Holzmann, 1998; original paper.
- Anchor failure: §1 is the introduction, §§2–3 analyze bitstate hashing and
  alternatives, §4 is measurement/accuracy, §5 the hash factor, §6 sequential
  multihash, and §7 the conclusion. The row's “§1 method and §§6–7
  coverage/accuracy” mislocates the main method and accuracy evidence.
- Claim scope: the source deliberately allows collision-induced omissions and
  measures/estimates coverage. This directly supports screening out
  fingerprint-only HSM visited-state suppression; it does not support any
  exact fallback claim.
- Exact correction: anchor `§§1–2, journal pp. 289–294 (goal, method, and
  analysis); §4 including Accuracy of the Predictions, pp. 297–299; §6
  Sequential Multihash and its accuracy subsection, pp. 301–303; §7, p. 304`.
  Licence is not stated in the opened copy. Count effect: `-1` opened pending
  correction; restored afterward.

## Cross-artifact conclusions

1. **No source was substantively fabricated or irrelevant.** All 33 URLs resolve
   to the claimed broad work family, and every artifact contains material
   relevant either to a retained analogy or to a concrete rejection.
2. **The frozen accepted count is not presently audit-clean.** Sixteen rows fail
   required exactness in title, anchor, stated assumption, publication year,
   author order, or licence note. Under the protocol's rule that an unrecoverable
   anchor loses opened status until corrected, they should not count yet.
3. **Five deep rows need correction.** `w01-a1-009` and `w01-a1-039`, plus
   `w02-a1-017`, `w02-a1-018`, and `w02-a1-032`, reduce the audited deep count
   from 21 to 16 pending repair. Their algorithmic HSM analyses remain
   substantively usable once metadata/licence facts are fixed.
4. **Claims remain conservative overall.** I found no instance in this slice
   where a source-specific amortized, randomized, empirical, decidability, or
   graph result was promoted to a proved HSM worst-turn bound. The rows and deep
   memos generally preserve observer coordinates, correlated worlds/routes,
   physical-copy semantics, Source/Repair invalidation, static-JAX constraints,
   and no-sharing or exponential-growth adversaries.
5. **Licence corrections do not authorize code copying.** The CC notices concern
   article content. This audit neither reviewed reusable implementations nor
   grants prototype code-reuse approval.

Overall verdict: **REVISE BEFORE MERGE COUNTING**. There are no permanent
removals, but the merged ledger must incorporate and independently revalidate
the exact corrections above before claiming these 33 opened and 21 deep
artifacts.

## Superseding applied corrections and validation

Applied and revalidated: 2026-08-26. This section supersedes the provisional
count and `REVISE BEFORE MERGE COUNTING` verdict above. No artifact ID,
disposition, or quota count was changed.

### W1-1 corrections

- `w01-a1-004`: replaced the misattributed soft-threshold label with the
  source's two-way sparse and one-way dense topological-number searches and
  anchored §2 Steps 1--5 and Theorem 4 in the ledger and findings.
- `w01-a1-005`: removed the unanchored oblivious-update-sequence assumption and
  recorded Theorem 1.1, §2.2/§2.4, and Appendix A for the expected randomized
  insertion-only bound and proof.
- `w01-a1-009`: restored the published title, including its original
  “Mantaining” spelling, in the ledger and deep source label.
- `w01-a1-017`: replaced the topic-only note with exact §1.1, §3, §6, §7, and
  §8.2 journal-page anchors.
- `w01-a1-023`: corrected “in” to “with” in the published title and anchored
  §2's world DAG/add-delete effects and the merge Theorems 1--3.
- `w01-a1-032`: directly reopened a clean author-uploaded copy to resolve the
  ledger PDF's damaged text encoding. The row is now anchored to §1's taxonomy,
  §3.1's stored derivation counts, §4.2's self-maintenance, and §4.3's
  partial-reference maintenance. Its technique and relevance were narrowed
  from generic “auxiliary views” to the retained partial information the source
  actually specifies; the row remains substantive and counted.
- `w01-a1-039`: recorded the article's CC BY 3.0 notice and URL in the ledger
  and deep memo, while explicitly separating the article-content licence from
  software reuse.
- `w01-a1-045`: restored the published author order and anchored the
  query-specific `ApplyUpdate` sections/Propositions 16, 18, 21, 25, and 29,
  rebalancing Figure 16/Propositions 32--33, and §9's conditional lower bounds.

The W1 findings now contain direct links and exact anchors for all eight
corrected rows; its query log no longer attributes soft-threshold search to
`w01-a1-004`.

### W2-1 corrections

- `w02-a1-003`: corrected the section mapping to §2 Specification and §3 A
  Classical Encoding/Definition 2, added all seven authors in published order,
  and recorded © 2015 AAAI/no open reuse licence.
- `w02-a1-009`: removed the nonexistent §9 anchor and replaced it with
  §§2.2--2.7, §§5--6, and §7 for operations, completeness, expressivity, and
  finite-model boundaries in the ledger and findings.
- `w02-a1-017`: recorded the article's Creative Commons notice without
  inventing its exact variant, and distinguished it from an absent
  software-specific licence in both ledger and deep memo.
- `w02-a1-018`: restored the full published title and all five authors in
  published order; the deep heading now carries the full title.
- `w02-a1-027`: inserted “data” in the published title, replaced the false §4
  tree anchor with §3 Definition 3.1/Theorem 3.5 and §5's data-tree model, and
  recorded the article's unspecified-variant Creative Commons notice. The
  findings row was corrected in parallel.
- `w02-a1-031`: replaced the nonexistent “General Description” heading with
  the Introduction's collision qualification and “Description of the Method”
  feature-XOR anchor in the ledger and findings.
- `w02-a1-032`: corrected publication year to 2015, added Dechter, Lelis, and
  Otten in published order, and recorded © 2015 AAAI/no open reuse licence in
  the ledger and deep memo.
- `w02-a1-044`: redistributed the bitstate method and accuracy anchors across
  §§1--2, §4, §6, and §7 in the ledger and findings.

### Validation and restored counts

- Both JSONL fragments parse with `jq` and pass the protocol/schema required
  keys, allowed properties, field types, controlled source-type/disposition
  vocabularies, canonical-locator rule, and deep-path rule.
- The combined 90 rows have unique IDs, direct locators, and canonical
  locators. No duplicate row or hidden canonical collision was introduced.
- W1-1 remains 45 opened artifacts: 12 deep, 28 supporting, and 5 screened
  out. W2-1 remains 45: 9 deep, 33 supporting, and 3 screened out. Both have
  zero `duplicate` rows.
- All 21 deep paths exist and every deep source resolves through its direct or
  canonical link in the owning memo. All 16 corrected direct locators resolve
  from the owning findings artifact; W2-1's complete 45-row findings table also
  matches every ledger direct locator.
- The audited slice is restored from the provisional 17 opened/16 deep count
  to all 33 opened artifacts and all 21 deep artifacts. There are no unresolved
  rows and no removals.
- The seven touched research artifacts remain below 1,000 physical lines,
  contain no Python callables, have final newlines, and pass trailing-whitespace
  and patch-whitespace checks. `source-ledger-index.md`, reports, candidates,
  protected files, and Audit B/C artifacts were not edited by this repair.

Superseding verdict: **PASS FOR THE AUDITED SOURCE-COUNT CONTRACT**. This is a
source-coverage result only; it does not promote any algorithm or establish an
HSM latency or semantic-qualification gate.
