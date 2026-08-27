# Coverage reopen audit B

Date: 2026-08-26  
Reviewer: independent lane B (`/root/formulations_semantic_review`)  
Artifacts audited: 33 (23 `deep`, 6 `supporting`, 4 `screened-out`)

## Verdict

`REVISE`

All 33 recorded locators were reopened directly and the recorded internal
anchors were checked against the substantive source. Thirteen rows pass as
recorded, twenty require correction, and none requires permanent removal. The
most important faults are three wrong author records, one paper-version
identity mismatch, one truncated published title, an anchor to a nonexistent
third algorithm, and missing arXiv revision pins. Technical mappings were
generally conservative; no reviewed source supplies HSM semantic parity or a
JAX latency bound.

Under `research-protocol.md` Sections 2.2, 2.3, 5.1, and 6, `REVISE` rows are
excluded from accepted/deep counts until their ledger and, where named below,
deep memo are corrected and rechecked. Across the two complete fragments this
changes the provisional accepted count from 92 to 72 and the deep count from
23 to 8. All twenty are repairable, so after exact correction and recheck the
counts can return to 92 and 23, subject to later merged-ledger deduplication.

## Deterministic sample

Before reopening, the control sample was fixed as the lexicographically first
eligible row in each available primary formulation stratum (`B2`, `C3`, `C5`,
`B3`, `C1`, `C2`), separately for supporting and screened-out dispositions.
This yielded:

- supporting: `w01-a3-004`, `w01-a3-010`, `w01-a3-033`, `w02-a2-001`,
  `w02-a2-016`, `w02-a2-032`;
- screened-out: `w01-a3-012`, `w01-a3-029`, `w02-a2-007`,
  `w02-a2-019`.

`C5` and `C2` had no eligible screened-out row. The other 23 rows are every
deep row in `w1-3-ledger.jsonl` and `w2-2-ledger.jsonl`.

## Wave 1, agent 3: every deep artifact

### w01-a3-001 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1302.3572` (the delivered file identifies arXiv v1).
- PASS: published PDF title and author; UAI work identity; Sections 2--3,
  Figure 3, and Theorem 3.2 at printed pp. 214--216; induced-width claim,
  assumptions, HSM limitation, not-stated licence result, and deep-memo scope.
- Correction: Section 5.1 requires the opened revision in both fields. Set
  `locator` to `https://arxiv.org/pdf/1302.3572v1` and add `version:arXiv v1`
  to `notes`; retain canonical `https://arxiv.org/abs/1302.3572`.

### w01-a3-002 — PASS

- Reopened 2026-08-26:
  `https://cdn.aaai.org/AAAI/1990/AAAI90-001.pdf`.
- Verified the published title, Eugene C. Freuder, AAAI primary provenance,
  Section 3, Algorithm W, and Theorems 1--5 across printed pp. 6--8. The
  partial-k-tree/domain-product qualifications, HSM incompatibilities, AAAI
  copyright note, and deep memo match the source.

### w01-a3-003 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/cs/0610174` (arXiv API and PDF resolve to v2).
- PASS: title/authors, Sections 3--4, the finite table recurrence and Theorem 1,
  exact counting bound, decomposition assumptions, HSM caveats, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/cs/0610174v2` and record `version:arXiv v2` in notes.

### w01-a3-009 — PASS

- Reopened 2026-08-26:
  `https://www.cs.ubc.ca/~murphyk/Teaching/Papers/GDL.pdf`; provenance was
  cross-checked at the recorded Caltech author repository.
- Verified the title and author order, MPF and commutative-semiring treatment
  in Section II, exact junction-tree scheduling in Section III, and complexity
  in Section V (printed pp. 327--339). The source expressly limits exactness to
  the junction-tree condition. The IEEE/reprint licence note and deep memo are
  in scope and do not transfer loopy or probabilistic claims to HSM.

### w01-a3-013 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1504.04044` (latest delivered revision is v7).
- PASS: title/authors; InsideOut, Algorithm 1, Theorem 5.5, Definition 5.10,
  equivalent-order discussion, fractional-width assumptions, HSM quantifier
  counterexample, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/1504.04044v7` and add `version:arXiv v7` to notes.

### w01-a3-014 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/2008.08748` (v1).
- PASS: title/authors; planning/execution split; Sections 3--6; Theorems 1--2;
  project-join recurrence; executor comparison; assumptions, HSM mapping, and
  deep memo.
- Correction: the paper contains Algorithms 1 and 2 only. Its text refers to
  “Algorithm 3 of [48]”; that is not a third DPMC algorithm. Change the anchor
  to `Sections 3-6, Algorithms 1-2, Theorems 1-2, printed pp. 4-16`. Also set
  `locator` to `https://arxiv.org/pdf/2008.08748v1` and record arXiv v1.

### w01-a3-015 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/quant-ph/0511069` (v7).
- PASS: title/authors, Theorems 4.5--4.6, Section 5 expander construction,
  line-graph/treewidth qualification, HSM mixed-domain caveat, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/quant-ph/0511069v7` and record `version:arXiv v7`.

### w01-a3-016 — REVISE

- Reopened 2026-08-26:
  `https://drops.dagstuhl.de/storage/00lipics/lipics-vol135-tqc2019/`
  `LIPIcs.TQC.2019.10/LIPIcs.TQC.2019.10.pdf`, plus the owning DROPS record
  `https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.TQC.2019.10`.
- PASS: title/author, Definitions 1--5, Theorems 1--2, printed
  pp. 10:2--10:10, work/space/parallel distinctions, assumptions, HSM limits,
  and deep memo.
- Correction: the PDF footer says only `Creative Commons License CC-BY`; the
  authoritative DROPS record identifies `Creative Commons Attribution 3.0
  Unported`. Replace “CC-BY-3.0 stated in paper” with
  `licence:CC-BY-3.0; version from owning DROPS record; PDF footer says CC-BY`.

### w01-a3-019 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1908.04381` (v2).
- PASS: title/authors, Sections 3--5, Algorithm 1, contraction-tree mapping and
  correctness result, exact-vs-Boolean caveats, JAX limits, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/1908.04381v2` and record `version:arXiv v2`.

### w01-a3-020 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1805.00475` (v2).
- PASS: title/author order; Section 2.1, equations (1)--(8), OR and COPY tensor
  construction; exact shared-index interpretation; overflow/HSM caveats; and
  deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/1805.00475v2` and record `version:arXiv v2`.

### w01-a3-043 — REVISE

- Reopened 2026-08-26: immutable JAX commit source rooted at
  `https://github.com/jax-ml/jax/tree/80e1c94de63e7f89667cdf35f38d8fe298e97a50`,
  including every file named in notes and `LICENSE`; the commit and release page
  identify JAX 0.4.33.
- PASS: source title/identity; Apache-2.0; `scan` and fixed-carry checks;
  primitive/lowering registrations; `while_loop`, `fori_loop`, segment update,
  bitwise operations and logical reductions; HSM/JAX limitations in the memo.
- Correction: the notes' `loops.py` ranges stop at 2124, but the deep memo also
  claims direct inspection of `associative_scan`, whose definition begins at
  line 2182. Add `loops.py lines 2179-2280` (or narrow the memo to exclude that
  inspection claim). The existing immutable file/commit anchors otherwise pass.

### w01-a3-045 — REVISE

- Reopened 2026-08-26:
  `https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf`; also reopened the recorded
  canonical page `https://www.cs.cmu.edu/~scandal/papers/CMU-CS-90-190.html`.
- PASS: title/author, Sections 1.2--1.3, Theorem 1.1, scan/compaction/split
  content at printed pp. 39--48, PRAM qualifications, not-stated licence, and
  deep memo.
- Correction: the inspected PDF is the 1993 book-chapter version with printed
  pp. 35--60, while the canonical page identifies technical report
  CMU-CS-90-190 (November 1990). Align one work version: either keep the 1993
  PDF/year and canonicalize to that inspected chapter, or inspect and cite the
  1990 report with its own year/anchors. Do not mix the two bibliographies.

### w01-a3-046 — PASS

- Reopened 2026-08-26:
  `https://research.nvidia.com/sites/default/files/pubs/2012-02_Scalable-GPU-Graph/ppo213s-merrill.pdf`.
- Verified the title and author order, ACM/PPoPP work identity and copyright,
  Sections 3.1--3.3 and 4 at printed pp. 117--123, prefix-sum frontier
  expansion/compaction, and the source's BFS work claim. The deep memo correctly
  rejects transferring monotone visited semantics or CUDA timings to HSM.

## Wave 1, agent 3: sampled controls

### w01-a3-004 — REVISE (supporting)

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/cs/9812022` (v1).
- PASS: title/author order; Sections 3--5 and Theorems 4.6 and 5.4; bounded
  hypertree-width assumptions and HSM incompatibilities; Elsevier copyright.
- Correction: set `locator` to
  `https://arxiv.org/pdf/cs/9812022v1` and record `version:arXiv v1`.

### w01-a3-010 — PASS (supporting)

- Reopened 2026-08-26:
  `https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf`.
- Verified published title/authors, ETH author-copy provenance, Sections
  II--III and VI at printed pp. 499--511, exactness only for cycle-free factor
  graphs, IEEE copyright, and the stated HSM non-transfer conditions.

### w01-a3-033 — PASS (supporting)

- Reopened 2026-08-26:
  `https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html` and the
  immutable JAX 0.4.33 source cross-reference `w01-a3-043`.
- Verified the official API Notes: one lowered WhileOp and fixed shape/dtype
  carry. Although the docs URL is unversioned, notes explicitly give the
  version-relevant immutable-source check. Apache-2.0 and the limitation that
  the primitive supplies no semantic/queue bound are correctly recorded.

### w01-a3-012 — REVISE (screened-out)

- Reopened 2026-08-26:
  `https://www.ijcai.org/Proceedings/97-2/Papers/073.pdf`.
- PASS: official IJCAI primary source; Sections 2--4, mini-bucket partitions,
  Theorems 3.4 and 4.2, approximation/bound semantics, rejection for exact HSM,
  and proceedings licence note.
- Correction: the published paper has one author, Rina Dechter. Irina Rish is
  thanked for comments but is not an author. Set `authors:["Rina Dechter"]`.

### w01-a3-029 — REVISE (screened-out)

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1912.03014` (v2).
- PASS: the directly inspected MPS/SVD truncation is lossy, so the rejection as
  an exact HSM fallback is supported; assumptions and not-stated licence stand.
- Corrections: use the complete published title, `Contracting Arbitrary Tensor
  Networks: General Approximate Algorithm and Applications in Graphical Models
  and Quantum Circuit Simulations`; pin the locator to
  `https://arxiv.org/pdf/1912.03014v2`; record arXiv v2. The letter does not have
  generic numbered “Sections 2--4”; replace that anchor with the main-text
  `Contracting arbitrary tensor network` discussion and swap/contract/merge
  SVD-truncation passages at printed pp. 1--3 (plus exact figure/equation if
  retained).

## Wave 2, agent 2: every deep artifact

### w02-a2-002 — REVISE

- Reopened 2026-08-26:
  `https://digicoll.lib.berkeley.edu/record/137324/files/ERL-96-75.pdf`.
- PASS: Berkeley primary report, title, Definitions 2.1--2.4, Theorem 2.1,
  Figure 3 CASE recursion/product bound, Section 7 ordering, copyright/reuse
  notice, HSM mapping, and deep memo.
- Correction: the second published author is **Tiziano Villa**, not Timothy
  Villa. Correct the ledger author list; the memo does not rely on the typo.

### w02-a2-009 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1401.3448` (v1).
- PASS: title, AOMDD definitions, BE-AOMDD Algorithm 2, semantic-treewidth
  result and hardness, exact factorization assumptions, HSM separator caveat,
  AI Access Foundation copyright, and the substantive memo analysis.
- Corrections: the published first author is **Robert Mateescu**, not Arthur
  Choi. Change both the ledger author list and deep memo source line to
  `Mateescu, Dechter, and Marinescu`. Pin `locator` to
  `https://arxiv.org/pdf/1401.3448v1` and record arXiv v1.

### w02-a2-013 — PASS

- Reopened 2026-08-26: `https://d-nb.info/1119846765/34`.
- Verified title/authors, Results 1--2, Definition 16, Theorems 17 and 19,
  bounded-degree lower-bound scope, explicit non-HSM-reachability caveat,
  CC-BY-4.0 notice, and deep memo. The row properly uses the paper to reject a
  universal compactness inference, not to claim an HSM lower bound.

### w02-a2-017 — PASS

- Reopened 2026-08-26:
  `https://db.cs.berkeley.edu/cs286/papers/variant-sigmod1997.pdf`.
- Verified title/authors, Definition 2.1 and Theorem 2.1, Section 4 range
  algorithms, exact information-equivalence scope, prebuilt-row assumptions,
  HSM non-transfer, ACM permission notice, and deep memo.

### w02-a2-020 — PASS

- Reopened 2026-08-26:
  `https://pages.cs.wisc.edu/~jignesh/publ/BitWeaving.pdf`.
- Verified title/author order, Sections 3 and 4.3, Algorithm 3 and Table 1 in
  Section 5.1, exact result-vector mechanics, scan/early-pruning distinctions,
  ACM copyright, HSM traffic derivation, and deep memo. No CPU result is
  presented as JAX evidence.

### w02-a2-022 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1402.6407` (v10).
- PASS: title/authors, Sections 2--4 and Algorithms 1--4, array/bitmap
  threshold and conversions, adaptive-control incompatibility, not-stated
  reuse licence, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/1402.6407v10` and record `version:arXiv v10`.

### w02-a2-031 — REVISE

- Reopened 2026-08-26:
  `https://scispace.com/pdf/symmetry-and-model-checking-3vke5d2wk6.pdf`; the
  canonical journal DOI landing and the authors' UT publication index were also
  reopened.
- PASS: the correspondence and observable-invariance claims are real and the
  HSM colored-automorphism caveats/deep analysis are conservative.
- Corrections: the recorded PDF is the 16-page CAV 1993 paper, printed
  pp. 463--478, not the 1996 journal article at DOI
  `10.1007/BF00625970`, pp. 105--131. Its Correspondence Lemma 3.1 and
  Theorems 3.2--3.4 occur at printed pp. 468--470, not pp. 109--112. Moreover,
  SciSpace is a mirror and cannot be the sole primary locator under protocol
  Section 3. Either (a) replace it with a publisher/author direct CAV source,
  canonical DOI `https://doi.org/10.1007/3-540-56922-7_38`, year 1993 and the
  corrected pages, or (b) directly inspect the full 1996 journal version and
  retain that DOI/year/pages. Align the ledger and deep memo to the chosen work.

### w02-a2-034 — REVISE

- Reopened 2026-08-26:
  `https://arxiv.org/pdf/1301.1493` (v1).
- PASS: title/authors, individualization-refinement and Theorem 5, canonical
  search/experiments, instance-sensitive cost, HSM encoding obligation,
  Elsevier-copyright caveat, and deep memo.
- Correction: set `locator` to
  `https://arxiv.org/pdf/1301.1493v1` and record `version:arXiv v1`.

### w02-a2-041 — PASS

- Reopened 2026-08-26:
  `https://ix.cs.uoregon.edu/~luks/symmetry.pdf`; author bibliography and DOI
  identity were cross-checked.
- Verified title/authors, Annals publication 41:19--45 (2004), natural
  lex-leader construction, Theorems 5.1--5.4, Sections 6.1--6.2 and 7,
  exponential/hard and restricted-positive scopes, Kluwer copyright, HSM
  non-transfer, and deep memo.

### w02-a2-044 — PASS

- Reopened 2026-08-26:
  `https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/CP05CondSymm.pdf`.
- Verified title/author order, author-hosted primary copy, Section 2 sub-CSP and
  conditional-symmetry definitions, Sections 3 and 5 activation/dynamic
  methods, conclusion, Springer copyright caveat, HSM invalidation
  counterexample, and deep memo.

## Wave 2, agent 2: sampled controls

### w02-a2-001 — PASS (supporting)

- Reopened 2026-08-26:
  `https://digicoll.lib.berkeley.edu/record/134075/files/ERL-90-125.pdf`.
- Verified title/authors, Berkeley report identity, Definitions 2.8--2.11 and
  Theorem 2.1 at printed pp. 8--10, fixed-order ROMDD canonicity, stated
  construction limitations, and the report's copying notice.

### w02-a2-016 — REVISE (supporting)

- Reopened 2026-08-26:
  `https://www.vldb.org/conf/1985/P448.PDF`.
- PASS: official VLDB source, title, bit-transposed organization and Boolean
  query evaluation at printed pp. 448--455, exact relevance/HSM caveats, and
  VLDB copying notice.
- Correction: the second published author is **Hsiu-Fen Liu**, not Hongjun
  Liu. Correct the author list.

### w02-a2-032 — PASS (supporting)

- Reopened 2026-08-26:
  `https://www.cs.cmu.edu/~emc/papers/Conference%20Papers/Exploiting%20Symmetry%20In%20Temporal%20Logic%20Model%20Checking.pdf`.
- Verified title/authors, author-hosted CAV copy, Sections 2--4 definitions and
  quotient preservation (including Theorem 5), Section 6 symbolic work,
  printed pp. 450--461, Springer copyright caveat, and the observable-label
  qualification used in the HSM mapping.

### w02-a2-007 — REVISE (screened-out)

- Reopened 2026-08-26: `https://meddly.sourceforge.io/` and its official
  `features.html` page.
- PASS: official project authority, supported diagram families, operation
  table, release history, compute-table and saturation statements, GNU LGPL v3,
  and rejection of a mutable host C++ manager on the JAX timed path.
- Correction: the official published expansion is `MEDDLY: Multi-terminal and
  Edge-valued Decision Diagram LibrarY`, not “Multi-terminal and Multi-valued
  Decision Diagram Library.” Replace the title exactly; retain the technique
  description that separately mentions MDD/MTMDD support.

### w02-a2-019 — PASS (screened-out)

- Reopened 2026-08-26:
  `https://sdm.lbl.gov/~kewu/ps/LBNL-49626.pdf`.
- Verified title/author order, LBNL report identity, WAH representation,
  propositions and compressed-size work claim in Sections 3--5, Section 8
  summary, not-stated reuse licence, and the rejection rationale: variable
  compressed streams do not give a static HSM hard envelope.

## Cross-check conclusions

- Title/work identity: 29 pass; `w01-a3-029`, `w01-a3-045`, `w02-a2-031`, and
  `w02-a2-007` need alignment or exact-title correction.
- Authors: four concrete ledger errors: `w01-a3-012`, `w02-a2-002`, and
  `w02-a2-016`; `w02-a2-009` also has the wrong first author in both ledger and
  memo.
- Substantive accessibility: 32 sources are direct primary/official/author
  sources; `w02-a2-031` is presently a mirror and remains pending a direct
  primary replacement or full journal inspection.
- Anchors: `w01-a3-014`, `w01-a3-029`, `w01-a3-043`, and `w02-a2-031` require
  exact corrections. Other recorded theorem/algorithm/printed-page anchors were
  recovered.
- Versioning: twelve arXiv rows require explicit immutable revision locators
  and notes: `w01-a3-001`, `003`, `004`, `013`, `014`, `015`, `019`, `020`,
  `029`, `w02-a2-009`, `022`, and `034` (twelve rows total).
- Claim scope/assumptions/HSM mapping: no row warrants removal. Deep memos
  consistently distinguish source theorems from HSM hypotheses except for the
  named bibliographic/anchor corrections.
- Licence: one wording repair is required for `w01-a3-016`; the remaining
  licence notes match the inspected paper/project notice or explicitly say
  not-stated.

Final audit disposition: **13 PASS, 20 REVISE, 0 REMOVE**. No source should be
permanently discarded based on this lane, but the twenty revised artifacts must
not contribute to accepted or deep quotas until correction and recheck.

## Superseding post-correction validation

Date: 2026-08-26

Validator: `/root/wave1_dynamic`, independent of the original audit-B reviewer

### Superseding verdict

`PASS AFTER CORRECTION`

All twenty `REVISE` rows have been corrected in their owning ledger and, where
the fact appears, in the owning deep memo and findings direct-source list. The
thirteen original `PASS` rows remain unchanged. Audit B's 33-artifact sample is
therefore now **33 PASS, 0 REVISE, 0 REMOVE**. This supersedes only the repair
status above; it does not change the technical candidate dispositions, supply
an HSM equivalence result, or provide JAX performance evidence.

### Correction recheck

| Correction class | Rechecked resolution |
| --- | --- |
| arXiv revision identity | `w01-a3-001` v1, `003` v2, `004` v1, `013` v7, `014` v1, `015` v7, `019` v2, `020` v2, `029` v2, `w02-a2-009` v1, `022` v10, and `034` v1 now use revision-pinned `locator` values, retain work-level canonical locators, and record the revision in `notes`. |
| published authors | `w01-a3-012` now lists only Rina Dechter; `w02-a2-002` lists Tiziano Villa; `w02-a2-009` lists Robert Mateescu, Rina Dechter, and Radu Marinescu in both ledger and memo; `w02-a2-016` lists Hsiu-Fen Liu. |
| title/work identity | `w01-a3-029` has the complete published title; `w01-a3-045` consistently identifies the inspected 1993 book chapter and canonicalizes to that author-hosted chapter; `w02-a2-007` has MEDDLY's official expansion; `w02-a2-031` consistently identifies the CAV 1993 paper. |
| exact anchors | `w01-a3-014` now names only DPMC Algorithms 1--2; `w01-a3-029` names the main-text swap/contract/merge SVD passages at printed pp. 1--3; `w01-a3-043` includes `loops.py` 2179--2280 for `associative_scan`; `w02-a2-031` uses Correspondence Lemma 3.1 and Theorems 3.2--3.4 at printed pp. 468--470. |
| licence wording | `w01-a3-016` now says the PDF footer states CC-BY while the owning DROPS record specifies CC-BY-3.0. |

For `w02-a2-031`, the mirror was replaced rather than retained. The direct
locator is now the complete publisher-hosted 16-page CAV paper:
`https://link.springer.com/content/pdf/10.1007/3-540-56922-7_38.pdf`.
The source was reopened substantively: §2 and the correspondence results are
present, the printed pagination is 463--478, Lemma 3.1 begins at p. 468, and
Theorems 3.2--3.4 span pp. 469--470. The canonical locator is the CAV DOI
`https://doi.org/10.1007/3-540-56922-7_38`; the 1996 journal DOI is no longer
mixed into this row.

### Machine validation

Both corrected JSONL fragments were parsed line by line and validated against
`prototypes/hsm-realtime/evidence/source-ledger.schema.json` with Draft 2020-12
and date-format checking:

```text
w1-3-ledger.jsonl: 47/47 rows schema-valid
w2-2-ledger.jsonl: 45/45 rows schema-valid
```

Additional deterministic checks established:

- 92 rows, 92 unique IDs matching `wNN-aN-NNN`, and 92 unique accepted
  canonical locators across the two fragments;
- every row has `opened:true`, a direct `locator`, a nonduplicate canonical
  locator, and `anchor`, `inspected`, `licence`, and `owner` evidence in notes;
- every one of the 92 direct locators occurs in its owning findings artifact;
- all 23 deep rows have non-null paths, all 23 files resolve, and every
  fragment-qualified path resolves to its source-specific heading;
- Wave 1 W1-3 remains 47 opened / 13 deep; Wave 2 W2-2 remains 45 opened /
  10 deep; and
- combined dispositions remain 23 `deep`, 57 `supporting`, 12 `screened-out`,
  and 0 `duplicate`.

The restored audit-B corpus count is therefore **92 distinct opened artifacts
and 23 deep artifacts**. All six edited research artifacts and this review are
below 1,000 physical lines; the ledger/deep/findings files have no trailing
whitespace or tab characters. No source-ledger index, candidate, report,
protected file, or audit A/C was touched.

### Remaining disposition

There are **no unresolved audit-B corrections and no removals**. Counts are
restored for these two within-agent fragments, still subject to the protocol's
later cross-agent canonical merge and deduplication. The repaired rows retain
their original analytical caveats and funnel verdicts; bibliographic recovery
does not promote any unprototyped candidate to `VIABLE`.
