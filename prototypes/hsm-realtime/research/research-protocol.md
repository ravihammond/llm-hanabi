# HSM Real-Time External Research Protocol

Status: prospective research protocol. This document defines how later agents
will search, inspect, count, classify, and report external algorithm evidence.
It does not itself add a source-ledger row or make a candidate claim.

## 1. Governing packet and scope

Every research agent must read these four artifacts before searching:

- [common problem packet](../formulations/common-problem-packet.md);
- [online and causal formulations](../formulations/online-causal-problems.md);
- [exact-query formulations](../formulations/exact-query-problems.md); and
- [SIMD and compiled formulations](../formulations/simd-compiled-problems.md).

Ledger rows must conform to the existing
[source-ledger schema](../evidence/source-ledger.schema.json). The common
packet's exact semantic invariants, audited capacities, full-path latency
boundary, and 16-part response contract remain controlling. Research breadth
does not relax any exactness or qualification gate.

Search engines, citation indexes, and secondary summaries may be used for
discovery. They are not reviewed artifacts and do not count toward an opened
or deep quota. An agent must inspect the direct source before making a ledger
row or a technical claim from it.

## 2. Counting unit and artifact states

### 2.1 One artifact

The counting unit is one intellectually distinct, directly inspectable work,
not one URL, browser tab, search result, format, page view, or formulation tag.
Examples are one paper, one official contest statement, one official editorial,
one edition of an algorithm text, one stable documentation page, or one
upstream repository at a pinned revision.

A source that maps to several formulations still counts once. It may list all
applicable formulation IDs, but one independent ID must be designated in the
agent's quota table as its primary assignment. `C3` is an implementation
sublens of `B2`, so tensor-contraction evidence is owned and counted under
`B2`, even when the row is tagged with both IDs. Multiple files inspected in
one repository normally constitute one repository artifact. They do not become
one artifact per file.

### 2.2 `opened`

An artifact is `opened` only when all of the following are true:

1. The agent loaded the direct source rather than a search snippet, citation,
   mirror summary, or third-party description.
2. Substantive content was accessible: the relevant paper/editorial sections,
   documentation body, problem and constraints, or implementation source. A
   title-only, abstract-only, paywall-only, or repository-homepage view is not
   enough.
3. The agent inspected at least one relevant internal anchor and recorded that
   anchor as described in Section 6.
4. The artifact is materially relevant to an assigned formulation. The ledger
   explains the exact relevance, assumptions, and incompatible assumptions.
5. The artifact has a schema-valid row with `opened: true` and an individual
   disposition.

An opened artifact can be `deep`, `supporting`, or `screened-out`. A directly
opened duplicate can be recorded as `duplicate` for auditability, but it is
excluded from all distinct-opened and deep totals.

### 2.3 `deep`

`deep` is a strict subset of opened. An artifact is deep only when the agent:

1. inspects every section needed to recover the relevant algorithm, data
   structure, invariant or theorem, proof idea, complexity, and preconditions;
2. inspects relevant implementation control flow and data layout when code is
   part of the evidence;
3. maps the external problem to HSM and maps every proposed external state or
   operation back to the exact HSM contract;
4. states which assumptions do not hold for HSM and gives at least one concrete
   HSM counterexample or failure construction;
5. derives the dependence on history, ambiguity, and the packet's hard
   capacities without treating an average case as a bound;
6. assesses static-shape JAX representation, batched behavior, memory, and
   invalidation where applicable;
7. reaches a candidate, supporting, or rejection consequence rather than
   merely summarizing the source; and
8. writes a reviewable deep-analysis memo and places its path in
   `deep_analysis_path`.

For a deep paper, exact section, theorem, algorithm, and printed page anchors
are required. For a contest artifact, record the problem ID and relevant
statement/editorial sections. For code, use an immutable revision plus file and
line anchors. For documentation, record its version and heading.

### 2.4 Dispositions

- `deep`: satisfies Section 2.3 and has a non-null, resolving
  `deep_analysis_path`.
- `supporting`: directly inspected and relevant, but not analyzed deeply enough
  to satisfy every deep criterion.
- `screened-out`: directly inspected far enough to establish a concrete
  analytical or semantic mismatch. The mismatch must be recorded; an
  irrelevant search hit is not a screened-out artifact.
- `duplicate`: directly inspected but canonicalizes to an already recorded
  artifact. `notes` must name the retained ledger ID and why the two are the
  same work.

Deep is an analysis depth, not an endorsement. A deeply analyzed rejection
keeps disposition `deep`; its rejection consequence is recorded in
`candidate` and `notes`.

## 3. Direct-source and primary-source rules

Technical claims should be grounded in the closest available primary source:

1. original paper from the publisher, DOI destination, proceedings, or an
   author-maintained preprint;
2. official contest statement and official editorial from the contest or judge;
3. official standard, project documentation, or release documentation;
4. official upstream source or reference implementation at an immutable commit;
5. an inspectable accepted contest solution tied to an official verdict, for
   implementation evidence only; or
6. an authoritative algorithm text or original-author notes for established
   background when no closer primary treatment is available.

An accepted solution shows that a particular program was accepted under the
stated judge data; it does not by itself prove a general theorem, worst-case
bound, or HSM suitability. A repository implementation establishes what that
revision does, not what all versions or all implementations do. Systems claims
about JAX/XLA must use official, version-relevant JAX, XLA, or compiler
documentation or source.

Blogs, Wikipedia, aggregators, generated summaries, search snippets, copied
editorials, repository forks, and unattributed solution reposts can only lead
to direct sources. They cannot be the sole support for a technical claim and
do not count toward the required corpus.

Where a primary source is inaccessible, record the coverage gap. Do not turn a
metadata or abstract page into an opened or deep artifact. If an authoritative
secondary text is used, label its role precisely and do not attribute a novel
claim to it.

## 4. Exact ledger contract

Each machine-readable row is one JSON object. The schema permits no additional
properties. The following fields are required exactly as named:

| Field | Schema constraint | Protocol rule |
| --- | --- | --- |
| `id` | string | Globally unique after merge; agent-local IDs use `wNN-aN-NNN` until reconciliation. |
| `locator` | string | Direct URL actually opened, preferably an immutable deep link. |
| `title` | string | Source title as published; no search-result rewriting. |
| `source_type` | string | Use the controlled vocabulary below. |
| `date_accessed` | date string | Actual access date in `YYYY-MM-DD`. |
| `opened` | constant `true` | Set only after every Section 2.2 condition passes. |
| `wave` | integer, minimum 1 | Wave in which the direct artifact was inspected. |
| `formulation` | array of strings | Applicable IDs from `A1`-`A5`, `B1`-`B6`, and `C1`-`C7`; never double-count mappings. `C3` is co-tagged with and quota-owned by `B2`, not treated as an independent family. |
| `technique` | array of strings | Normalized family and technique tags, not promotional prose. |
| `exact_relevance` | string | Concrete bidirectional relevance to HSM, not keyword overlap. |
| `assumptions` | array of strings | Preconditions the source actually uses. |
| `incompatible_assumptions` | array of strings | Preconditions or omissions that conflict with HSM; use an empty array only after an explicit check. |
| `disposition` | enum | Exactly `deep`, `supporting`, `screened-out`, or `duplicate`. |

The following schema fields are optional, but this protocol makes
`canonical_locator` mandatory for every non-duplicate accepted artifact and
`deep_analysis_path` mandatory for every deep artifact:

| Field | Schema constraint | Protocol rule |
| --- | --- | --- |
| `canonical_locator` | string | Stable normalized identity used for cross-agent deduplication. |
| `authors` | array of strings | Preserve published order where available. |
| `publication_year` | integer or null | Published year, or null when genuinely unavailable. |
| `candidate` | string or null | Candidate ID influenced by the source, or null; explain a rejection in `notes`. |
| `deep_analysis_path` | string or null | Repo-relative path to the resolving memo for `deep`; null or omitted otherwise. |
| `notes` | string | Inspection anchors, licence result, version, primary quota owner, duplicate target, and concise caveats. |

Use these normalized `source_type` values unless a gap review approves a new
one: `original-paper`, `official-contest-statement`,
`official-contest-editorial`, `official-documentation`, `standard`,
`official-upstream-source`, `official-reference-implementation`,
`verified-accepted-solution`, and `authoritative-algorithm-text`.

Because `additionalProperties` is false, do not invent fields such as
`inspection_anchor` or `licence`. Encode compact anchors and licence results in
`notes`, with full analysis in the deep memo.

## 5. Canonical locators and deduplication

### 5.1 Normalization

`locator` preserves what was opened. `canonical_locator` identifies the
underlying artifact after these normalizations:

- prefer HTTPS and the owning organization over mirrors;
- lowercase the host, remove default ports, tracking parameters, session IDs,
  and navigation-only fragments, and normalize a redundant trailing slash;
- retain query parameters that select substantive content or a version;
- canonicalize DOI variants to `https://doi.org/<doi>`;
- canonicalize an arXiv work to `https://arxiv.org/abs/<id>` and record the
  opened version in `locator` and `notes`;
- use the official contest and stable problem ID, keeping statement and
  editorial as separate artifact kinds;
- pin repositories and source files to a full commit SHA; and
- prefer a versioned official documentation URL and record the product version
  in `notes` when the URL itself is unversioned.

If two artifacts lack a shared stable identifier, compare normalized URL,
title, authors, publication year, venue/problem ID, and content manually. Do
not merge uncertain cases automatically.

### 5.2 Same work versus distinct work

Treat these as duplicates:

- HTML, PDF, DOI, arXiv, proceedings, author-copy, and mirror URLs for the same
  paper;
- translations or mirrors of the same contest statement or editorial;
- documentation formats containing the same versioned content;
- repository forks, vendored copies, and file-level views of the same upstream
  revision; and
- cloned accepted solutions or template variants with no material algorithmic
  difference.

Treat these as distinct only when independently inspected and substantively
different:

- an official problem statement and its official editorial;
- a paper and its official reference implementation;
- different papers from the same authors;
- materially changed paper revisions, with the changed algorithmic content
  identified; and
- independent accepted implementations that expose genuinely different
  algorithms or data structures.

One book edition is one artifact even when several chapters are inspected. A
documentation page can be distinct from another page only when it is a stable,
self-contained treatment of a materially different claim. These rules prevent
page, format, and implementation-count padding.

### 5.3 Parallel ownership and merge

Before adding a source, an agent checks its own fragment and the most recent
shared canonical index. One designated family owner creates the non-duplicate
row. Other agents reference that ID without counting it again. Common JAX/XLA
sources are owned by agent `W1-3`; other agents may cite those IDs but must not
create another counted row.

After a wave, the coordinator merges by `canonical_locator`, then manually
reviews bibliographic near-matches. The most direct, stable row with the best
inspection evidence becomes the retained row. Other opened representations are
marked `duplicate`. Counts are computed from unique canonical artifacts whose
disposition is not `duplicate`, never from raw rows or formulation mappings.

## 6. Required direct-inspection evidence

Every counted row must have a compact `notes` entry containing:

- `anchor`: paper section/theorem/algorithm and printed page; contest problem
  ID and section; documentation heading and version; or commit SHA, file, and
  line range for code;
- `inspected`: the relevant content actually read, stated briefly;
- `licence`: licence identifier and authoritative licence locator, or
  `not-stated`; and
- `owner`: wave-agent ID and primary formulation used for quotas.

The agent response must also include an inspection-evidence table mapping each
ledger ID to its direct locator, exact anchor, one paraphrased finding, and the
claim or rejection it supports. A deep memo expands this evidence into the
common packet's proof, complexity, mapping, JAX, and counterexample analysis.

An anchor must be specific enough for another reviewer to reopen the direct
source and verify the finding. “Read paper,” a search-result excerpt, a homepage,
or a floating branch link is not evidence. If an anchor cannot be recovered,
the artifact loses its opened status until corrected.

## 7. Initial two-wave allocation

Each wave has three agents. Every independent formulation is assigned exactly
once. Five agents own three independent formulations and three primary family
territories; `W1-3` owns two independent formulations, with `C3` retained as
the implementation sublens of `B2`. A source that genuinely crosses
territories is logged by the owner of its primary technique and referenced,
not duplicated, by the other agent.

### Wave 1

| Agent | Formulations and sublenses | Primary family territory | Explicit exclusions owned elsewhere |
| --- | --- | --- | --- |
| `W1-1` | `A1`, `A3`, `A4` | F01 dynamic dependency graphs/truth maintenance; F02 incremental Datalog/provenance; F03 incremental view maintenance, differential computation, and nonmonotone fixed points | Decision diagrams, tensor contraction, and generic SAT solving |
| `W1-2` | `B1`, `B6`, `C6` | F04 incremental/multi-query SAT and exact CSP; F05 watched literals, arc consistency, and event-driven propagation; F06 offline specialization with a bounded universal exact fallback | Treewidth elimination, BDDs, and subset DP |
| `W1-3` | `B2` including the `C3` implementation sublens; `C5` | F07 variable elimination/treewidth DP, including Boolean-semiring tensor/factor contraction as its implementation sublens; F08 cross-game static GPU/JAX dirty-queue scheduling, bucketing, and segmented scans | MITM, symmetry reduction, and dynamic-order transposition tables |

### Wave 2

| Agent | Formulations and sublenses | Primary family territory | Explicit exclusions owned elsewhere |
| --- | --- | --- | --- |
| `W2-1` | `A2`, `A5`, `C4` | F09 incremental exact belief/epistemic state; F10 automata and rule transducers; F11 collision-checked dynamic-order propagated-residual transposition tables with complete normalization and invalidation | Ordered BDD/MDD/ZDD representation and generic bitset model sets |
| `W2-2` | `B3`, `C1`, `C2` | F12 BDD/MDD/ZDD knowledge compilation; F13 bit-parallel model sets and relational evaluation; F14 symmetry reduction, orbit refinement, and canonicalization | Dynamic-order transposition tables, flow, and subset transforms |
| `W2-3` | `B4`, `B5`, `C7` | F15 small-frontier/subset DP; F16 flow, b-matching, all-different, and global-cardinality propagation; F17 meet-in-the-middle, subset transforms, and exact separator joins | Tensor contraction, SAT, and event queues |

The allocation covers all 17 independent formulations and 17 materially
different seed families, plus the `C3` tensor-contraction implementation
sublens within `B2`. The sublens adds implementation questions but not another
mathematical family. Families may later combine in a candidate, but this
ownership split keeps discovery queries and counted evidence disjoint.

## 8. Per-agent and merged quotas

Each agent must deliver, after its own deduplication and relevance screening,
at least 45 distinct opened artifacts and 9 deep artifacts. For `W1-1`,
`W1-2`, `W2-1`, `W2-2`, and `W2-3`, that means:

- at least 15 opened artifacts assigned primarily to each of its three
  independent formulations; and
- at least 3 deep artifacts assigned primarily to each formulation.

For `W1-3`, the same 45/9 total is allocated as follows:

- at least 30 opened and 6 deep artifacts for the single `B2` family, including
  at least 15 opened and 3 deep artifacts that substantively inspect the `C3`
  Boolean-semiring/tensor implementation questions; and
- at least 15 opened and 3 deep artifacts for `C5` as the distinct cross-game
  scheduling family.

Deep artifacts are included in, not added to, the 45 opened artifacts. A source
mapped to multiple formulations counts toward only one primary-formulation
quota. A source tagged with both `B2` and `C3` counts once inside the 30-source
`B2` quota, never once for each label. Search hits, inaccessible sources,
duplicates, and items rejected as irrelevant count toward neither quota.

Thus the two waves target at least 270 agent-deduplicated opened artifacts and
54 deep analyses before cross-agent reconciliation. The merge has a safety
target of at least 210 distinct opened artifacts and 45 deep artifacts, and a
hard acceptance floor of at least 200 and 40 respectively. At least one deep
artifact must address every one of the 17 independent formulations; `B2`'s deep
set must also cover the `C3` implementation sublens. The overall deep set must
span at least 12 of F01-F17. Each of those 12 families must have at least one
deep and two total opened artifacts.

The raw target supplies collision margin; it is not permission to assume a
duplicate rate. If merging, relevance review, missing inspection anchors, or
licence review lowers the accepted corpus below 210/45, agents must replace the
deficit with new direct artifacts. Research cannot close below 200/40. If the
relevant literature genuinely saturates first, report the shortfall under
Section 9 rather than padding it.

Within each independent formulation's allocation, seek complementary evidence:
theory/proof, official problem or algorithm exposition, and inspectable
implementation or systems evidence where available. Apply the same rule across
the merged `B2`/`C3` allocation without counting one artifact twice. No
source-type quota overrides relevance or primary-source quality.

## 9. Coverage-gap review after Wave 2

After both waves, pause broad searching and run this review before allocating a
third wave:

1. Freeze the six agent fragments and validate every row against the JSON
   schema, including `additionalProperties: false`.
2. Normalize canonical locators, merge duplicates, and manually adjudicate
   near-matches. Preserve raw and accepted counts separately.
3. Tabulate accepted opened/deep counts and duplicate rates by wave, agent,
   independent formulation, F01-F17 family, `C3` implementation-sublens tag,
   source type, and disposition.
4. Verify the 200/40 hard floors, all 17 independent formulation assignments,
   `C3` implementation evidence under `B2`, and deep coverage of at least 12
   materially different families. A multi-tagged source remains one artifact.
5. Sample-reopen every deep artifact and a stratified sample of supporting and
   screened-out artifacts. Check direct anchors, primary-source status,
   paraphrased findings, assumptions, HSM mapping, and licence notes.
6. Build a claim-to-source matrix. Flag claims supported only by secondary
   material, accepted-code verdicts, snippets, inaccessible pages, or sources
   whose stated assumptions do not establish the claim.
7. Build an independent-formulation/family gap matrix, with a nested `C3`
   implementation row under `B2`, for missing proofs, inspectable code,
   worst-case bounds, physical/cardinality semantics, incremental invalidation,
   JAX transformability, batched divergence, and memory evidence.
8. Review each agent's query-family log. Record query families used, opened-hit
   yield, canonical duplicate rate, irrelevant-hit rate, and the point at which
   additional result pages ceased producing materially new direct artifacts.
9. Label saturation only per family, never globally from a few synonymous
   queries. Record saturated families, exact reasons, remaining source types,
   and unresolved coverage gaps.
10. Allocate the next wave only to named gaps. Use new mathematical vocabulary,
    venues, citation trails, and implementation ecosystems; do not repeat a
    synonymous query merely to increase counts.

The review ends with `covered`, `needs-directed-wave`, or `saturated-with-gap`
for every independent formulation and family, plus the `C3` implementation
sublens. `Saturated-with-gap` documents an evidence limit; it is not a
successful completion state and does not weaken a hard gate.

## 10. Agent deliverables and response contract

Agents write only uniquely owned fragments and memos; they do not concurrently
edit a merged ledger or the final report. Each response must contain:

1. the formulation investigated;
2. analogous competitive-programming or mathematical problems;
3. opened direct-source links plus the schema-valid ledger fragment;
4. proposed algorithm and data structures;
5. bidirectional mapping to exact HSM;
6. correctness invariant or proof sketch;
7. pseudocode;
8. worst-case and amortized time, clearly separated;
9. space and preprocessing complexity;
10. dependence on history length and ambiguity;
11. static-shape JAX representation;
12. batch behavior, memory, and heterogeneous-lane divergence;
13. incompatible assumptions and semantic gaps;
14. counterexamples and adversarial tests;
15. proposed prototype and differential-oracle plan; and
16. `SCREENED OUT`, `CONCEPTUAL`, `VIABLE`, or later-stage verdict with reasons.

In addition, each agent supplies its direct-inspection evidence table, query
log, raw and within-agent-deduplicated counts, normalized technique-family
tags, and paths to every deep memo. The response must distinguish source fact,
proved bound, measured evidence, inference, and hypothesis.

No source author approves a candidate, and no candidate research author serves
as its independent semantic, complexity, JAX, benchmark, or adversarial
reviewer.

## 11. Citation and licence safeguards

- Cite the direct artifact, not a search result or unauthorized mirror. Use a
  DOI, official stable URL, or immutable source permalink where possible.
- Put citations next to the exact claim they support. Do not stretch an
  empirical result, accepted verdict, or typical-case observation into a
  theorem or worst-case statement.
- Paraphrase algorithms and proofs. Keep any necessary quotation short (at most
  25 words from one source) and mark it as a quotation with a direct citation.
- Do not reproduce contest editorials, papers, textbook passages, or accepted
  solutions. Small mathematical notation and independently written pseudocode
  must still be attributed when derived from a source.
- Inspect the authoritative `LICENSE`, file header, or publication terms before
  proposing code reuse. Record the licence identifier and immutable licence
  locator in `notes` and the deep memo.
- If no licence is stated, treat the implementation as all-rights-reserved:
  study and cite the idea, but do not copy code. Copyleft or otherwise
  incompatible code may inform a clean, independently derived algorithm only;
  later prototype reuse requires a separate compatibility decision.
- Record source provenance for every borrowed idea. Do not imply that a
  competitive solution, WillFlame pattern, paper model, or library is
  semantically equivalent to HSM.

## 12. Pre-submission quality checks

An agent's work is accepted only if all checks pass:

- every counted locator was directly opened and has a reproducible internal
  anchor;
- every row validates against the exact schema and has no invented property;
- canonical locators and IDs are unique within the fragment;
- deep paths resolve, and every deep memo satisfies Section 2.3;
- totals are reported after deduplication, with deep counted as a subset;
- every source has a concrete HSM relevance statement, assumptions, and
  incompatible-assumption review;
- every external state and operation maps back to observer coordinates,
  chronology, Sources/retraction, convention priority, Decisions/Guards,
  Semantic Cells, physical witnesses, and exact copy cardinality where those
  semantics can affect the formulation;
- complexity claims identify their structural parameter and hard-cap behavior;
- JAX claims address static shapes, compilation, device control flow,
  vectorization, synchronization, memory, and heterogeneous batches;
- counterexamples attack omitted correlations, invalidation, overflow,
  worst-case ambiguity, and history growth rather than only friendly examples;
- candidate consequences follow the common funnel and do not promote a source
  summary directly to `VIABLE`;
- citations and licence notes pass Section 11; and
- another agent can reopen each cited source and reproduce the classification.

Failures are corrected or removed from accepted counts. They are never hidden
by raising the raw discovery total.
