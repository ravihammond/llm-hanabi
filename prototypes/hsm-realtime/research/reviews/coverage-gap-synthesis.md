# Aggregate external-research coverage-gap synthesis

Date: 2026-08-26

Protocol: [research-protocol.md](../research-protocol.md)

Machine-readable result: [source-ledger-index.json](../source-ledger-index.json)

Readable index: [source-ledger-index.md](../source-ledger-index.md)

## Verdict

`NUMERIC COVERAGE PASS; DOCUMENTATION REVISIONS REMAIN`

The corrected six-ledger corpus has 285 distinct opened artifacts and 65 deep
analyses. It passes the raw, merge-safety, hard-floor, per-agent,
per-formulation, nested-C3, and family-span numeric gates. All deep artifacts
and a 33-artifact non-deep sample were independently reopened; after the
recorded repairs, all 98 reviewed artifacts pass and none is removed.

This does not make any algorithm `VIABLE`, establish semantic parity, or
support a latency claim. Two protocol-documentation defects remain outside
this audit's permitted edit scope:

1. seven W1-2 rows name two primary quota owners; and
2. W1-1's findings document omits literal direct-locator backlinks for 25
   ledger rows.

The quotas still pass after conservatively excluding all seven multi-primary
rows, so neither defect changes the accepted-corpus total or the research
allocation decision.

## Inputs and recomputation method

The aggregation was rebuilt from the current bytes of these six ledgers, not
from the previous index:

- [W1-1](../wave-1/w1-1-ledger.jsonl),
  [W1-2](../wave-1/w1-2-ledger.jsonl), and
  [W1-3](../wave-1/w1-3-ledger.jsonl);
- [W2-1](../wave-2/w2-1-ledger.jsonl),
  [W2-2](../wave-2/w2-2-ledger.jsonl), and
  [W2-3](../wave-2/w2-3-ledger.jsonl).

The review:

- parsed every row with `jq`;
- validated all 285 rows against the source-ledger Draft 2020-12 schema with
  `jsonschema 4.23.0` and date-format checking;
- regrouped dispositions, source types, wave, agent, formulation mappings, and
  conservative primary-family quotas;
- recomputed SHA-256 for every fragment;
- compared IDs, direct locators, canonical locators, exact titles, and
  punctuation-normalized lowercase titles across all fragments;
- manually adjudicated 16 title pairs whose normalized sequence similarity was
  at least 0.78;
- resolved every deep file and every fragment-qualified Markdown heading; and
- reconciled the superseding results in reopen audits
  [A](reopen-audit-a.md), [B](reopen-audit-b.md), and
  [C](reopen-audit-c.md).

No ledger, deep memo, findings artifact, candidate, report, or protected file
was changed by this synthesis.

## Corpus result

| Measure | Exact result |
| --- | ---: |
| Raw rows | 285 |
| Opened rows | 285 |
| Unique accepted canonical artifacts | 285 |
| Deep | 65 |
| Supporting | 190 |
| Screened out | 30 |
| Duplicate rows | 0 |
| Unique IDs | 285 |
| Unique direct locators | 285 |
| Unique canonical locators | 285 |
| Unique exact titles | 285 |
| Unique normalized titles | 285 |
| Cross-ledger canonical collisions | 0 |
| Cross-ledger direct-locator collisions | 0 |
| Exact normalized-title collisions | 0 |

The 16 near-title pairs are not hidden duplicates. They comprise distinct
solver implementations, a paper and its separate artifact, successive papers
in one research line, official statement/editorial pairs, distinct ATMS or
Datalog papers, distinct Sylvan papers, and distinct symmetry papers.

## Reopen and link audit

Audits A, B, and C cover disjoint ledger pairs. Together they independently
reopened all 65 deep sources and 33 stratified supporting/screened sources.
Their provisional revisions concerned titles, authors, versions, anchors,
licence wording, or direct-locator authority. The superseding sections confirm
that every correction was applied and rechecked: 98 PASS, 0 REVISE, 0 REMOVE.

All 65 `deep_analysis_path` entries resolve to files. Thirteen include a
fragment; all 13 fragments resolve to the intended heading. This is a local
link-resolution result. It is distinct from claiming that every external host
will remain available indefinitely.

Every row has a direct locator and exact `anchor`, `inspected`, `licence`, and
`owner` fields in `notes`. Five findings artifacts literally include every
owning direct locator. W1-1 includes only 20 of 45 direct locator strings:

`w01-a1-001`, `003`, `006`-`008`, `010`-`015`, `020`, `021`, `025`-`030`,
`033`, `036`, `037`, `041`, `043`, and `044` lack that direct-string backlink.
Six of those have the canonical form linked instead; 19 have neither literal
form in the findings document. The ledger and independent reopen evidence are
not missing, but the protocol's every-row response-table contract is not fully
met.

## Numeric quota audit

The following counts use only unambiguous primary-owner rows. The seven
multi-primary W1-2 rows are not needed to pass any quota.

| Formulation | Family | Primary opened / deep | Required | Result |
| --- | --- | ---: | ---: | --- |
| A1 | F01 | 15 / 4 | 15 / 3 | PASS |
| A2 | F09 | 15 / 3 | 15 / 3 | PASS |
| A3 | F02 | 15 / 4 | 15 / 3 | PASS |
| A4 | F03 | 15 / 4 | 15 / 3 | PASS |
| A5 | F10 | 15 / 3 | 15 / 3 | PASS |
| B1 | F04 | 17 / 3 | 15 / 3 | PASS |
| B2, with nested C3 | F07 | 32 / 10 | 30 / 6 | PASS |
| B3 | F12 | 15 / 3 | 15 / 3 | PASS |
| B4 | F15 | 15 / 3 | 15 / 3 | PASS |
| B5 | F16 | 16 / 3 | 15 / 3 | PASS |
| B6 | F05 | 16 / 3 | 15 / 3 | PASS |
| C1 | F13 | 15 / 3 | 15 / 3 | PASS |
| C2 | F14 | 15 / 4 | 15 / 3 | PASS |
| C4 | F11 | 15 / 3 | 15 / 3 | PASS |
| C5 | F08 | 15 / 3 | 15 / 3 | PASS |
| C6 | F06 | 16 / 3 | 15 / 3 | PASS |
| C7 | F17 | 16 / 3 | 15 / 3 | PASS |

Nested C3 has 23 mapped opened and 8 deep sources. All 17 independent
formulations pass. All 17 families have at least 15 opened and 3 deep sources
on the conservative primary basis, exceeding the required 12-family span of
two opened and one deep.

The seven accepted but quota-excluded owner-ambiguous rows are
`w01-a2-049`-`053`, `055`, and `056`. Three are deep and four supporting. They
remain one corpus artifact each; a later ledger-only metadata repair should
designate exactly one primary owner without changing formulation mappings.

## Source-type coverage

| Controlled source type | Count | Assessment |
| --- | ---: | --- |
| Original paper | 229 | Dominant theory and systems evidence |
| Official documentation | 20 | Mostly JAX, compiler, and declarative interfaces |
| Official upstream source | 13 | Immutable implementation anchors where available |
| Official contest statement | 8 | Reduced exact subset/MITM problems |
| Authoritative algorithm text | 6 | Surveys or foundational algorithm chapters |
| Official contest editorial | 6 | Exact recurrences and separator proofs |
| Official reference implementation | 2 | Inspectable solver artifacts |
| Standard | 1 | Multiversioning/dispatch contract evidence |

No source-type quota was imposed. The corpus is paper-heavy because several
assigned families have no official contest analogue and host implementations
often use dynamic structures that are relevant only as negative JAX evidence.

## Formulation and family gap matrix

Status concerns literature coverage, not candidate qualification:

- `covered`: the source base is sufficient for the next proof/prototype; more
  synonymous searching is not the priority.
- `needs-directed-wave`: a named source or repository-derived proof gap merits
  targeted work using new vocabulary or implementations.
- `saturated-with-gap`: broad searches converged on the same limitation and no
  additional similar artifact is likely to remove it.

| Family | Formulation | Coverage status | Evidence saturation and remaining gap |
| --- | --- | --- | --- |
| F01 | A1 | `saturated-with-gap` | Dynamic reachability/topological algorithms and ATMS scheduling saturated. Graph topology still does not decide HSM formula/world truth or Source repair. |
| F02 | A3 | `saturated-with-gap` | ATMS/provenance/negation and antichain limits are well covered. No source supplies a bounded lossless correlated HSM support arena. |
| F03 | A4 | `saturated-with-gap` | DRed, B/F, differential dataflow, DBSP, and factorized IVM were covered. Exact HSM pass order and hard per-turn recomputation remain repository-specific. |
| F04 | B1 | `covered` | Incremental SAT/CSP, reconstruction, knowledge compilation, Horn boundaries, and counterexample queries are covered. The exact HSM factor compiler and residual tractability need proof/prototype, not generic SAT volume. |
| F05 | B6 | `covered` | Watched literals, residues, table propagators, and retraction-aware AC are covered. Local propagation is not the complete HSM decision procedure. |
| F06 | C6 | `saturated-with-gap` | Partial evaluation, runtime specialization, code generation, and multiversioning converged on class/code growth and fallback risk. A bounded exact universal route must come from HSM-specific work. |
| F07 | B2 / C3 | `needs-directed-wave` | VE, treewidth, project-join, tensor, and JAX primitives are broad. Extracted HSM factor scopes, a width/memory certificate, numeric exactness, and complete-path execution remain missing. |
| F08 | C5 | `needs-directed-wave` | Static JAX queues, scans, compaction, and GPU frontiers are covered. HSM watcher completeness, phase equivalence, nonmonotone re-enqueue rules, and queue/round caps are unproved. |
| F09 | A2 | `needs-directed-wave` | DEL product/union update, perspectives, and belief revision are covered. Target correction-capable immutable epistemic implementations with formal retained-size bounds. |
| F10 | A5 | `needs-directed-wave` | Register/QEA/CEP monitor models are covered. Target finite-state monitors with correction/retraction and prove a bound on correlated live HSM routes. |
| F11 | C4 | `needs-directed-wave` | Component caching, exact equality, invalidation counterexamples, and bounded dictionaries are covered. Target deletion/root-context cache theorems; no-hit exact work remains the hard gate. |
| F12 | B3 | `saturated-with-gap` | MDD/BDD/ZDD/AOMDD construction and lower bounds are broad. Exact diagram size/build work remains order/instance dependent; generic compactness is false. |
| F13 | C1 | `covered` | Dense bit planes, exact scans, threshold circuits, and compression counterexamples are covered. Build and measure the full relation path rather than search more bitmap formats. |
| F14 | C2 | `saturated-with-gap` | Quotient preservation, canonization, bisimulation, CSP symmetries, and lex-leader hardness are covered. Complete semantic coloring may erase every useful symmetry. |
| F15 | B4 | `covered` | Exact subset partitions, transforms, and reduced contest recurrences are sufficient for a small-frontier prototype. This remains a physical kernel, not a whole HSM algorithm. |
| F16 | B5 | `covered` | Regin all-different/GCC, allowed-edge support, residual SCCs, and implementations are authoritative and sufficient for an oracle/prototype. Overlapping arbitrary rows remain outside one GCC. |
| F17 | C7 | `saturated-with-gap` | MITM representation searches saturated and were redirected to join theory. No complete bounded HSM separator/key or output-size ceiling was found. |

The nested C3 implementation lens is `needs-directed-wave`: official
JAX/OpenXLA semantics and exact contraction literature are ample, but Boolean
semiring/numeric overflow proof, static peak-memory certification, heterogeneous
batch behavior, and complete selected-path measurements are absent.

## Query-log and saturation limitations

The six query logs collectively cover dynamic graphs/TMS/provenance/IVM;
SAT/CSP/watchers/specialization; treewidth/tensor/JAX scheduling; epistemic
updates/automata/transpositions; decision diagrams/bitsets/symmetry; and subset
DP/flow/MITM/join theory. Agents redirected searches when synonymous queries
returned the same assumptions—for example graph-only update algorithms,
generic DRed variants, tensor planners, adaptive bitmap formats, and
knapsack-representation papers.

The ledgers were deduplicated before row creation. Consequently the accepted
duplicate rate is exactly 0/285, but there is no trustworthy global raw-hit
denominator, discovery duplicate rate, or irrelevant-hit rate. Several agents
explicitly reported that their search interface did not preserve a stable raw
export. This prevents retrospective percentage claims; it does not reduce the
opened-artifact count.

## Cross-cutting gaps for the next research loop

1. **Repository-derived exact compiler.** Literature supplies exact kernels,
   not a proof that all HSM convention, observer, Source/Mistaken, priority,
   physical-copy, and output factors were emitted faithfully.
2. **Hard structural certificates.** No corpus source proves small width,
   bounded diagram size, bounded route configurations, cache hits, or a small
   whole-HSM separator for every supported turn.
3. **Append and repair state.** The closest update systems rarely combine
   observer-relative evidence, nonmonotone repair, ever-disabled state, exact
   physical witnesses, and deterministic convention priority.
4. **Complete JAX path.** Official JAX evidence establishes transformability of
   static primitives, not compile size, peak memory, padded divergence, or
   sub-second HSM latency.
5. **Adversarial integration.** Promising bounded physical kernels still omit
   classifier coverage, accepted-history compilation, Source/Mistaken updates,
   cache invalidation, and synchronization inside the timed boundary.

The next work should therefore be directed proof and full-path prototype work,
plus narrowly targeted searching for F07-F11 gaps. A third broad synonymous
search wave would add volume without addressing the failure modes already
identified.

## Evidence boundary

This synthesis establishes corpus identity, source coverage, numeric quotas,
reopen status, and literature gaps. It does not establish exact HSM semantics,
candidate viability, finalist status, JAX suitability, memory safety, or any
latency gate. Those require the separate proof, prototype, differential,
adversarial, and benchmark evidence required by the overall investigation.
