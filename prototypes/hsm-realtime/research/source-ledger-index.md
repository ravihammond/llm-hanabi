# Aggregate HSM real-time research source index

Date: 2026-08-26

Machine-readable index: [source-ledger-index.json](source-ledger-index.json)

Protocol: [research-protocol.md](research-protocol.md)

Coverage assessment: [coverage-gap-synthesis.md](reviews/coverage-gap-synthesis.md)

## Outcome

The corrected six-fragment corpus contains **285 distinct opened artifacts**,
including **65 deep analyses**, **190 supporting artifacts**, and **30
screened-out artifacts**. All 285 IDs, direct locators, canonical locators,
exact titles, and punctuation-normalized titles are unique. There are no
retained duplicate rows and no cross-ledger canonical collisions.

The numeric corpus and source-reopen quotas pass. This is not an algorithm or
latency result. The index remains `verified_after_reopen_audits_with_documentation_gaps`
because seven rows still name two primary quota owners and W1-1's findings
document omits literal direct-locator backlinks for 25 ledger rows. Neither
defect changes artifact identity or the conservative quota pass.

## Aggregate counts

| Measure | Count |
| --- | ---: |
| Raw JSONL rows | 285 |
| Opened, accepted unique canonical artifacts | 285 |
| Deep | 65 |
| Supporting | 190 |
| Screened out after substantive inspection | 30 |
| Duplicate rows | 0 |
| Wave 1 opened / deep | 148 / 37 |
| Wave 2 opened / deep | 137 / 28 |
| Independently reopened after correction | 98 |
| Independently reopened deep artifacts | 65 of 65 |
| Independently reopened non-deep sample | 33 |

The merged total exceeds the 270/54 raw target, 210/45 merge-safety target,
and 200/40 hard floor. Every agent has at least 45 opened and 9 deep sources.

## Frozen fragments and hashes

| Fragment | Opened | Deep | Supporting | Screened | SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| `wave-1/w1-1-ledger.jsonl` | 45 | 12 | 28 | 5 | `bf36bf1bdff7c1500d348c994387f367047b2d43eca0e4377f12de4392886bb4` |
| `wave-1/w1-2-ledger.jsonl` | 56 | 12 | 38 | 6 | `32797b5ae8c72491987b0cc528bc480c76dacdaa5b3e028e6bf279d8cfe747d2` |
| `wave-1/w1-3-ledger.jsonl` | 47 | 13 | 32 | 2 | `19ad05816fb4ec327449324a2fc8f648284494488a64b0f91dcad9327819c8c9` |
| `wave-2/w2-1-ledger.jsonl` | 45 | 9 | 33 | 3 | `6c2da851884b64f0ec250b987cf2a42650c0e41c88cfb3c8208308161f1783ec` |
| `wave-2/w2-2-ledger.jsonl` | 45 | 10 | 25 | 10 | `f59a9d61242f7ab448549bdb5aa84c838f1e2de7915655b639b76e5c06523d66` |
| `wave-2/w2-3-ledger.jsonl` | 47 | 9 | 34 | 4 | `3060989a3714236c94dc8a92d5ae00e363310fc36ca8566688d4eca68087a36a` |

## Identity, deduplication, and links

- IDs: 285 present, 285 unique.
- Direct locators: 285 present, 285 unique; 284 HTTPS and one HTTP.
- Canonical locators: 285 present, 285 unique; all HTTPS.
- Titles: 285 exact and normalized unique values.
- Near-title review: 16 pairs at `SequenceMatcher >= 0.78`; all are distinct
  works, official statement/editorial pairs, paper/artifact pairs, or
  independent implementations.
- Deep paths: 65 of 65 files resolve. All 13 fragment-qualified paths resolve
  to their named headings.
- Independent audits A/B/C reopened every deep artifact and 33 stratified
  non-deep artifacts. After the recorded corrections, all 98 pass and none is
  removed.

The audits are [A](reviews/reopen-audit-a.md),
[B](reviews/reopen-audit-b.md), and [C](reviews/reopen-audit-c.md). The other
187 non-deep rows retain their original direct-inspection records but were not
independently reopened in that stratified audit.

## Formulation and family quotas

`Mapped` counts below come from formulation arrays and are non-additive.
`Primary` counts use only rows with one unambiguous primary owner. Seven
multi-primary W1-2 artifacts are excluded from `Primary`, so the quota result
does not depend on resolving their ownership.

| Formulation | Family | Mapped opened / deep | Conservative primary opened / deep | Result |
| --- | --- | ---: | ---: | --- |
| A1 | F01 | 15 / 4 | 15 / 4 | PASS |
| A2 | F09 | 15 / 3 | 15 / 3 | PASS |
| A3 | F02 | 15 / 4 | 15 / 4 | PASS |
| A4 | F03 | 15 / 4 | 15 / 4 | PASS |
| A5 | F10 | 15 / 3 | 15 / 3 | PASS |
| B1 | F04 | 24 / 6 | 17 / 3 | PASS |
| B2, including nested C3 | F07 | 33 / 11 | 32 / 10 | PASS special 30 / 6 gate |
| B3 | F12 | 15 / 3 | 15 / 3 | PASS |
| B4 | F15 | 15 / 3 | 15 / 3 | PASS |
| B5 | F16 | 17 / 3 | 16 / 3 | PASS |
| B6 | F05 | 25 / 7 | 16 / 3 | PASS |
| C1 | F13 | 15 / 3 | 15 / 3 | PASS |
| C2 | F14 | 15 / 4 | 15 / 4 | PASS |
| C4 | F11 | 15 / 3 | 15 / 3 | PASS |
| C5 | F08 | 15 / 3 | 15 / 3 | PASS |
| C6 | F06 | 16 / 3 | 16 / 3 | PASS |
| C7 | F17 | 18 / 5 | 16 / 3 | PASS |

The nested C3 implementation sublens has 23 mapped opened and 8 deep sources.
All 17 families exceed the protocol's two-opened/one-deep breadth gate even on
the conservative primary basis; each has at least 15 opened and 3 deep.

## Source types

| Type | Count |
| --- | ---: |
| Original paper | 229 |
| Official documentation | 20 |
| Official upstream source | 13 |
| Official contest statement | 8 |
| Authoritative algorithm text | 6 |
| Official contest editorial | 6 |
| Official reference implementation | 2 |
| Standard | 1 |

## Remaining corpus gaps

1. `w01-a2-049` through `053`, plus `055` and `056`, each record both B1 and
   B6 as primary owners. They remain one accepted artifact each and are omitted
   from conservative primary-owner quota counts.
2. W1-1's findings document literally includes 20 of its 45 direct ledger
   locators. Twenty-five rows therefore lack the protocol-required direct-link
   backlink in the response document; six are present by canonical link, while
   19 have neither literal locator form there. Their ledger locators, anchors,
   and audit evidence remain present.
3. Discovery-stage raw-hit, duplicate-hit, and irrelevant-hit rates cannot be
   reconstructed because agents generally deduplicated before ledger insertion
   and did not retain stable raw-result exports. The accepted-ledger duplicate
   count is exactly zero.
4. Research coverage is not semantic parity, an exact HSM compilation proof,
   a JAX memory bound, or a sub-second measurement.

## Validation boundary

Every row parses and validates against Draft 2020-12 with `jsonschema 4.23.0`;
all rows have `opened:true`, access date `2026-08-26`, and notes containing
anchor, inspected-content, licence, and owner evidence. `jq` independently
confirmed JSON/JSONL parseability and all aggregate counts. See the JSON index
for fragment source-type counts and the complete machine-readable result.
