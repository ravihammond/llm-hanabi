# Independent static review: integrated finalist backend edges

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/backend_edge_review`, independent of the backend-edge test
author

Review mode: static source, hash, shape, oracle, and claim inspection only. Per
the assignment, I did not import the reviewed module and did not run Python,
pytest, JAX, lowering, HLO generation, or a benchmark. I did not modify the
candidate directory.

## 1. Decision

**Test-source verdict: PASS for the declared synthetic, scalar/per-root
component envelope.** I found no static error in the constructed historical
rank/scan boundaries, chronological Source assertions, current route/limit
boundaries, six-field comparisons, metric checks, JAX pytree shapes, or the
rank-181 fail-closed distinction.

**Evidence-publication verdict: REVISE.** The README says in present tense that
the backend-edge wave is "static and unexecuted" at lines 110--111, but lines
123--198 record its individual executions and final 19/19 run. That direct
contradiction should be corrected before the README is cited as a durable
ledger. The closing record also calls the source "the frozen edge-test hash"
without writing the full hash next to the record. Because there is no raw
artifact and this review was static-only, I can verify the source coordinate
and the static 19-node census, but I cannot independently authenticate the
reported execution or its approximately 143.79-second process wall.

The current high-rank fixtures provide valid route/count/capacity evidence but
have deliberately narrow semantic diversity: the pair-480 rows are identical,
and the rank-180 rows are identical. They do not prove arbitrary per-row
consumption at those ranks. This is not a counterexample to the test's declared
component-envelope scope, but the README should not generalize the result into
an adversarial high-rank theorem. A varied-row follow-up is patch-ready if that
stronger claim is wanted.

No result in this file is an authority-reachable Hanabi-turn differential, a
complete selected-action measurement, a warmed-latency sample, a batch/scatter
test, or parallel-execution evidence.

## 2. Frozen coordinate and repository limits

I independently recomputed these review-target hashes:

| Artifact | SHA-256 |
| --- | --- |
| `test_integrated_backend_edges.py` | `5dfea131c6d0b194722703c0b077e16424b0d3f079a04e8c7676b47c268ce69f` |
| finalist `README.md` | `c57d735644b046a06b8c549279973a82c3f89b427823b6bfef8c58ec5182f10f` |

The test's 16 declared prototype-input hashes all matched the files on disk:
integrated scalar, historical test/streaming/factorized/adapter/capture,
current test/streaming/certificates, trusted fixture, current action, selected
classifier, normalizer, frame solver, dense mask, and sparse backend. The test
verifies those hashes before loading and rejects a same-module-name load owned
by a different path (`test_integrated_backend_edges.py:25-136`). The pinned
`integrated.py` in turn verifies its broader transitive prototype graph. This
is a sound accidental-drift chain for the isolated experiment. Protected
Python imports remain repository-coordinate authorities rather than files
individually hashed by this test.

The edge file has 547 physical lines and the README has 538. The longest
top-level Python callable in the edge file spans 53 physical lines
(`_historical_evidence`, lines 246--298). Both limits are inside the repository
guardrails of at most 1,000 lines per file and 100 lines per Python callable.

## 3. Static node census

The source expands to exactly 19 pytest cases:

| Family | Parameters | Nodes |
| --- | --- | ---: |
| historical live rank | `1,2,3,8,9,16,17,41,42` | 9 |
| historical scan cost | `511,512,513` | 3 |
| current route/capacity | scalar, `319,320,321`, pair, rank 180, rank 181 | 7 |
| **Total** |  | **19** |

This makes the README's `19 passed` count structurally plausible. It is not an
independent observation that those nodes executed.

## 4. Historical rank and route review

### 4.1 Rank construction crosses every bucket boundary correctly

`_historical_value` starts from the reviewed two-cut Source-order fixture and
replaces root-zero descriptors with

```text
slots = [0, ..., rank-2] + [41].
```

The ordinary Source slot 41 is therefore present at every tested rank. The
remaining prefix preserves each factor family's canonical prefix rule:

- rank 1 is ordinary Source only;
- ranks 2/3 enter slots 0 and 1 around the first `2` bucket;
- ranks 8/9 straddle the `8` bucket;
- ranks 16/17 straddle the `16` bucket; and
- ranks 41/42 exercise the upper `42` bucket, including slot 40 only at rank
  42.

The frozen factorized oracle dispatches counts through inclusive static ranks
`2/8/16/42` (`historical-factorized/factorized.py:223-243`). The edge source
checks the requested live count before invoking the JIT and compares both
derived relations and all five pass fields at every boundary
(`test_integrated_backend_edges.py:485-497`).

### 4.2 Scan costs 511/512/513 are exactly representable

The Source rectangle contributes cost two through a two-bit first-axis mask.
For the rank-12 threshold fixture, the other eleven descriptors expose 44 axes,
each capable of cost 0--12. `_mask_for_cost` uses a full mask for cost zero and
the low `cost` bits otherwise, so population/complement cost is exactly the
requested value for every axis (`test_integrated_backend_edges.py:194-230`). A
separate host census recomputes

```text
sum(min(popcount(mask), 25 - popcount(mask)))
```

over live rows and asserts 511, 512, or 513 before the compiled comparison.
The source also asserts the implementation limit is exactly 512 and requires
axis selection at 511/512 and pair selection at 513
(`test_integrated_backend_edges.py:500-514`). This matches the hybrid routing
predicate at `historical-derived-streaming/streaming.py:277-299`.

### 4.3 Source query-before-add and disabled-cut semantics are explicit

The seven Source evidence bits establish:

1. Source zero exists and is mapped to transition zero;
2. cut one disables Source zero;
3. the compiled transition-zero Source payload is nonempty;
4. root zero cannot see the Source emitted by its own transition;
5. root one sees it under cut zero; and
6. root one no longer sees it under cut one.

The root/classifier coordinates are precise:
`universal_rule_violation[cut, root, PLAY_RESPONSE]` at `(0,0,1)`, `(0,1,1)`,
and `(1,1,1)` (`test_integrated_backend_edges.py:287-297`). They match both the
compile scan and query scan, each of which calls `_play_response` before
`_add_source_after_query`
(`historical-derived-streaming/streaming.py:415-436,530-547`). This is genuine
query-order evidence, not merely a final-union comparison.

### 4.4 Historical oracle independence is adequate but scoped

The comparisons have three levels:

- finalist hybrid versus a forced-pair load;
- both relation sets versus the frozen factorized family compiler; and
- both pass records versus the factorized query, whose Source response is
  built by the separately implemented chronological dense-mask scan.

The forced-pair load is **not independent source**: it is another load of the
same `historical-derived-streaming/streaming.py`, with a different root
compiler selected at the public seam. It is useful route A/B evidence. The
factorized bucket compiler/query is the substantive separate component oracle.
It is still a component oracle over the same synthetic IR, not protected
authority replay and not proof that any tested high-rank shape is legal.

## 5. Current backend and capacity review

### 5.1 Exact scan allocation and route identity

Every non-scalar row begins with cost one on axis zero. Remaining cost is
distributed in row/axis order with at most 12 per axis. The accepted range
`rank <= target <= 48*rank` guarantees every row stays nonconstant and makes
the requested total representable (`test_integrated_backend_edges.py:319-352`).
Every non-full mask contains an identity from the current context's supported
domain.

The resulting cases are:

| Role | Rank | Cost | Expected backend |
| --- | ---: | ---: | --- |
| scalar | 0 | 0 | scalar |
| scan319 | 7 | 319 | axis |
| scan320 | 7 | 320 | axis |
| scan321 | 7 | 321 | pair |
| pair | 10 | 480 | pair |
| rank180 | 180 | 180 | axis |
| rank181 | 181 constructed | unsupported | invalid |

The test asserts `_AXIS_SCAN_COST_LIMIT == 320`, exact rectangle count, exact
scan cost, and exact backend ID for every supported case
(`test_integrated_backend_edges.py:517-547`). The implementation computes the
same cost from normalized rectangle masks and accepts at most 180 nonconstant
rectangles (`final-streaming-classifier/streaming_classifier.py:153-197`); the
certificate constants are selected-license capacity 181 and current-rectangle
capacity 180
(`final-streaming-classifier/certificates.py:45-46`).

### 5.2 Six fields, metrics, and Source-backed construction

The six compared semantic fields are exactly:

```text
valid_input
satisfiable
universal_rule_violation[9]
final_follow
final_violation
universal_final_violation
```

The private integrated fold is compared with the public frozen streaming fold
on those six fields plus `rectangle_count`, `scan_cost`, and `backend_id`. For
supported roles it is also compared with the frozen dense fold on all six
fields. Every non-scalar supported case asserts that at least one selected row
is backed by an enabled Source (`test_integrated_backend_edges.py:399-447,
526-547`).

The public streaming comparison is not a fully independent kernel oracle: the
integrated private fold and public component load the same frozen
`streaming_classifier.py` under separate module identities. It primarily
checks wrapper/gate agreement. The dense selected classifier supplies the
separately implemented exact fold comparison, although both paths intentionally
share the reviewed rectangle normalizer and current context. This is adequate
for a backend differential, not an independent proof of the normalizer or
context producer.

### 5.3 Rank 181 is correctly outside dense-oracle scope

The rank-181 fixture is intentionally representable by the selected-license
table because that table has capacity 181. `_compile_fast_program` observes a
nonconstant count of 181 but its `valid_input` requires `count <= 180`; the
invalid fold then publishes false semantic bits, counts `-1`, and backend
`-1`. The test requires this complete neutral record from both the private and
public streaming surfaces (`test_integrated_backend_edges.py:471-482,
531-535`).

The dense classifier has no streaming selected-fragment rank certificate. The
test therefore does not call it an oracle at rank 181. Instead it requires the
dense input to remain valid and requires the six-field records not to be all
equal (`test_integrated_backend_edges.py:536-539`). Together with the observed
private program count of 181, this isolates the fail-closed boundary from an
unrelated malformed-input failure. The corrected logic is sound.

### 5.4 High-rank semantic diversity remains narrow

For `pair`, target 480 gives all ten rows four 12-bit masks. Because
`_supported_mask` is deterministic and receives no row index, those ten rows
are identical. For `rank180`, target 180 gives every row cost vector
`[1,0,0,0]`; those 180 rows are also identical. All rows use the same
Source-backed Play Response Violation group from `_source_rectangle_case`.

Consequences:

- the cases do verify normalization count, scan census, backend dispatch,
  capacity acceptance/rejection, and the semantics of an idempotent repeated
  union;
- they do not detect a kernel that incorrectly consumes only one of many
  identical rows; and
- they do not test distinct row labels, distinct groups, or lane scatter.

This limitation is compatible with the README's explicit statement that the
wave makes no scatter or batch uniqueness claim (`README.md:120-121`). It
should also bound the rank-180 wording at lines 171--175 to this one synthetic
shape. A stronger row-consumption adversary should rotate supported masks by
row (while preserving each row's exact smaller-side cost), assert a host-side
uniqueness census, and compare the resulting union with the dense fold.

## 6. JAX shape and synchronization review

The compiled historical input always retains fixed shapes: 72 roots, 42
descriptor slots, four axes, two Source cuts, and 12,208 packed words. Rank and
cost alter only data. Hybrid/pair compilations and the three relation rows have
identical fixed output geometry. The historical evidence record contains only
array leaves of fixed shape.

The current plan/context/provenance shapes are unchanged across all seven
roles. `_compile_fast_program` always returns storage for 180 rectangles while
retaining the separately computed count, which is why rank 181 can fail closed
without a dynamic shape. The private streaming, public streaming, and dense
records have stable leaf structures; field comparisons reduce each named
array to a scalar Boolean.

Both evidence functions are JIT-wrapped once. `_sync` calls
`jax.block_until_ready` on the complete nested result before any host
assertion. Static inspection therefore finds no asynchronous-assertion hole,
dynamic array shape, host callback, or data-dependent Python loop inside a JIT.
The reported final run is also evidence that these exact pytrees traced and
executed on its author's environment, if the README record is accepted, but
this static review does not independently establish that fact.

The file does not call a batch entry point. It contains no leading game axis,
homogeneous worklist, lane label, scatter, padded sentinel, or simultaneous-game
schedule. Nothing here bears on true parallel JAX execution.

## 7. Execution-record and claim audit

The README correctly labels every individual result as synthetic component
debugging evidence, says no raw artifact was produced, and explicitly rejects
authority reachability and latency conclusions. The final 143.79-second value
is total pytest process wall, containing collection/import/JIT/compilation and
all 19 cases; it is not a warmed candidate-call sample and cannot be divided by
19 into per-turn latency.

The following claims remain open after this wave:

- legal-turn reachability of the synthetic rank and scan shapes;
- protected selected-action parity on those shapes;
- complete scalar selected-action latency at any boundary;
- warmed p50/p99/maximum or the `<1.0 s`/preferred `<0.5 s` gate;
- bounded memory and later-turn behavior;
- arbitrary distinct-row high-rank semantics;
- batch scatter uniqueness and heterogeneous lanes; and
- useful parallel execution across simultaneous games.

## 8. Patch-ready disposition

Required before citing the README as a coherent evidence ledger:

1. Replace `README.md:110-111` with past-tense or current-status wording, for
   example: "The backend-edge wave is defined in
   `test_integrated_backend_edges.py` and has now completed the targeted runs
   recorded below."
2. Put the full edge-test SHA-256
   `5dfea131c6d0b194722703c0b077e16424b0d3f079a04e8c7676b47c268ce69f`
   beside the final 19/19 record. Preserve the explicit no-raw/nonbenchmark
   qualification.
3. Narrow the rank-180 prose to "this synthetic repeated-row rank-180
   envelope," or add a distinct-row fixture and uniqueness census before
   claiming broad maximum-rank row-consumption evidence.

No candidate code correction is required for the edge semantics reviewed
here. After the documentation correction, this file can be cited as a **PASS
for its narrowly declared synthetic scalar backend-edge component wave** and
nothing broader.
