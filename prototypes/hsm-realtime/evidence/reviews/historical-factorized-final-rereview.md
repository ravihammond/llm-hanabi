# Final independent re-review: historical-factorized

Date: 2026-08-26

Reviewer: `/root/chronology_retained_author`, acting here as an independent
reviewer of a candidate authored by another agent.

Review target: frozen latest
`prototypes/hsm-realtime/candidates/historical-factorized/**` after the second
rereview's correction set.

Execution boundary: static source, proof, test, and existing-evidence inspection
only. I did not run pytest, JAX, lowering, compilation, or a benchmark. The
candidate-local test results quoted below are author-reported frozen evidence,
not an independent execution in this review.

## 1. Result first

**Correction-set verdict: PASS.** I found no remaining source counterexample to
the six corrections requested by
`historical-factorized-rereview.md`:

1. every live guarded set has exactly one mapped focused owner, and that owner
   is exactly `PLAY` xor `TWO_SAVE`;
2. every reused `TWO_SAVE` set is true-expected and its DNF implies the paired
   direct focus mask;
3. the selected historical seam no longer accepts a raw chronological
   compilation or caller-supplied actor-mask/literal-plan record;
4. the scalar classifier projection is an exact `O(L)` scatter, not an
   `[H,9,L]` broadcast;
5. cut-independent validation and the no-positive test precede pair-family
   compilation; and
6. the explicit historical chunk compacts positive lanes and runs expensive
   scalar branches under `lax.map`, not an outer `vmap`.

**Candidate disposition: REVISE for promotion; retain `VIABLE` only as the
declared historical Mistaken-Action component.** The narrow current-writer,
capacity-fit historical algebra is exact. The private retained seam has the
right architectural provenance under its opaque/trusted-input contract.
However, its batch entry point has only lexical/source evidence, does not
atomically select the old versus updated retained state, and still vectorizes
full plan/history preparation before compacting positive lanes. No corrected
HLO, executable-memory report, heterogeneous batch execution, max-history run,
or repair run exists for that entry point.

**Complete/qualifying selected-action verdict: REJECT.** The current complete
scalar composition in `integrated-retained-factorized/integrated.py` does not
use the new historical chunk scheduler. Existing nonqualifying diagnostic
evidence for that composition reports approximately `3.17 s` p50 and `3.40 s`
p99 over its six-turn smoke prefix, so it fails the hard one-second gate by a
wide margin. Follow/current-action semantics and replay preparation remain
outside the historical candidate itself.

This disposition agrees with the candidate's own `VIABLE component`, not
`FINALIST` or `QUALIFYING`, label. No status promotion is justified.

## 2. Frozen boundary and authorities

The source hashes match the correction record in
`results/correctness-2026-08-26.json`:

| File | SHA-256 |
| --- | --- |
| `adapter.py` | `8236ab080c8c1487da005373d1cda41f6e2e94330ca9879e0323ef73ee26de13` |
| `factorized.py` | `00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889` |
| `capture.py` | `a8be10f98de1a19b0e2a447326fa019ec910f82a5716d7d2669c40b9dd615d45` |
| `retained_integration.py` | `86a31ab50471887c16299689aee8f9d899da6dcdcdd51be1e6ca83711463541b` |
| `test_factorized.py` | `d8cf8ef60b4df98b56bc4ad262d4c5b7820ad1e8b49bf6309bddbcb7ef0c62ce` |
| `test_rereview.py` | `723d1a74a2fc9bf66a03bd93f5cd9eef594e6e73eccdc07752eb8321f3484934` |
| `README.md` | `eeea1347f921b45761734f92deb4b75943eeadfa02b10db70d29f76ac7f23602` |
| `benchmark.py` | `aae50eb35e8f877779cea997a51e328ba80b66fcccb4e2ca7c22ef39625b3ec1` |

Important dynamically loaded inputs at review time were:

| Input | SHA-256 |
| --- | --- |
| `chronology-retained/chronology_retained.py` | `517b7a67c8ad00f00cb1736d7164e831a13686c81e6379bdb037a6dc5c293d84` |
| `integrated-dense-engine/accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `integrated-dense-engine/historical_dense.py` | `c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68` |
| `integrated-dense-engine/normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `integrated-dense-engine/selected_classifier.py` | `d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9` |
| `dense-physical-mask/dense_mask.py` | `180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476` |

The candidate is therefore not frozen by its local hashes alone. Its dynamic
imports make the transitive hashes part of the semantic and performance
coordinate.

I reread these authorities:

- ADR-0024 and `CONTEXT.md` for the one-engine/two-operation contract,
  observer-relative evidence, Stable Card identity, and Mistaken Action;
- `docs/reference/hsm-runtime-complexity-audit.md`, especially sections 4,
  5, 6.7, 7.3--7.5, 10, 11, and 12;
- `historical-factorized-adapter-review.md` and
  `historical-factorized-rereview.md` in full;
- `rectangle-rank-source-audit.md`, the factorization lemma/review, the
  Decision/Source-collapse review, the accepted-history fit review, and the
  retained-chronology review;
- protected clue physical-set, focused-output, Action License,
  Save-response, Source-installation, activation, and fixed-point owners; and
- the latest candidate, its tests/evidence, the retained chronology dependency,
  and the current `integrated-retained-factorized` composition.

Static repository checks found every candidate file at or below 1,000 lines,
every Python callable at or below 100 physical lines, parseable Python, and
Google-style docstrings on the reviewed callables. One README phrase is stale:
the guarded regressions are called “not-yet-run” before the later section
records their passing run. That is a documentation defect, not a semantic
blocker.

## 3. Claim-by-claim disposition

| Claim | Verdict | Finding |
| --- | --- | --- |
| Sole guarded-set ownership | **PASS** | Each live set has exactly one mapped FI/output owner; mapped owners are only `PLAY` or `TWO_SAVE`; every set has one canonical Follow/negative-Violation license pair. |
| `TWO_SAVE` direct-gate implication | **PASS, conditional** | Every active DNF clause's exact focus-card projection is a subset of the paired nonzero low-25-bit direct mask, and the output expects its set true. General malformed DNF structure is rejected by the normalizer conjoined into `ir_valid`. |
| Ordered Source equality | **PASS** | Per-root actual and eligible prefixes have equal counts, table order, duplicates, and copied semantic payload. There is no hash and no `H*L*FI` tensor. |
| Actor/domain provenance | **PASS for the opaque internal contract; not external authentication** | The selected historical seam invokes retained chronology internally and immediately derives history/context/played cards. Historical masks are not caller parameters. Prepared boundaries and retained state remain trusted opaque inputs. |
| `O(L)` classifier scatter | **PASS at source level** | One flat scatter-add over license rows plus fixed `H*9` initialization replaces the previous `H*9*L` equality broadcast. Final HLO/allocation is unmeasured. |
| No-positive prejoin guard | **PASS for scalar and the explicit chunk source schedule** | Status and positive-row detection precede `compile_factorized_history_bucketed`; a scalar `cond` owns the joins. This does not erase join code from the executable and is not yet proved under the complete outer batch composition. |
| Five-family mask algebra | **PASS, conditional** | Positive-minus-negative Focused Clue, Good Touch, allowed scalars, Source responses, satisfiability, per-rule universality, and final universality match the reviewed current-emitted fragment. |
| Two-stage Mistaken resolution | **PASS, conditional** | Current Source-sensitive rows are positive Play-Response Violations only; disabling Sources cannot add a new proof. The optional second query reuses cut-independent families and checks fixed-point stability. |
| Capacity/failure semantics | **PASS for the declared specialization** | `A_safe`, `A_complete`, shared-base validity, root count/width fit, Source metadata, set ownership, and payload certificates fail closed. There is no qualifying exact fallback outside that fragment. |
| Worst-case history shape | **PASS as a finite envelope** | `H=S=72`, primitive rank 42, four frontier axes, 12,208 words, and at most two queries bound the component independently of logical history growth. |
| JAX transformability | **PASS by static source; execution evidence REVISE** | The code uses static pytrees and `lax.map`/`scan`/`cond`/`switch`. The actual retained chunk has not been independently jitted, lowered, or executed. |
| Batch suitability | **REVISE** | Expensive positive-lane joins are serialized, but full chronology/accepted-plan/IR preparation is vmapped before compaction, chunk width is unrestricted, and the current complete wrapper bypasses this scheduler. |
| Corrected performance evidence | **REJECT for qualification** | Candidate-local timings predate the adapter. The separate complete scalar smoke diagnostic is above three seconds and is not provenance-complete or max-history/batch evidence. |
| Complete selected operation | **REJECT** | The historical component does not own current Follow/Violation, current-action compilation, archive/state atomic advancement, or production batching. |

## 4. Guarded set ownership and `TWO_SAVE` reuse

### 4.1 Sole owner: PASS

`_set_semantics` first maps an FI only when all of the following hold
(`adapter.py:149-173`):

```text
FI valid
paired output ID in range and output valid
paired output has exactly one predicate set
that set ID is in range and live
```

For every physical set, `mapped_count` sums every such mapped FI, not only the
recognized owner kinds (`adapter.py:174-178`). The final certificate requires:

```text
live set        => mapped_count == 1
mapped FI       => meaning is PLAY or TWO_SAVE
valid FI        => valid Source/output/focus pairing
valid FI output => set_count is zero or the row is mapped
```

Therefore the prior Critical-Save counterexample no longer works. Adding a
second mapped `CRITICAL_SAVE` makes a live set have two mapped rows and makes
that row an unallowed owner. Making Critical/Five Save the sole mapped owner
also fails the owner-kind check. An unowned live set fails `mapped_count==1`.

`_guarded_pair_certificate` independently scans Action Licenses
(`adapter.py:225-269`). For every live set it requires exactly one source-free
Focused positive Follow and exactly one Focused negative Violation, with null
Decision/Guard/Source/required-Source/Formula fields, canonical padding,
true-expected set references, and the Source-transition root and clue action of
the mapped owner. Extra, missing, duplicated, orphaned, wrong-action, or
wrong-polarity halves fail. Source-response rows legitimately reference a set
with a nonnegative Source and are checked by the separate Source certificate.

The protected writers support this theorem: physical semantics are the sole set
writer (`rules/clues/physical.py:230-338`), guarded Focused licenses emit the
exact Follow/negative-Violation pair (`rules/clues/licenses.py:67-111`), and the
focused-output writer types live set meanings as `PLAY` or `TWO_SAVE`
(`rules/clues/outputs.py:175-228`).

### 4.2 `TWO_SAVE` direct gate: PASS

A protected guarded Save-response row copies both:

```text
direct focus identity mask AND true-expected physical DNF set
```

The factorized Source family reuses only the DNF union. Reuse is exact if the
DNF implies the direct focus mask.

`_two_save_gate_certificate` evaluates that implication structurally
(`adapter.py:106-146`). For every active clause it intersects:

- a MATCH atom on the focused Stable Card as `mask`;
- an EXCLUDE atom on the focused Stable Card as `FULL & ~mask`; and
- every atom on another card as `FULL` for this projection.

The result is the exact set of focus identities permitted by that clause. The
certificate requires it to be a subset of the paired direct mask for every
active clause, requires that direct mask to be nonzero and low-25-bit, and
requires all stored expected bits true. Thus:

```text
DNF set => direct focus mask
(DNF set AND direct focus mask) == DNF set
```

The normalizer separately rejects empty/over-width clause prefixes, empty or
high-bit active masks, invalid atom polarity/card geometry, and malformed set
references. The implication is therefore not relying on a vacuous malformed
clause. The prior false-expectation and narrower-direct-mask counterexamples now
fail.

This certificate is intentionally conservative for arbitrary correlated
malformed sets: it may reject a DNF whose implication depends on another card.
That is safe fail-closed behavior and does not reject the current writer, whose
2-Save clauses contain the focus-lane atom directly.

## 5. Source equality and chronological semantics

### 5.1 Exact ordered response equality: PASS

`_source_license_certificate` constructs only two two-dimensional relations
(`adapter.py:424-470`):

```text
actual[root, license]       # sourced licenses for that root/action
eligible[root, FI]          # prior Save FI for the Stable Card played there
```

Both are packed independently to fixed FI width in table order. It compares
the exact counts before using the packed rows, so an actual prefix longer than
FI capacity cannot be silently truncated. Active positions then compare:

- Source ID;
- positive Violation and `PLAY_RESPONSE` classifier;
- null Decision and required Sources, and the copied FI Guard;
- direct-card count, focus Stable Card, direct mask, and padding;
- set count, every set ID, and every expected bit; and
- Formula ID and expected truth.

Root boundary and selected action are already part of the `actual` mask. The
eligible predicate uses only the three Save meanings, matching the protected
writer exactly. Equal duplicates remain distinct positions; a missing, extra,
or reordered row fails. No lossy digest is used.

Source metadata is then checked bidirectionally in
`factorized.py:271-324`: live Sources are nonliteral, have one reverse mapping,
use `available=transition+1`, have a valid focus Stable Card, and occupy a
canonical prefix. `chronological_source_masks` performs query-before-add over
Stable Cards. The Source born at transition `r` cannot affect root `r`, disabled
Sources add nothing, and all enabled earlier Sources for one played Stable Card
OR exactly.

The logical certificate cost is:

```text
Theta(H*L + H*FI*d_payload)
```

It removes the rejected `Theta(H*L*FI)` relation and does not construct a
root-by-Source rectangle tensor.

### 5.2 Exact factorized reduction: PASS, scoped

The protected activation law is asserted-union minus retracted-union per
classifier (`solver/activation.py:492-507`). The only current negative
Violation writer is guarded Focused Clue. Consequently
`factorized.py:363-396` implements the exact current fragment:

```text
focused = ordinary_focused_positive & ~(finesse | two_save)
good    = positive_good_touch
play_response = scalar_play_response | active_source_response
final   = OR of all supported classifier masks and scalars
```

Every universal test is containment of the exact shared physical base in the
rule/final mask. Satisfiability gates padded roots and empty worlds. The packed
base tail is certified, so complementing a family cannot expose padding bits.

The shared-base theorem, four-frontier normal form, Source-antitone theorem,
and normalized accepted-history fit are imported reviewed premises rather than
reproved here. The adapter conjoins their executable certificates before joins.
For supported current writers, one empty-cut query and at most one derived-cut
query are enough: Source removal can only remove positive Play-Response
Violation assertions, so it cannot create a newly proven violating root. The
second query checks that the disabled mask is stable before publishing a valid
result (`adapter.py:836-872`).

The result is exact only for historical Mistaken semantics. It deliberately
does not represent Follow or the selected current action.

## 6. Provenance and failure boundary

### 6.1 Private retained seam: architectural PASS

The selected historical entry point now has the signature

```text
_resolve_retained_history_chunk(boundaries, requests, states, shape)
```

and calls `compile_chronological_knowledge_retained_batch` internally
(`retained_integration.py:102-107`). It immediately derives accepted history,
the all-false context, played Stable Cards, and factorized IR from the returned
compiler result (`retained_integration.py:47-55,108-116`). There is no argument
for a raw `ChronologicalKnowledgeCompilation`, actor-mask matrix, literal plan,
context, played-card vector, or `A_complete` Boolean.

The adapter additionally checks request/replay target, evidence, observer,
five-player/four-card topology, current actor, accepted-root prefix and
actor/action rows, Source-graph boundary, expected ONTIC frame, action topology,
current hand/card geometry, and that current solver-refined masks are nonempty
low-25-bit subsets of prepared evidence (`adapter.py:591-650`). Retained
chronology's `exact_output` and `protocol_valid` are conjoined into this
coordinate before factorized validity (`adapter.py:681-696`).

Historical actor domains are not independently authenticated by duplicating the
retained solve. Their provenance is architectural: the same private compiler
constructs them from the supplied prepared boundary and opaque state. That is
the correct claim. It is not cryptographic or adversarial authentication, and
the candidate README now says so.

The current scalar complete wrapper is stronger at its outer boundary: it
accepts the canonical archive lane and selected action, constructs request and
prepared boundary internally, and then invokes retained chronology
(`integrated-retained-factorized/integrated.py:97-125`). That closes the
prepared-boundary provenance gap for that scalar composition, although it does
not solve its batch/performance problems.

### 6.2 Remaining atomic-state gap: REVISE

`RetainedHistoricalResult` returns the updated chronology state and validity
flags as separate fields (`retained_integration.py:37-45,125-131`). It does not
select old versus new state when chronology, protocol, factorization, or
capacity validity fails. The current complete scalar wrapper likewise returns
`semantics.chronology.state` even when `fold.valid_input` is false
(`integrated.py:223-237`). Its benchmark adopts `result.state`
unconditionally (`benchmark.py:189`).

That is safe only if every caller remembers an external atomic-adoption rule.
It is not yet a self-contained retained state transition. Promotion should
return an already-selected state/carry:

```text
adopt = chronology_exact & protocol_valid
        & historical_valid & every downstream capacity/result certificate
next_state = tree_where(adopt, compiler_state, input_state)
```

The same selection must cover archive advancement in the final workflow carry.
A malformed/unpaired state test should prove both invalid output and unchanged
adopted state.

### 6.3 Opaque-input qualification

The private chunk accepts an already prepared boundary and an opaque retained
state. A caller can forge a mutually consistent prepared boundary or internal
state record; the candidate does not and should not claim to authenticate that
against an archive or against an independently recomputed output. If this
function ever becomes a public selected interface, accept the archive lane and
prepare internally, or add an explicit compiler-owned wrapper. Under the
present private compiler-produced contract this is a qualification, not a
semantic defect.

## 7. Work, shapes, and memory

### 7.1 Fixed component envelope

For the supported five-player topology:

```text
H = S = 72
R = 42 primitive slots per root
frontier axes = 4
Q = 25^2 = 625 pair states
A = 25^4 = 390,625 assignments
W = ceil(A/32) = 12,208 uint32 words
Source queries <= 2
```

The principal logical payloads are:

```text
primitive descriptors     H*R*4*4       =     48,384 bytes
retained family words     H*5*W*4       = 17,579,520 bytes (16.765 MiB)
retained Source words     S*W*4         =  3,515,904 bytes ( 3.353 MiB)
one root join result      5*Q*Q*4       =  7,812,500 bytes ( 7.451 MiB)
```

`lax.map` keeps the explicit join result root-local instead of materializing
`[72,5,625,625]`. The live-rank buckets reduce multiply-accumulate work but not
the `5*625*625` result shape: even rank 2 produces that result before packing.
The worst padded work envelope remains:

```text
H*R*Q^2 = 1,181,250,000 integer MACs
```

and Source/query work is linear in the fixed prefixes:

```text
Theta(2*(H+S)*W + 2*H*W)
```

The corrected scalar route now costs `Theta(L + H*9)` and allocates a flat
`H*9` output, not `Theta(H*9*L)` source work. The ordered Source comparison
retains an `[H,L]` Boolean relation (`72*19,862 = 1,430,064` elements) and an
`[H,FI]` packed comparison, but no `H*L*FI` product. Set ownership uses an
`[FI,PS]` relation (`288*3,360 = 967,680` Booleans), not an `L*PS` relation.

These are source/logical bounds, not physical peak-memory measurements.

### 7.2 No-positive guard: PASS with a transform qualification

`_resolve_prepared_bucketed` computes `factorized_history_status` and the
positive historical-Violation predicate before the scalar `lax.cond`; family
compilation occurs only inside its valid-positive branch
(`adapter.py:875-914`). Thus B0/no-positive scalar execution has no semantic
need to run a pair join. The branch remains in the executable, and only an HLO
or runtime trace can show the backend schedule.

The explicit chunk preserves a scalar join condition. It vmaps cheap status and
positive detection, compacts selected lanes with fixed-size `nonzero`, visits
the compact slots through scalar `lax.map`, and scatters compact results back
(`retained_integration.py:58-124`). An all-no-positive chunk takes the outer
false branch. A mixed chunk serializes only selected family compilation.

### 7.3 Batch behavior: REVISE

The schedule fixes the prior `vmap(cond)` design mistake for the pair joins,
but it is not a complete batch solution:

1. retained chronology is batched before the historical guard;
2. `_prepare_trusted` vmaps accepted-history construction and returns a full
   plan/history per lane before positive compaction;
3. status/IR certificates are also vmapped per lane;
4. chunk width is supplied by input shape and has no reviewed maximum; and
5. active family compilation is serial, so makespan grows with active-lane
   count even if peak join workspace does not.

The measured literal chronology plan output is about `8,208,713` bytes per
lane in the separate plan-decomposition experiment. A naive logical width of
1,024 is therefore about `8,405,722,112` bytes (`7.828 GiB`) for that plan
payload alone before accepted-plan values, replay/archive state, factor IR,
current action, or optimizer state. XLA may fuse, alias, or eliminate some
values; this arithmetic is a warning, not a peak claim.

The production-relevant design needs a declared small chunk width, an outer
scan/map over chunks, and whole-batch measurements. It must include preparation,
chronology repair lanes, historical factorization, current-action compilation,
state selection, transfers, and synchronization.

### 7.4 Current complete path bypasses the scheduler

`integrated-retained-factorized/integrated.py:118-135` invokes scalar retained
chronology and then scalar `adapter._resolve_prepared_bucketed`. It does not call
`_resolve_retained_history_chunk` or `_run_active_lanes`. An outer production
`vmap` of that complete scalar wrapper therefore does not inherit the reviewed
compacted/scalar historical schedule. A heterogeneous lane batch can still
batch the scalar condition or replicate its large surrounding plan/context
work.

This is the decisive reason the new chunk source is only a component-level JAX
improvement, not complete selected-action batch evidence.

## 8. Existing execution evidence

### 8.1 Candidate-local correctness

The frozen correctness JSON reports:

- `test_rereview.py`: 8 passed after one retained fixture correction; and
- `test_factorized.py`: 35 passed in about 258.97 seconds after the final
  correction set.

The expanded suite includes the three prior guarded counterexamples, ordered
Source duplicates/missing/extra/reorder, MCVP enabled, empty base, 180/181/182
row edges, B3/B18/B51 dense assignment differentials, rank-bucket edges, and
the dynamic two-stage cut. I did not rerun those tests.

Evidence gaps remain:

- the retained chunk scheduler test is lexical source inspection, not a jitted
  scalar-versus-batch result comparison;
- actor-mask/literal-plan tests prove that the signature excludes those keyword
  arguments, not adversarial opaque-state authentication;
- the guarded package is synthetic and the captured B3/B18/B51 corpus contains
  no reachable physical set;
- no authority-validated B71/max-history corpus, B72 terminal state, Grounded
  Repair, generation reset, or heterogeneous repair/ordinary chunk is run;
- no current complete selected-action differential exists beyond the separate
  boundary-zero integrated test source; and
- no post-correction HLO or executable-memory report exists for the historical
  chunk.

### 8.2 Performance evidence

The candidate-local `benchmark.py` times the old standalone unbucketed fixed IR,
not the adapter, retained chronology, dynamic cut derivation, or complete
selected operation. Its approximately `0.145 s` scalar and `0.551 s` width-four
numbers cannot qualify the corrected artifact.

A separate existing file,
`integrated-retained-factorized/raw-diagnostic-smoke.json`, records the current
integrated and benchmark file hashes and a six-turn, seed-0, three-repetition
scalar diagnostic:

```text
lowering                         4.457119 s
compilation                     17.047185 s
first post-compilation call      3.200792 s
all-turn p50                     3.173408 s
all-turn p99                     3.397868 s
maximum                          3.401445 s
deadline exceedances                  18 / 18
compiler temporary bytes      221,516,760 (211.255 MiB)
compiler output bytes             144,602
generated code bytes           16,310,752
process max RSS bytes        3,235,053,568 (about 3.013 GiB)
```

That is useful negative evidence: this complete scalar composition is not near
the one-second gate, including at B0. It is not a final benchmark:

- only six early turns and one seed are covered;
- p99 is interpolated from eighteen total samples;
- no protected output parity runs in the timed harness;
- no batch width or throughput is measured; and
- the raw file hashes only `integrated.py` and its benchmark, not the dynamically
  loaded historical, retained, dense, protected, environment, or lockfile
  dependencies.

It must therefore remain `MEASURED_DIAGNOSTIC_NOT_QUALIFYING`, exactly as the
file labels itself. It is sufficient to reject a sub-second claim, not to
attribute the three seconds solely to this historical component.

## 9. Patch-ready counterexamples and next gates

The final semantic corrections need no further patch based on this review. The
remaining counterexamples are integration and systems gates.

### 9.1 Invalid result followed by unconditional state adoption

Construct a malformed/unpaired retained state or mismatched protocol coordinate
that makes `chronology_exact`, `protocol_valid`, or historical `valid_input`
false. Call the private chunk or complete scalar wrapper, then adopt the
returned `.state` exactly as the current benchmark does. The API has published
a speculative compiler state despite invalid semantics.

Patch: return an atomic selected state/carry using the conjunction of every
chronology, history, current, compact, and final-fold validity bit. Add a test
that invalid evaluation leaves both archive and retained state byte-identical.

### 9.2 Heterogeneous outer `vmap` of the current complete wrapper

Batch one positive-history lane with several B0/no-positive lanes through an
outer `vmap(integrated.evaluate_selected_action)`. The complete wrapper uses the
scalar adapter path, not the compacted chunk surface. Correct outputs may still
result, but the source no longer proves that only the positive lane pays the
pair-family schedule or that plan memory is bounded by a small chunk.

Patch: add a complete fixed-width batch entry point that prepares archive lanes,
uses the compacted historical schedule, compiles current actions, selects state
atomically, and returns the same result as scalar lanes. Inspect HLO and measure
all-no-positive, all-positive, one-positive, and one-repair batches.

### 9.3 Unbounded “chunk” width

Call `_resolve_retained_history_chunk_jit` with a production-sized leading axis.
Even though pair joins are serialized, chronology and accepted-plan preparation
are vmapped before compaction. The source contains no cap preventing enormous
full-plan replication.

Patch: declare and enforce a small static chunk width; scan over chunks; report
whole-batch makespan, throughput, compiler memory, observed RSS/peak device
memory, failures, and timeouts at the intended production width.

### 9.4 Prepared-boundary/opaque-state forgery

Mutate a historical prepared actor domain and supply a correspondingly forged
opaque state. The private seam is exact relative to those supplied internal
records; it does not prove they came from an archive. This does not refute the
declared opaque/private contract, but it refutes any future external
authentication wording.

Patch if the seam is promoted: accept the canonical archive lane and prepare
inside the compiler-owned entry, as the current scalar integrated wrapper does.
Otherwise retain the opaque/trusted-input wording and test only fail-closed
structural inconsistencies, not adversarial authenticity.

### 9.5 Generic module-name collision

Preload an unrelated module as `sys.modules["factorized"]`, then dynamically
load `retained_integration.py`. Its `_load` returns any existing module under
that generic name without checking `__file__`; `adapter.py` also imports the
generic name. A compatible-but-wrong module can defeat isolated dependency
provenance.

Patch: use a candidate-unique module name throughout, or verify the resolved
module path before reuse. Add an import-order regression. This is an integration
hardening item, not a current fresh-process semantic counterexample.

### 9.6 Required semantic and envelope evidence

Before another promotion review, add and run, under serialized JAX access:

1. a protected-writer-produced guarded Finesse and guarded 2-Save case with
   real mixed MATCH/EXCLUDE clauses;
2. direct-mask/set implication positives and one-premise negatives at every
   clause boundary;
3. exact Source equality for multiple Save rows and multiple prior Sources on
   one Stable Card;
4. B0, B3, B18, B51, and the authority max-history corpus through the retained
   chunk and complete selected path, with MCVP both static profiles;
5. Grounded Repair at early and late cutoffs, generation reset, observer
   rotation, malformed state, and state non-adoption on invalidity;
6. scalar-versus-explicit-batch equality for all-no-positive, mixed positive,
   all-positive, and one-exceptional-lane chunks; and
7. post-correction optimized HLO/buffer assignment plus synchronized scalar and
   whole-batch p50/p95/p99/max/variance/first-call/throughput/observed-peak data.

## 10. Final disposition

The second rereview's semantic blockers are repaired. Sole guarded ownership,
`TWO_SAVE` Source-gate reuse, ordered Source equality, current-writer algebra,
and two-stage Mistaken resolution all pass this final static review under the
declared five-player, capacity-fit, compiler-produced contract.

Keep the candidate **`VIABLE` as a historical factorization component**.
Mark further integration **`REVISE`** until the state transition is atomic and
the complete batch path actually uses the chunk scheduler with measured memory
and makespan. Treat the current complete selected composition as **`REJECT` for
qualification**: its existing scalar diagnostic is above three seconds, and no
max-history or production-batch result contradicts that negative finding.
