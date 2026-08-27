# Independent review: dense physical-mask prototype

Date: 2026-08-26

Reviewer: `/root/causal_epoch_review`, independent of the coordinator author

## Verdict

**REVISE.** The dense physical base, support projection, normalized-rectangle
OR, and positive-minus-negative historical Violation reduction are exact for
the narrow, canonical, capacity-fit IR assumed by the reviewed
frontier/quotient/shared-base/rectangle proofs. The fixed `25^4` universe is a
credible bounded component, and the checked component timings are genuinely
small on the stated CPU except for the intentionally naive rectangle loop.

The frozen snapshot must not be promoted, however. It has two concrete Source
scan validation bugs, no executable validator for the imported proof fragment,
no Stable-Card/DNF-to-rectangle normalizer or protected-oracle differential,
and no like-for-like evidence for the README's `over 100x` comparison. Its
checked-in result files contain summaries rather than raw samples, and its
largest measured batch omits substantial compiled temporary memory. These are
repairable component defects; they do not refute the reviewed mathematical
reduction.

**Funnel status: retain as `VIABLE` only as an isolated canonical-input
component, after correction. Do not mark it `FINALIST`, `QUALIFYING`, exact
selected-action parity, or sub-second selected-action success.** Replay,
compilation of the semantic IR, Follow, the fixed-point controller, full
selected-action outputs, invalidation, and end-to-end batching remain absent.

## Frozen snapshot and execution boundary

The decisive reviewed files were:

```text
README.md       sha256 252ca9aa947bd45c72703897c52432728ab83c40efe5deccf39ec767c489e124
dense_mask.py   sha256 5645a8761ab82c7f97956ff6f38c74002b9a8c49edbe22c9002f2f36c6379587
test_dense_mask.py
                sha256 71ec080e9e6b369cf3d08b9078b45400942954931a6f2e8e3c4ec92fed08c122
```

The candidate changed once during review to add
`chronological_source_masks`; the hashes above identify the subsequently
frozen snapshot reviewed here.

I read the prototype skill and its logic-prototype guidance before acting. The
review kept the prototype's question narrow: it assesses component evidence,
not whether the component is the integrated architecture. I reread the four
imported proof candidates and their independent dispositions, especially
`decision-source-collapse-review.md:600-841` and
`violation-mask-factorization-review.md`. I also checked the current protected
owners in:

- `solver/plan_compilation.py`, `cardinality.py`, `matching.py`,
  `semantic_cells.py`, and `solve.py` for the ONTIC physical and fixed-capacity
  seam;
- `solver/activation.py:276-507`, `fold.py:42-91`, and `hierarchy.py` for
  assertion, retraction, and world quantification;
- the clue/play/discard writers and Source owners cited by the reviewed
  rectangle and Violation-factorization proofs; and
- `AUDIT` sections 7-10 and 13 for execution, capacity, logical-memory, and
  evidence qualifications.

Permitted prototype-local execution only:

```text
JAX 0.4.33 / jaxlib 0.4.33, CPU TFRT_CPU_0
uv run pytest .../dense-physical-mask/test_dense_mask.py -q
8 passed in 1.60s
```

No protected H-Group test was run and no protected file was edited. I also
lowered and compiled prototype-local functions to inspect optimized CPU HLO
and `CompiledMemoryStats`; those values are buffer-assignment evidence, not a
measurement of process RSS or peak physical/device memory.

## Disposition matrix

| Claim or property | Verdict | Finding |
| --- | --- | --- |
| `25^4`, `W=12,208`, and last-word padding | **PASS, canonical input** | Arithmetic and little-endian packing are correct; generated masks have 31 zero padding bits. Consumers do not validate that invariant. |
| Four-axis validity-prefix semantics | **PASS** | Invalid axes are fixed to identity zero and excluded from occurrence counts, so padding is canonical and consumes no copy. |
| Residual-copy algebra | **PASS, imported seam** | Every identity used by a tuple is checked against its residual upper bound. Together with fixed grounded cards, this is the reviewed exact-copy relation. Residual derivation and its certificate are inputs, not implemented. |
| Exact supported domains | **PASS, canonical base** | OR-projecting each axis over the complete feasible tuple mask returns exact support, including empty support. |
| Normalized rectangle evaluation | **PASS, given valid IR** | A row is exactly the Cartesian conjunction of four allowed masks; group accumulation is exact OR. The normalizer and its fragment validation do not exist. |
| Pair-join rectangle union | **PASS, one union** | `left.T @ right > 0` is the exact Boolean-semiring existential over rectangle ID. At `R<=905`, signed 32-bit accumulation cannot overflow. |
| Positive/negative classifier algebra | **PASS, canonical masks** | `POS & ~NEG`, followed by classifier OR and base-relative universal reduction, matches current activation/fold semantics for historical Violation. Follow and current selected outputs are intentionally absent. |
| Empty-world handling | **PASS for generated bases** | An all-zero generated base yields `satisfiable=false` and both universals false. A padding-only malformed base is incorrectly satisfiable. |
| Chronological query-before-add | **PASS, canonical metadata** | Querying the played Stable Card before adding transition `t` implements strict `source_transition < root_boundary`. Disabled cuts are applied independently. |
| Source-fragment validation | **FAIL** | A transition can reference an invalid Source and still pass; a valid Source can be mapped at a transition different from its own metadata and still pass. |
| No word-sized `[H,S,W]` scan tensor | **PASS in inspected CPU HLO** | The full `H=S=72,K=2` scan used `[K,50,W]` carry, `[K,H,W]` output, and a small `[H,S]` metadata comparison; no `[H,S,W]` word tensor appeared. |
| Static JAX control flow | **PASS, qualified** | Kernels use `jit`, `fori_loop`, `scan`, reductions, and matmul without timed Python control. Rectangle count and `group_count` are shape/static compilation parameters, so one fixed padded topology must be chosen before play. |
| Leading-axis batching | **PARTIAL** | Base construction is measured through width 32. Other kernels have no checked-in batch benchmark; reviewer-only compilation showed the Source scan at width 4, with substantial linear buffers. |
| Benchmark synchronization | **PASS** | Every timed result is blocked before the clock stops. Lowering, compilation, first post-compile execution, warmups, and warmed summaries are separate. |
| Raw benchmark evidence | **FAIL** | JSON files record summary statistics only; the individual synchronized samples needed to audit percentiles and maxima are absent. |
| README numeric transcription | **PASS** | The displayed maxima match the checked-in summaries after rounding. |
| `over 100x` like-for-like speedup | **FAIL** | The slow path produces six grouped masks; the fast path produces one ungrouped union and discards group identity. The numerical ratio is real for unlike outputs, not the claimed equivalent workload. |
| File/callable limits | **PASS** | Every source/report/result file is below 1,000 lines; the longest new Python callable is below 100 physical lines. |
| Complete selected-action latency | **NOT MODELED** | None of these timings is a selected-action result. |

## 1. Physical base, copy, and support algebra

### Canonical-input proof: PASS

For a valid prefix of `n<=4` frontier cards, `ASSIGNMENT_AXES` enumerates every
base-25 tuple once. `domain_ok` accepts exactly the tuple coordinates contained
in their domains. `padding_ok` forces every unused coordinate to zero.
`occurrence_count` computes, for each chosen coordinate identity, its total
multiplicity among the valid axes. Requiring that multiplicity not exceed
`residual_counts` for every valid coordinate checks every identity actually
used by the tuple; repetition of the same check is harmless. Thus the packed
relation is exactly:

```text
X = {x in D0 x ... x D(n-1): count_x(q) <= residual[q] for all q},
```

with zero-padding to four axes. This is precisely the small-frontier relation
proved equivalent to current standard-copy matching after fixed grounded cards
are subtracted. It does not prove or implement that subtraction.

`pack_words` pads the 390,625 Boolean values with zero and packs disjoint powers
of two into `uint32`; `390625 mod 32 = 1`, so `LAST_WORD_MASK == 1` is correct.
`supported_domains` existentially projects the complete bit relation onto each
valid axis. It therefore preserves copy correlations rather than multiplying
marginal domains.

### Required boundary validation: REVISE

The static `shape_ok` expression in `build_physical_base` is not an executable
malformed-fragment check. Shape is a tracing property; incompatible shapes
usually fail tracing/broadcasting, while a compatible traced shape makes these
comparisons compile to true. The imported proof requires a positive scope and
capacity certificate before entering this specialization.

Add a complete, JAX-visible fragment predicate or a separately exact dispatch
that verifies at least:

```text
frontier_valid shape [4] and true-prefix form
frontier_domains shape [4] and no active bits above identity 24
residual_counts shape [25]
0 <= residual[q] <= STANDARD_IDENTITY_COPY_COUNTS[q]
residual was derived from the exact fixed-card singleton census
evidence_feasible and every imported quotient/shared-base/capacity condition
canonical base/group/source last word: words[-1] & ~LAST_WORD_MASK == 0
```

If invalid-slot domain fields are allowed to contain padding garbage, document
their canonicalization before they become cache or invalidation keys. Otherwise
require them to be zero.

`historical_violation_query` currently tests `any(base_words != 0)` without
masking the last word. A reviewer counterexample with every semantic bit zero
and only bit 1 of the last word set returned:

```text
satisfiable=True, universal_rule=[False], universal_final=False
```

That bit is padding. Generated bases cannot create it, but a claimed exact IR
boundary must reject or canonicalize it. Apply `LAST_WORD_MASK` on ingress and
after complement-producing operations, as required by the reviewed proof.

## 2. Rectangle and hierarchy algebra

### Rectangle kernels: PASS only after normalization

`compile_rectangle_groups` exactly implements one normalized rectangle as four
membership tests and ORs rows by group. `compile_rectangle_union_matmul`
factorizes each rectangle into axes `(0,1)` and `(2,3)` and contracts over the
same rectangle index. An output pair is positive iff at least one valid
rectangle contains both halves, exactly the union semantics.

This is not yet a prototype of the reviewed normalization theorem. There is no
implementation that:

- maps Stable Card atoms to the common four-axis coordinate;
- reduces fixed-card atoms to constants;
- traverses the stored direct conjunction and at-most-five-clause DNF;
- preserves expected-true/expected-false rules and row polarity;
- rejects active out-of-frontier cards, non-low-25-bit masks, capacity failure,
  orphan output/interpretation rows, or more than 905 selected rectangles; or
- differentially compares normalized truth with current predicate evaluation.

The existing group compiler silently drops a valid rectangle whose group ID is
out of range. That is useful internal masking only after a validator proves all
active groups in range; it is not correct malformed-fragment rejection.
Likewise validate exact shapes, a positive static `group_count`, valid-prefix
rows if required by the IR, and low-25-bit axis masks.

### Integer contraction: exact, but the optimized CPU path is not int8

At the reviewed maximum `R=905`, every matrix entry is an integer in
`[0,905]`, so int32 accumulation is exact with a very large safety margin. A
full-mask reviewer execution produced all 390,625 semantic bits and last word
`1`.

The source casts operands to int8 and requests int32 preferred accumulation.
The optimized JAX 0.4.33 CPU HLO actually contained:

```text
s32[625,625] dot(s32[905,625], s32[905,625]), contracting dimension 0
```

Thus the reference CPU evidence supports an exact int32 dot, not a claim that
an int8 dot instruction or int8 operand buffers survived lowering. Keep
hardware-specific performance claims tied to inspected HLO. Other backends
must independently demonstrate their chosen accumulation and absence of
overflow.

### Positive/negative and universal reduction: PASS, scoped

With first `C` masks as positive unions and the next `C` as negative unions,

```text
rule[c] = positive[c] AND NOT negative[c]
final   = OR_c rule[c]
```

matches `activate_selected_action_licenses`: assertion and retraction happen
per classifier before `reduce_hierarchy` takes the pointwise OR of Violation.
Intersecting complements with the exact base before `any` implements the
selected-world fold's universal conjunction, including the important case in
which final Violation is universal but no one classifier is universal.

The function does not return existential `final_violation`, Follow masks,
fixed-channel identity, root-evaluable gates, or fixed-point control/status.
Those omissions are consistent with the README's component scope, but prevent
integration or parity claims. An integrated path must also preserve the
no-positive-history zero-pass branch and root/accepted capacity statuses.

## 3. Chronological Source scan

### Canonical recurrence: PASS

For a fixed set of `K` disabled-Source cuts, the carry
`card_acc[K,50,W]` contains the OR of masks for all already visited canonical
nonliteral Sources, separated by Stable focus card. Reading the played card's
row before inserting the current transition's Source gives strict earlier-
Source dependence. Adding `source_words[s]` only where `~disabled_by_cut[:,s]`
correctly specializes every cut. The implementation encodes at most one Source
per transition, consistent with current canonical Source installation.

The exact work statement should be:

```text
O(H*S) metadata validation + O(K*(H+S)*W) word work,
```

because `mapped_count` materializes the `[H,S]` equality table. It removes the
catastrophic `[H,S,W]` eligibility product, not every scalar `H*S` term.

### Blocker 1: a mapping may reference an invalid Source

`references_ok` checks only `-1` or in-range. `metadata_ok` is vacuously true
for invalid Sources, and `mapped_count` constrains only valid Sources. Therefore:

```text
source_by_transition = [0]
source_valid         = [false]
```

returns `fragment_ok=true` and a zero result. This silently interprets a
non-null orphan reference as no Source. The reviewed Source-fragment contract
requires rejection.

Patch-ready correction: for every non-`-1` mapping, safely gather and require
the referenced row to be valid:

```text
in_range[t] = 0 <= source_by_transition[t] < S
safe[t] = clip(source_by_transition[t], 0, S-1)
reference_ok[t] = source_by_transition[t] == -1
                  OR (in_range[t] AND source_valid[safe[t]])
fragment_ok &= ALL(reference_ok)
```

### Blocker 2: reverse mapping need not match Source metadata

A valid Source only has to occur once somewhere in `source_by_transition`.
Nothing in `metadata_ok` requires that occurrence to be at
`source_transition[s]`. The scan's later `add_ok` does require equality, so a
malformed Source passes the fragment check and is silently omitted. The
reviewer counterexample:

```text
source_by_transition = [-1, 0]
source_valid         = [true]
source_transition    = [0]
source_available     = [1]
```

also returned `fragment_ok=true` and all-zero output.

Patch-ready correction for every valid Source:

```text
t = source_transition[s]
reverse_ok[s] = t in range AND source_by_transition[t] == s
fragment_ok &= ALL(NOT source_valid OR reverse_ok)
```

Retain `mapped_count==1` to reject duplicate forward mappings. Together these
conditions prove the one-to-one transition/Source geometry assumed by the
recurrence.

### Remaining scan validator and documentation work

Before treating `fragment_ok` as the specialization certificate, also require:

- exact static shapes, including `disabled_by_cut.shape[1] == S`, every root
  vector width `H`, and every Source metadata vector width `S`;
- valid-prefix/canonical invalid Source rows where the current schema requires
  them;
- every valid row nonliteral, focused on `0..49`, available at exactly `t+1`,
  and carrying a canonical packed tail;
- every evaluable root at its transition boundary; every evaluable Play root
  has a valid played Stable Card; and padded/non-evaluable roots publish zero;
- the accepted-history, paired-output, writer-census, root compact-fit,
  no-positive-history, and current fixed-point control certificates imported
  by `violation-mask-factorization-lemma.md`; and
- a separately qualifying exact fallback or exact documented capacity-failure
  behavior when any certificate fails.

At present an evaluable root whose `root_boundary` differs from the scan index
is silently zeroed while `fragment_ok` remains true. That is another reason the
current Boolean is not a complete fragment certificate.

The README is stale: it says the chronological per-focus-card Source scan is
not modeled even though the function and two tests now exist. Update the scope,
algorithm description, reproduction/results, and limitations together after
the scan is corrected.

## 4. Tests and missing adversaries

The eight tests are deterministic and useful. They cover packing/tail for a
generated mask, empty frontier, 32 reduced random enumerations at each frontier
width, several inconsistent bases, one support projection, one three-rectangle
group/union query, query-before-add with two cuts, and one combined
literal/duplicate rejection.

They are not yet the required exactness suite. Add at least:

1. `evidence_feasible=false`, empty feasible support, all four full 25-bit
   domains, maximum legal residuals, zero residuals, repeated identities at
   every copy limit, and exhaustive reduced copy-conflict/support cases;
2. low/high-bit and shape/dtype malformed inputs, padding-only packed bases,
   noncanonical tails, nonprefix validity, residuals above standard counts,
   and canonical invalid-slot fields;
3. zero/full/overlapping rectangle masks, inactive rows, invalid groups, all
   six positive/negative groups, same-classifier assertion/retraction overlap,
   empty-base universals, and the two-world final-universal counterexample;
4. scalar/group-loop versus pair-join differential at `R=181` and `R=905`,
   including grouped outputs, more than 127 contributing rectangles, all-full
   rows, and a test that detects any int8 accumulation overflow;
5. actual Stable-Card/direct/DNF normalization differential against current
   predicate truth on bounded captured plans, with every required fragment
   rejection and capacity edge `180/181/182`;
6. invalid referenced Sources, reverse-map mismatch, duplicated mapping in
   isolation, wrong availability/transition/focus/root geometry, source-word
   padding, `H=S=72`, cut counts including `K=0/1/2`, and dense-eligibility
   versus chronological-scan differential; and
7. targeted read-only current-oracle parity for complete base support and
   historical outputs across reachable five-player roots, including negative
   focused rows, Save Sources, no-positive history, root-fit failure, and both
   fixed-point stages.

Do not treat rejection tests as optional: capacity-truncated/orphan cases are
part of the current fixed-capacity qualification, and the two demonstrated
scan counterexamples are otherwise invisible on canonical happy paths.

## 5. Benchmark and systems review

### What the checked-in timings do establish

The README numbers accurately transcribe the summary JSON:

```text
base B=1 warmed max       4.151 ms
base B=32 batch max      99.911 ms
rectangle loop R=905    275.475 ms, six grouped outputs
pair join R=905           2.559 ms, one ungrouped output
```

The harnesses synchronize each invocation and correctly label all timings as
component-only. The base harness reports whole-batch latency and throughput;
it does not mislabel `batch_latency / batch_size` as measured latency.

### The `100x` claim is not supported

The numerical ratio of the two reported maxima is about `107.7x`, and the
underlying random axis masks use the same seed rule. But
`benchmark_rectangles.py` assigns 905 rows round-robin to six groups and
returns `[6,W]`; `benchmark_matmul.py` ignores group IDs, unions all 905 rows,
and returns `[W]`. These are different outputs and different required work.

A qualifying comparison must implement the exact same six grouped unions with
both algorithms, use identical inputs and output checks, and report the direct
distribution of paired or otherwise controlled runs. Six sequential pair joins
or an unmeasured multiplication of one-union time is not measured evidence.
Until then replace `over 100x faster` with a factual statement that the
single-union pair kernel's reported maximum was 2.559 ms while the six-group
row loop's was 275.475 ms, and explicitly say the ratio is not like-for-like.

### Result files are summaries, not raw samples

All three JSON files omit the individual sample arrays from which p50/p95/p99,
variance, and maximum were computed. They cannot be independently recomputed
and therefore do not meet the project's machine-readable raw-result contract.
Store `samples_seconds` for every static shape, plus any failure/timeout record,
and derive summaries from those saved samples. Current `failures=0` and
`timeouts=0` are constants; the harness neither records exceptions nor imposes
a timeout.

Also record process startup, git/prototype hash, complete thread settings,
precision/matmul settings, relevant environment flags, input/transfer policy,
and peak-memory method. Rectangle and pair files omit even the base file's
`device_count`, x64, and XLA-flag fields. Host-device inputs are constructed
outside warmed timing; say explicitly that warmed timings use resident arrays.
The files report logical output bytes, not peak memory.

Each rectangle count and each batch width is separately lowered/compiled.
That is acceptable exploration, but an integrated no-recompile claim requires
one gameplay topology padded to fixed capacities and compiled before play.

### Optimized HLO and buffer evidence

Reviewer-only optimized CPU inspection found:

| Kernel | Generated code | Arguments | Output | Temporary | Material shapes |
| --- | ---: | ---: | ---: | ---: | --- |
| pair join, `R=905` | 4,008 B | 15,385 B | 48,832 B | 6,087,524 B | `s32[625,625]` dot result |
| grouped loop, `R=905,G=6` | 6,255,584 B | 19,005 B | 292,992 B | 4,687,640 B | `[6,390625]`, no `[905,390625]` |
| physical base, `B=1` | 14,069,592 B | 46 B | 48,832 B | 7,812,500 B | `[1,4,4,390625]` occurrence workspace |
| physical base, `B=32` | 14,069,608 B | 1,472 B | 1,562,624 B | 250,000,000 B | `[32,4,4,390625]` occurrence workspace |
| Source scan, `H=S=72,K=2` | 17,184 B | 3,518,064 B | 7,031,825 B | 9,864,528 B | `[2,50,12208]` carry, `[72,2,12208]` output |

This is useful evidence in both directions:

- the grouped compiler and chronological scan did not materialize the feared
  word-sized `[R,A]` or `[H,S,W]` tensors in this CPU executable; but
- `vmap(build_physical_base)` did materialize a large occurrence workspace.
  Its compiled temporary assignment grew from 7.81 MB at width 1 to 250 MB at
  width 32, while the width-32 output was only 1.56 MB.

For the Source scan, a reviewer-only `vmap` compile at width 4 assigned
14,072,256 argument bytes, 28,127,252 output bytes, and 39,652,144 temporary
bytes. These are not measured peaks, but they show why “leading-axis vmap
compatible” is not enough for a production-relevant batch-memory claim.

Report both logical tensor payload and compiled/observed peak separately.
Consider algebraically reducing the occurrence workspace or chunking the fixed
assignment axis without host control, and benchmark all retained masks,
construction workspaces, fixed-point stages, and batch widths together. The
current base B=32 latency is encouraging component evidence; it is not evidence
that the integrated multi-game step fits memory or remains below one second.

## 6. Patch-ready promotion checklist

Before a second review:

1. Fix both Source map checks exactly as specified and add isolated regression
   tests for each counterexample.
2. Implement one complete capacity/scope validator spanning the imported
   frontier, quotient, shared-base, rectangle, Source, output-pairing, and
   fixed-point-control preconditions; specify exact fallback/status behavior.
3. Enforce canonical low-25-bit and final-word masks at all public packed/IR
   boundaries.
4. Implement and differentially validate the Stable-Card/direct/DNF rectangle
   normalizer; do not call pre-normalized synthetic inputs convention parity.
5. Add an exact grouped pair-join backend and compare like-for-like outputs.
6. Expand adversarial and current-oracle tests listed above.
7. Save individual synchronized samples and complete environment/memory
   evidence; declare the one fixed topology that avoids later recompilation.
8. Measure JIT/vmap behavior and batch memory for every component, then for the
   complete selected-action prototype at a declared simultaneous-game width.
9. Update the stale README and remove generated `__pycache__` artifacts before
   the final protected-file/worktree audit.

Passing these items would justify another component review. It would still not
establish a hard sub-second HSM turn until the complete replay-to-selected-
action path passes semantic differential, adversarial, fixed-capacity,
late-turn, fresh-process, and batched end-to-end gates.
