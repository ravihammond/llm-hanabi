# Independent review: frontier subset-DP prototype

Date: 2026-08-26

Reviewer: `/root/causal_epoch_review`, independent of the candidate author

## Verdict

**REVISE before promotion to `VIABLE`.** The compact subset recurrence,
forward/reverse support construction, singleton-capacity reduction, and bounded
JAX implementation are exact on the candidate's declared zero-padded IR. The
prototype-local suite passed, independent adversarial checks found no DP or
scatter collision, all 660 committed benchmark samples reproduce their stored
statistics, and optimized HLO confirms the intended `3^8` topology rather than
a dense `2^8 x 2^8` operator.

The frozen full-frame wrapper nevertheless rejects the actual source-shaped
input supplied to the protected matcher. Current
`prepare_knowledge_frame_domains` initializes all 50 domains to the full
25-identity mask and marks only represented cards valid; invalid rows therefore
remain **full**, not zero. `solve_frame_4/8` instead requires every invalid row
to be zero. Minimal source-shaped frames and an ordinary boundary-zero shape
with 16 visible singleton cards, four hidden ambiguous cards, and 30 invalid
full-mask rows are satisfiable to the protected matcher, but the candidate
returns `valid_input=false, satisfiable=false`. The existing protected
differential constructs invalid rows as zero and cannot expose this seam
mismatch.

The repair is small and exact: canonicalize invalid rows inside the compiled,
timed full-frame entry point (or add an equally timed exact source adapter),
then add source-shaped and captured-frame differentials. Until that evidence
exists, this snapshot does not pass as the promised full physical component.
The underlying DP remains a strong candidate rather than a rejected idea.

**This review explicitly denies `FINALIST`, `QUALIFYING`, complete HSM parity,
and end-to-end sub-second status.** Even after repair, the component omits
replay, semantic compilation, Decisions, Guards, Sources, Action Licenses,
Follow/Violation hierarchy, Semantic Cells, Mistaken Action, retained-state
updates, and complete selected-action batching.

## Frozen snapshot and authorities

The reviewed source snapshot was:

```text
README.md          04fbe933d4a9ac91477ea479ef1fcacafa867f3cc2e0b99def6f89e77d4ccfba
frontier_dp.py     e996c844ef5c40e5e7291f5dc7dd94b7fe1214cb51b849b30032975cd111de8c
oracle.py          3aa6fd9d4b9289b932f3ac013c063c4cce5fe41227eb904c1027ee9d943e7164
test_frontier_dp.py
                   5c8e05f3e42193f5ea3f0df2156ab7a5bbb56ba46871cd1c1beeb22c39531fb1
benchmark.py       a10689a1b7cc0e4e296c00da51613229c7ed0052ba212e6ac64eb2b2f879f24f
environment.json   0458d61ce0d7d5b965f916de663d6f875948cfa8d44e5d1e1afea315320e983f
raw-results.json   442f9971b7684cf90e98b7a540dedd49eecd030c7247e5bc2c533eb9bd3fb133
```

I reread the prototype skill and treated this as a narrow logic/evidence
question, not an integration. I read the complete README, implementation,
independent scalar oracles, test suite, inspector, benchmark harness,
environment, every raw result, the complete reviewed
`frontier-cardinality-lemma.md`, and
`frontier-cardinality-proof-review.md`. I checked the decisive protected source
in:

- `solver/propagation.py:484-550`, which constructs the actual frame-domain
  matrix;
- `solver/cardinality.py:20-124`, which owns the current emitted-row fixed
  point;
- `solver/matching.py:41-288`, the protected copy-assignment and supported-edge
  oracle;
- `solver/knowledge.py:150-291`, which passes prepared/propagated domains and
  `card_valid` to the matcher and conjoins upstream consistency; and
- `replay/limits.py` plus the cited `AUDIT` sections 7.8-7.14, 8.10-8.14, 9.4,
  10, and 13 for capacities and evidence boundaries.

No protected source or test was edited. The only protected runtime use was the
read-only `enforce_copy_feasibility` oracle imported by the prototype's one
targeted differential and reviewer-local probes.

## Execution record

The entire candidate suite, including its protected matcher differential, ran
in one pytest process:

```text
uv run pytest prototypes/hsm-realtime/candidates/frontier-subset-dp/test_frontier_dp.py -q
13 passed in 2.6s
```

Additional reviewer-only, fixed-seed checks covered:

- independent brute-force comparison at compact `n=0` and three distinct
  `n=8` capacity/domain patterns, including a Hall failure;
- all 50 physical copies reconstructed as shuffled singleton rows;
- sparse, noncontiguous ambiguous cards at Stable Card IDs `7`, `25`, and `49`;
- exact singleton exhaustion and negative residual behavior;
- full-frame `n=0`, `n=3`, `n=8`, and explicit unsupported `n=9`;
- a source-shaped five-player initial-deal frame with 16 visible singleton,
  four ambiguous, and 30 invalid/full-mask rows;
- a six-lane heterogeneous protected-matcher differential;
- a six-lane compact `vmap` mixing valid, empty, high-bit, out-of-bound-count,
  and nonzero-padding cases; and
- recomputation of every summary field from 22 cases and 660 raw samples.

All algorithmic probes passed. A first reviewer harness used a Python-list
index against a JAX array and was corrected to a JAX index before the protected
differential; that reviewer-harness error did not exercise or implicate the
candidate.

Prototype-local execution created bytecode caches; reviewer-created cache
files were removed afterward, leaving the pre-existing `frontier_dp` cache
unchanged. No candidate source, test, result, or documentation file changed.

## Claim disposition

| Claim | Verdict | Finding |
| --- | --- | --- |
| Compact feasibility recurrence | **PASS** | Every disjoint `(S,T)` is represented exactly once; the empty `T` carries a state across an unused identity. |
| Reverse recurrence | **PASS** | `backward[q]` represents identities `q..24`; support correctly reads `backward[q+1]`. |
| Exact supported identity edges | **PASS** | The forward/current/suffix condition is equivalent to an edge lying on a complete identity-capacity partition. |
| `n=0` compact behavior | **PASS** | Empty target is reachable, satisfiability is true, and support is zero. |
| `n=8` behavior | **PASS** | Random, exhaustive-reduced, matching-oracle, brute-force, Hall-failure, and reviewer adversaries agreed. |
| Singleton subtraction/reconstruction | **PASS on candidate IR** | Residual consumption and restoration are exact; excess fixed copies make the whole frame unsatisfiable with zero support. |
| Card compaction/scatter | **PASS** | Ambiguous ranks are unique; zero/`-1` writes from nonambiguous rows cannot beat a live write under `max`. Sparse-card reviewer cases agreed with the matcher. |
| Bound overflow | **PASS as status, no fallback** | `frontier_count>W` returns `frontier_within_bound=false` and no semantic answer. Integration still needs an exact qualifying route. |
| Compact malformed contract | **PASS, typed fixed-shape scope** | High low-level bits, nonzero prefix padding, invalid count, and nonstandard residuals are rejected; active empty domains are valid but unsatisfiable. |
| Full-frame current-source seam | **FAIL** | Actual invalid rows are full-mask; the candidate requires zero and rejects ordinary protected inputs. |
| Heterogeneous `vmap` semantics | **PASS, qualified** | Unit and reviewer batches mixed counts, domains, feasibility, and malformed status without cross-lane contamination. Benchmark lanes vary only among four max-frontier patterns. |
| Static JAX path | **PASS** | Fixed width functions use vector operations and `lax.scan`; no timed Python loop or host callback appears. Batch width remains a separately precompiled shape. |
| `O(I*3^n)` word recurrence | **PASS** | Forward, reverse, and support each visit `I*3^W` topology pairs; preprocessing is separately bounded. |
| Raw timing transcription/statistics | **PASS** | README values match raw data; all percentiles, maxima, variances, throughput fields, and deadline counts recompute. |
| Synchronization and timing phases | **PASS** | Every array leaf is synchronized; transfer, lowering, compilation, first execution, warmups, samples, and output transfer are separated. |
| Memory claims | **PASS, qualified** | XLA buffer analysis and aggregate process RSS are labeled distinctly from analytical logical storage; per-case physical peak is not measured. |
| Complete physical-component benchmark | **REVISE** | DP preprocessing/support are timed, but the current-source canonicalization is absent and benchmark frames make all 50 rows valid. |
| Complete selected-action latency | **NOT MODELED** | Component timings cannot establish any hard HSM gate. |

## 1. Exact recurrence and support proof

### Feasibility: PASS

For fixed padded width `W`, the ternary geometry assigns each padded card one
of three states: absent from the transition, in prior subset `S`, or in current
identity subset `T`. It therefore enumerates each ordered disjoint pair `(S,T)`
once and only once. For identity `q`, `_choice_matrix` establishes:

```text
choice_valid[q,T]
  iff T is contained in the cards whose domains permit q
  and popcount(T) <= residual[q].
```

`_transition` scatters true contributions to `S union T`. Because empty `T`
is always valid for a nonnegative residual, it preserves the route where
identity `q` is unused. Induction over the scan yields exactly:

```text
forward[q,S]
  iff identities 0..q-1 assign exactly S within all domains/capacities.
```

With padded domains zero, no valid `T` contains an inactive card. The target
is exactly the low `n` card bits. `forward[25,target]` is consequently true iff
all active frontier cards have a complete copy-respecting assignment. This
matches the reviewed matching equivalence.

At `n=0`, target is zero and the all-empty route survives all identities; the
compact result is valid and satisfiable with zero support. At `n=W`, target is
the complete subset. Both `n=0` and `n=8` passed the suite and independent
probes.

### Reverse indexing and support: PASS

Scanning `choice_valid[::-1]` from the empty state and reversing its output
constructs:

```text
backward[q,U]
  iff identities q..24 assign exactly U.
```

The appended empty row is therefore `backward[25]`. For identity `q`, the
implementation combines `forward[q]`, its eligible `T`, and
`backward[q+1, target-(S union T)]`. On any term surviving the first two gates,
`S union T` is a subset of target; bitwise XOR is therefore exact set
difference. OR-reducing all `T` from complete terms into an eight-bit card mask
and installing bit `q` on those cards returns precisely every identity edge
occurring in at least one complete assignment.

If the final target is unreachable, the implementation zeros all support. No
same-identity copy label is observable in the current matcher's output, so the
identity-level support is sufficient.

### Complexity: PASS, scoped

The three scans each examine `25*3^W` pair entries:

```text
W=4: 3*25*81    = 6,075 pair visits
W=8: 3*25*6,561 = 492,075 pair visits.
```

Choice construction, singleton census, compaction, and reconstruction add
fixed `O(25*2^W + 50*25)` work. Storage is
`O(25*2^W + 3^W)` per transformed lane plus topology constants. Once the
reviewed frontier theorem applies, this physical term has no history-length
parameter. That proved bound is not a wall-clock or complete-HSM bound.

## 2. Full-frame preprocessing and the source-seam counterexample

### Singleton and scatter algebra: PASS

For each valid nonempty row, a power-of-two domain is a fixed singleton. The
wrapper counts each singleton identity, subtracts it from the standard copy
count, and sends only multibit rows to the DP. A negative residual gates the
whole result unsatisfiable; clipping is used only to keep the speculative
static DP safe. On a satisfiable frame, fixed singleton rows recover their sole
bit, ambiguous rows receive exact compact support, and all other rows receive
zero.

`_compact_ambiguous` uses a prefix sum to assign each ambiguous row a distinct
rank. Nonambiguous and overflow rows write zero domains and card ID `-1`, so
their clipped scatter collisions cannot overwrite a live nonzero/card-ID write
under `max`. Live reconstruction slots also map to distinct Stable Card IDs.
Reviewer tests with ambiguity interleaved across low, middle, and final card
rows agreed with the protected matcher.

### Actual protected input is not zero-padded: FAIL

`prepare_knowledge_frame_domains` starts with:

```text
domains    = full 25-identity mask on all 50 rows
card_valid = false on all 50 rows
```

It narrows and marks only rows with applicable restrictions/assumptions.
Identity relations and current Cardinality rows do not canonicalize invalid
rows to zero. `enforce_copy_feasibility` ignores their domains by gating cards
with `card_valid`; it zeros invalid rows only in its **output**.

The candidate instead computes:

```text
invalid_rows_zero = all(card_valid OR domains == 0)
valid_input = low_bits_only AND invalid_rows_zero
```

This is an invented input invariant, not the current call-seam invariant.
Reviewer reproduction gave:

```text
case                         candidate              protected matcher
all cards invalid/full      invalid, unsat          sat, zero support
card 0 singleton bit 0,
49 cards invalid/full       invalid, unsat          sat, support[0]=bit 0
16 singleton + 4 hidden,
30 cards invalid/full       invalid, unsat          sat, 20 supported cards
```

The third geometry is the ordinary five-player initial-deal visibility shape,
not corrupt data. The first two isolate the input-contract defect. Together
they also show why the candidate's advertised full-frame `n=0` behavior is
untested at the actual source boundary: every existing n=0 case supplies zero
invalid domains.

### Patch-ready correction

Prefer canonicalization inside the fixed compiled full-frame function:

```text
source_domains = as_uint32(identity_domains)
normalized = where(card_valid,
                   source_domains & LOW_25_MASK,
                   uint32(0))
low_bits_only = all(~card_valid OR
                    ((source_domains & ~LOW_25_MASK) == 0))
```

Then derive `nonempty`, singleton counts, ambiguity, compaction, and support
from `normalized`. Invalid-row payload is semantically irrelevant to the
protected matcher and may be discarded. If the specialization wants to
validate the *current-emitted* source representation as well, allow the
protected full-mask invalid value, not only zero. An equivalent separate
adapter is acceptable only if its work, synchronization, validation, and
fallback are inside the declared component/turn boundary.

Add at least these persistent tests:

1. all invalid/full rows, expecting satisfiable empty matching;
2. one valid singleton plus 49 invalid/full rows;
3. sparse noncontiguous singleton/ambiguous rows with invalid/full padding;
4. actual captured outputs from `prepare_knowledge_frame_domains` before and
   after current Cardinality propagation; and
5. protected matcher differential on all of the above.

Update the README's canonical input contract and benchmark boundary only after
the chosen adapter is implemented.

### Other malformed/bound behavior: PASS, qualified

The compact entry points correctly distinguish malformed structure from
physical inconsistency:

- active domain zero is structurally valid but unsatisfiable;
- high bits, nonzero compact padding, count outside `0..W`, or a supplied
  residual outside standard bounds are invalid and yield zero support;
- a full-frame negative derived residual is a valid physical frame but
  unsatisfiable; and
- `frontier_count>W` is a valid but unsupported specialization result, not a
  heuristic satisfiability answer.

Shape and dtype are tracing/API contracts, not `valid_input` data checks.
Wrong shapes may fail tracing, and casts from wider/noncanonical host values
can lose information before validation. The README already names the fixed
uint32/bool shapes for the full APIs; give the compact residual/count dtypes
the same precision if malformed direct callers are in scope.

An integrated exact algorithm must provide a separately qualifying fallback or
preserve the documented capacity-failure behavior when `frontier_within_bound`
is false. The source theorem makes that route unexpected on supported current
frames; finite tests do not remove the fallback obligation.

Finally, the DP owns physical copy semantics only. The integrated caller must
still conjoin upstream `state.consistent`, empty-domain, Cardinality/capacity,
and compiler-fit status exactly as current `knowledge.py` does.

## 3. Test and oracle review

### Existing evidence: PASS within its IR

The oracles are independent of the recurrence. `matching_oracle` uses labeled
copy slots and force-one-edge feasibility; `brute_force_oracle` enumerates
assignments. They import only deck constants and the input mask limit from the
candidate.

The suite genuinely contains:

- 2,304 exhaustive two-card/three-identity cases, including empty domains;
- 128 fixed-seed heterogeneous compact width-eight comparisons;
- exact edge support, exhausted capacity, duplicate identity, empty domain,
  malformed padding/count/residual, and `n=0/4/8` cases;
- full-frame singleton preprocessing, negative residual, bound status, and
  zero-padded malformed rows; and
- 16 fixed-seed full-frame comparisons with the read-only current matcher.

All 13 collected test cases passed in one process. Reviewer brute-force and
protected differentials extended coverage to sparse placement, exact all-copy
singleton reconstruction, max width, Hall conflicts, and mixed-lane status.

### Missing promotion evidence

Besides the blocking source-shaped cases above, preserve the proof review's
remaining falsification requirements:

- reachable five-player histories demonstrating the `4/8` frontier bound at
  every relevant compiled frame, including future births, repairs, all outer
  observers, final round, plays/discards/failed plays, and clues;
- captured-plan comparison of the existing physical-witness Boolean, not only
  the standalone matcher;
- explicit rejection/fallback tests for general Cardinality rows, optional
  assumptions outside the reviewed call graph, and proof/capacity failure;
- permutation/metamorphic tests showing compaction order and sparse Stable Card
  placement do not change feasibility or per-card support; and
- full-frame heterogeneous `vmap` with actual source padding, variable
  frontier counts `0..8`, feasible/infeasible lanes, and malformed/unsupported
  status together.

These are necessary to move the source theorem from proof-screened to
reachable/captured empirical evidence. They are not evidence against the DP
recurrence.

## 4. JAX lowering, memory, and batching

### Transformability: PASS

The two widths are separate statically shaped functions. Module-import NumPy
constructs topology constants before compilation; the timed functions use JAX
array operations and `lax.scan` only. Scalar and `vmap` entry points compile
without callbacks, dynamic allocation, recursion, Python timed loops, x64, or
data-dependent shapes. Different batch widths are separate shapes that must be
compiled before gameplay, as the README says.

Heterogeneous compact and full-frame batches matched scalar results in tests
and reviewer probes. Static scans do equal work per lane, so feasibility does
not cause host divergence.

### Optimized-HLO inspection

Reviewer compilation of `solve_frame_8_batch` at batch widths 1, 64, and 1,024
exactly reproduced the committed XLA buffer fields:

| Batch | Arguments | Output | Temporary | Generated code |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 250 B | 355 B | 106,096 B | 53,488 B |
| 64 | 16,000 B | 19,696 B | 6,754,272 B | 56,784 B |
| 1,024 | 256,000 B | 314,416 B | 108,061,152 B | 58,312 B |

No `[256,256]` or `[B,256,256]` Boolean tensor appeared. The HLO did contain
the expected pair workspaces such as `[B,6561]` and forward/reverse tables such
as `[B,26,256]`. At batch 1,024 it also contained lane-expanded
`s32[1024,6561,2]`-class workspaces. Thus the implementation avoids the rejected
`4^8` operator but retains predictable, roughly linear batch memory. These are
compiled buffer assignments, not observed physical peak.

The committed `612,204,544`-byte process RSS is one cumulative high-water mark
after compiling/running all 22 shapes. It is honestly labeled and useful, but
cannot attribute peak RSS to a particular batch. A finalist needs isolated
fresh-process peak measurements for its declared integrated width.

### Batch coverage: PASS for component exploration, not integration

The width-eight throughput series peaks at batch 512 and declines at 1,024,
so the committed sweep establishes CPU saturation for this kernel. Batch 64 is
explicitly a research-representative component width, not a production
topology. Width four was still increasing through 1,024, but the harder
width-eight path supplies the stated saturation observation.

The benchmark's “heterogeneous” lanes repeat four maximum-frontier patterns.
They vary domain density and include one Hall-failure pattern, but not frontier
count, sparse card placement, malformed status, or current full-mask padding.
Add those patterns after fixing the source adapter to expose real SIMD and
compaction variation.

## 5. Benchmark evidence

### Raw evidence and transcription: PASS

`raw-results.json` contains 22 cases and all 660 synchronized samples. I
independently recomputed every p50/p95/p99, maximum, population variance,
throughput median/minimum, and deadline count; all fields agree exactly. The
README table matches the stored values after rounding. The environment file
matches the environment embedded in the raw result.

The committed hardest rows are therefore valid component measurements on the
declared Apple M3 CPU:

```text
width 8, batch 1:    p50 0.024696 s, p99 0.056000 s, max 0.059931 s
width 8, batch 64:   p50 0.085728 s, p99 0.087551 s, max 0.087717 s
width 8, batch 512:  p50 0.308870 s, p99 0.351640 s, max 0.354767 s
width 8, batch 1024: p50 0.680306 s, p99 0.704241 s, max 0.704444 s
```

There are no recorded case failures or one-second **deadline exceedances**.
The harness does not impose a wall-clock timeout, so do not relabel those
counts as completed timeout testing.

### Methodology: mostly PASS, with repair requirements

`_sync` blocks every output leaf, so exact support reconstruction is inside the
timed call even though the benchmark's first-result assertion checks only
satisfiability. Host input transfer, lowering, compilation, first compiled
execution, five warmups, 30 warmed calls, and one output transfer are separate.
Whole-batch makespan and the distribution of actual `B/sample` throughput are
reported without presenting a latency quotient as measured per-turn latency.
The fresh-process import probe and relevant CPU/JAX/thread/precision fields are
present.

One reviewer fresh process reran width eight at batch 64 with three warmups and
ten repetitions. It reproduced the XLA memory fields and remained below one
second, but showed normal run-to-run/system-load variation:

```text
first 0.091916 s; p50 0.091028 s; p99 0.143047 s; max 0.147824 s.
```

This does not invalidate the committed raw run; it reinforces why maxima,
fresh processes, and multiple corpora matter.

Before re-review:

1. benchmark the corrected source adapter inside the compiled boundary;
2. validate full supported-domain output or a collision-free expected checksum
   at least once per benchmark case, not satisfiability alone;
3. add source-shaped sparse/variable-frontier heterogeneous workloads;
4. include repository commit and candidate file hashes in environment/results;
5. distinguish deadline counting from an actual timeout mechanism; and
6. for any finalist, report isolated per-case observed peak in addition to XLA
   analysis and cumulative sweep RSS.

The zero semantic-cache construction/invalidation claim is accurate: topology
is a fixed compile-time constant and every input recomputes the component. Its
startup and compilation are reported separately. This says nothing about the
retained state or invalidation cost of an integrated HSM architecture.

## 6. File/resource guardrails and promotion checklist

All candidate text/source/result files are below 1,000 physical lines. The
largest Python file is 371 lines; AST inspection found the longest callable is
63 physical lines. The compact one-line raw JSON satisfies the physical-line
rule, although pretty-printing or a documented inspection command would make
review easier. Remove the pre-existing `__pycache__` artifact before the final
worktree audit.

Required promotion sequence:

1. Accept and canonicalize actual full-mask invalid rows inside the timed JAX
   frame path, or implement an equivalent exact timed adapter.
2. Add source-shaped, captured preparation/propagation, sparse compaction, and
   protected matcher tests.
3. Rerun the full correctness and benchmark suites and preserve new raw
   samples, hashes, and memory evidence.
4. Complete reachable-history frontier and captured-witness falsification from
   the proof review.
5. Specify and test the exact route for an unsupported bound, general
   Cardinality relation, or failed proof/capacity certificate.

After items 1-3, the implementation can be reconsidered as a `VIABLE`
physical-copy component; items 4-5 remain mandatory before relying on its seam
in an integrated exact design. None of these component results can satisfy the
hard selected-action gates without a complete integrated prototype and
independent semantic, complexity, JAX, benchmark, and adversarial approval.

## Superseding re-review of the corrected snapshot

Date: 2026-08-26

Reviewer: `/root/wave1_dynamic`, independent of both the candidate author and
the original reviewer

### Superseding verdict

**PASS for promotion to `VIABLE` as a narrow physical-copy component.** The
blocking source-boundary counterexample in the original review is closed.
Invalid Stable Card rows are now canonicalized according to `card_valid`
inside the compiled full-frame kernel, and both constructed source-shaped and
actual current-source differentials exercise the repaired seam. All 15
prototype-local tests pass. The committed 22-case/660-sample benchmark is
internally coherent, its documented `1.05434725`-second outlier is real and
honestly disclosed, and an independent fresh 22-case sweep completed without
harness failures.

This is **component-only and nonqualifying**. It is not approval as a
`FINALIST`, a complete selected-action algorithm, full HSM parity, or evidence
that every turn is below one second. In fact, both the committed and fresh
width-eight/batch-1,024 sweeps contain warmed calls above one second. Promotion
to `VIABLE` means only that the exact bounded physical feasibility/support
component now has a runnable, source-shaped prototype worth integrating and
testing behind the still-required theorem/capacity gates.

### Corrected snapshot

```text
README.md          b8ad448b7c5cd7be13e17034553e1b8c3d8fea398073c8571ace145d4b53b00d
frontier_dp.py     5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4
oracle.py          3aa6fd9d4b9289b932f3ac013c063c4cce5fe41227eb904c1027ee9d943e7164
test_frontier_dp.py
                   e5d9a81cc25d06774ed8463a909d0a3b1f0409b885487be13eccdc033c8580ce
benchmark.py       d06ed54c6551b5d658283f06a752e8f51964278764a06c2ac21589721ad223b7
environment.json   0ef708b0b2d8a2d570de6d9238a73af86cde5c364a2d3d8b2ec541739c2d1273
raw-results.json   abd32ed4f11f806aa2e8e1acbcb618d24b44d4fa29504cdf789017aab11b8671
```

No candidate source, documentation, environment, or result file was edited
during this re-review. The review used the same protected preparation,
cardinality, Knowledge, and matching authorities cited above and independently
retraced their decisive seam: preparation initializes all 50 domains to the
full mask and marks represented cards valid;
cardinality leaves invalid payload irrelevant; Knowledge passes the domains
and `card_valid` to matching; and matching gates assignment and output by
`card_valid`.

### Blocking counterexample closure: PASS

The corrected `_solve_frame` now performs, in order:

```text
domains = as_uint32(identity_domains)
valid_cards = as_bool(card_valid)
normalized = where(valid_cards, domains & LOW_25_MASK, 0)
low_bits_only = all(not valid_cards or no high identity bits)
```

All singleton detection, singleton copy census, ambiguity detection,
compaction, subset DP, and support reconstruction consume `normalized`.
Consequently an invalid row's full-mask payload cannot become an ambiguous
card, consume copies, fail validation, or enter the DP. High bits on a *valid*
row remain rejected. This is exactly the membership behavior of the protected
matcher, whose compatibility matrix may contain payload for invalid rows but
whose card loop and returned support are gated by `card_valid`.

The normalization is not a host adapter hidden outside the timing boundary.
`solve_frame_4_batch` and `solve_frame_8_batch` are JITs of `vmap(_frame_*)`;
`_frame_*` calls `_solve_frame`; and the harness lowers, compiles, and times
that batched solver directly. Its sparse workload variant sends full-mask
invalid rows to the device. The `where` normalization and every downstream
operation therefore execute in each synchronized `compiled(*device_inputs)`
call. Host construction and transfer remain separately reported, as claimed.

The persistent differentials are meaningful and complementary:

1. `test_source_shaped_full_padding_matches_protected_matcher` compares two
   lanes directly with `jax.jit(vmap(enforce_copy_feasibility))`: one valid
   singleton plus 49 invalid full-mask rows, and an initial-deal-shaped lane
   with 16 singleton rows, four live full-domain ambiguous rows, and 30 invalid
   full-mask rows. It checks satisfiability and the complete 50-row supported
   domain output.
2. `test_actual_prepared_turn_zero_frame_matches_protected_matcher` constructs
   the seed-0, five-player Turn-0 current-actor frame through current protected
   replay, selected request preparation, plan compilation, Knowledge Frame
   lookup, domain preparation, and cardinality propagation. It first asserts
   that every invalid row still contains the full mask, then compares complete
   candidate and protected-matcher outputs.

The second test is source-derived rather than a hand-shaped restatement of the
candidate contract. It is still only one Turn-0 frame; it does not establish
the frontier theorem over reachable histories, repair/future-birth states, all
observers, or non-ONTIC frames. The 16-frame randomized protected differential
continues to use zero padding, but the two new tests specifically cover the
previously invisible source seam. The original one-singleton and ordinary
deal-shaped counterexamples now agree, and the code-level `where` also covers
the all-invalid/full-mask case. The prior blocker is closed.

### Test execution

The sole test command was the permitted prototype-local file, not a protected
H-Group suite:

```text
uv run pytest prototypes/hsm-realtime/candidates/frontier-subset-dp/test_frontier_dp.py -q
............... [100%]
```

Exit status was zero and all 15 collected items passed. The count consists of
ten test functions with the malformed-input function expanded to six
parameter cases. The run includes 2,304 exhaustive reduced instances, 128
fixed-seed compact comparisons, 16 randomized full-frame matcher comparisons,
the two new source-shaped differentials, and the previously reviewed edge and
batch cases. This is sampled/differential evidence in addition to the recurrence
proof; it is not exhaustive reachable-game semantic evidence.

### Committed raw-result audit

Independent `jq` recomputation established:

- exactly 22 cases: widths 4 and 8 crossed with batch widths
  `1,2,4,8,16,32,64,128,256,512,1024`;
- exactly 30 samples per case and 660 synchronized warmed samples total;
- five warmups, zero timed/harness failures, and one stored deadline
  exceedance;
- exact agreement for every p50, p95, p99, maximum, throughput p50/minimum,
  and deadline count;
- population-variance agreement within independent floating-point summation
  roundoff (maximum absolute delta below `9e-19` seconds squared); and
- exact equality between the environment embedded in the raw result and the
  adjacent `environment.json`.

The sole committed deadline breach is sample 16 of width 8, batch 1,024:

```text
sample                 1.054347250 s
stored p50             0.6902927705 s
stored p99             0.98799696593 s
stored maximum         1.054347250 s
stored exceedances     1
```

Thus the README's rounded `1.054347` maximum and statement that one of 660
samples exceeded one second are accurate. The benchmark counts samples at or
above the deadline; it does not implement a timeout, and the README preserves
that distinction.

### Fresh benchmark reproduction

I reran the README's full command with output paths redirected to reviewer
scratch space, preserving the candidate's committed evidence:

```text
uv run python prototypes/hsm-realtime/candidates/frontier-subset-dp/benchmark.py \
  --batch-widths 1,2,4,8,16,32,64,128,256,512,1024 \
  --warmups 5 --repetitions 30 --output <scratch>/raw-results.json \
  --environment <scratch>/environment.json
```

It again produced 22 cases and 660 internally consistent samples with zero
harness failures. The same hardware/software fields were observed, all 22 XLA
memory-analysis records exactly matched the committed records, and the fresh
width-eight results included:

| Batch | Fresh p50 | Fresh p99 | Fresh max | >=1 s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.025643 | 0.026067 | 0.026080 | 0 |
| 64 | 0.093139 | 0.096635 | 0.097377 | 0 |
| 512 | 0.407810 | 0.542031 | 0.548414 | 0 |
| 1,024 | 0.855592 | 1.145148 | 1.155739 | 3 |

This reproduces the executable topology and the broad performance envelope,
while also showing material load/run variation at saturation. It does not
reproduce the exact committed latency samples, nor should the committed
single-outlier run be used as a universal maximum. At the declared component
batch width 64, both runs remain far below one second; at batch 1,024, both
runs falsify an all-calls-below-one-second claim. The scratch results were not
added to the repository because this review was authorized to append only this
artifact.

### README and guardrail audit

**README: PASS.** Its table is an exact six-decimal transcription of the
committed raw fields. It names the Apple M3/JAX environment, whole-batch
boundary, synchronization, compile/first/warm phases, source-padded workload,
one recorded outlier, batch-64 declaration, and excluded HSM work accurately.
It repeatedly denies end-to-end, finalist, qualifying, and complete-parity
claims. Its statement that width-eight throughput peaked at 512 is true of the
committed series; the fresh series peaked at 256 and then declined, reinforcing
that this is saturation evidence rather than a fixed production optimum.

The harness checks structural status and expected satisfiability for each
benchmark lane, not an independent supported-domain checksum for every timed
workload. This is a nonblocking evidence limitation because all returned leaves
are synchronized (so support construction remains timed) and the correctness
suite compares full supported domains against independent/protected oracles.
An integrated finalist benchmark should still validate a collision-resistant
expected complete output per corpus case and preserve raw fresh-process runs.
The raw result also lacks repository revision and candidate hashes; the frozen
snapshot above supplies the latter for this review, but future evidence should
embed both.

**Resource limits: PASS.** Every candidate file is below 1,000 physical lines;
the largest is `test_frontier_dp.py` at 387 lines, followed by `benchmark.py`
at 385 and `frontier_dp.py` at 340. The longest callable is the 76-line actual
Turn-0 differential; `_solve_frame` is 68 lines and benchmark `main` is 60.
No callable exceeds 100 physical lines. Prototype execution created only local
bytecode-cache changes; no protected source or test was edited.

### Remaining gates after `VIABLE` promotion

The original review's source-seam items 1-3 are satisfied: normalization is
inside the timed kernel, persistent source-shaped/current-source tests exist,
and correctness/benchmark evidence was regenerated. The following remain
mandatory before this component can be trusted in an exact integrated engine:

1. reachable-history falsification of the 4/8 frontier theorem across every
   frame family, observer, birth/repair/zone transition, and late-game case;
2. captured comparison at the complete physical-witness consumer, including
   upstream consistency and semantic-cell branching;
3. an exact route for frontier overflow, general Cardinality rows, or a failed
   source/capacity certificate;
4. integration timing that includes all HSM replay, semantic, Source,
   Follow/Violation, Mistaken Action, and retained-state work; and
5. declared-batch adversarial measurement with no warmed turn above one second
   before any `QUALIFYING` claim.

Subject to those explicit boundaries, the corrected prototype passes the
`VIABLE` component funnel gate. It does not pass any hard completion gate.
