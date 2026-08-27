# Independent review: retained direct chronology candidate

Date: 2026-08-26

Reviewer: `/root/chronology_retained_review`, independent of the candidate
author

Review target: `prototypes/hsm-realtime/candidates/chronology-retained/**`

Execution boundary: I read the candidate, its tests and benchmark statically. I
did not run pytest, a JAX program, lowering, compilation, or a benchmark. The
author reports fifteen passing candidate-local nodes; this review treats that
as author-reported evidence, not an independent execution.

## 1. Result first

**Overall verdict: REVISE; retain `CONCEPTUAL`.**

The central retained-chronology theorem survives independent source review:
for a fixed outer observer in one canonical five-player generation, an
ordinary append does not change an old literal `CURRENT_ACTOR` physical input;
at most eight born cards are ambiguous in such a frame; exact width-eight
subset DP therefore preserves the protected supported hand domains; and a
paired round-robin carry has at most five newly missing roots on an ordinary
turn. The candidate rebuilds the literal plan and solver state, so this narrow
reuse does not stale Decisions, Sources, convention meanings, or current
action state.

That is a conditional semantic pass for the retained chronology component,
not approval of the current artifact as a finalist or full HSM replacement.
Material blockers remain:

1. The fallback can label malformed prepared-hand geometry exact. A failed
   hand/source certificate routes to the adaptive direct solver, but that
   solver's result is not conjoined with the failed certificate before
   `exact_output` is returned.
2. The state is exact as an opaque compiler-produced internal carry, not an
   authenticated external cache. Changing both mask copies is enough to evade
   the mirror check; changing the stored source witnesses is not required.
   The current wording overstates corruption detection and provenance.
3. Several claimed canonical-state invariants are not checked, including
   `cached_through <= observed_boundary`, stored hand range/uniqueness, and
   recomputation of stored certificate fields. There is no schema or
   specialization-version coordinate for restored state.
4. The full wrapper hard-codes `mcvp_enabled=False`; it cannot preserve the
   complete static H-Group profile contract.
5. Full selected-action parity is tested only against another prototype at
   boundary zero. The current integrated dense path, maximum-history games,
   every convention family, repairs at the envelope, and canonical
   Follow/Violation have not been differentially established here.
6. The benchmark is unrun. Although its timed callable is a genuine complete
   MCVP-off prototype selected path, the harness omits p99, first execution,
   process startup, transfer timing, throughput, observed peak memory, failure/
   timeout reporting, complete provenance, and output parity. Its pretty
   72-turn JSON would also violate the repository's 1,000-line file limit.

Separate verdicts are:

| Review axis | Verdict | Reason |
| --- | --- | --- |
| Retained chronology semantics | **PASS, conditional** | Exact for compiler-produced, correctly paired, canonical five-player state under the frozen literal-writer/frontier premises. |
| Invalidation and state protocol | **REVISE** | Ordinary append and Grounded Repair are sound, but malformed adaptive handling and stated cache/provenance checks are too weak. |
| Complexity | **PASS for the narrow bound** | Ordinary chronology physical work is fixed at five width-eight kernels; repair/full work is fixed at 73. This does not bound the rest of selected HSM below one second. |
| JAX transformability | **PASS, conditional; memory unproved** | Static pytree kernels and an explicit batch route exist, but `scan`/`pmap` composition, HLO branch behavior, and integrated memory are unmeasured. |
| Benchmark methodology | **REVISE and unexecuted** | Complete prototype path is timed, but required phases/statistics/provenance and corpus coverage are missing. |
| Hard sub-second gate | **NOT TESTED** | There are no retained-candidate raw results. |

Nothing in this review supports `FINALIST`, `QUALIFYING`, universal
sub-second, production-suitable, or complete semantic-parity language.

## 2. Frozen snapshot and authorities

The five requested target hashes at the start of review exactly matched the
author's freeze:

| Target | SHA-256 |
| --- | --- |
| `README.md` | `83648e7a9ce02f8b5626097c05d44061e667b4eb35b5845309f8ff6949a9c820` |
| `benchmark.py` | `86f0cba3e3eaeeb27aa3cef86235278e14b53ef28ed541f9eee8010d3408efbe` |
| `chronology_retained.py` | `88d554f2d286a4b9f5ea896ca9c42ba64b5bf73cbe0887d1924fd6e061dc7514` |
| `selected_path_retained.py` | `410e44fba7305c0e41ad0a72235c6817b17bc037316ebeddca1b98fc758915e1` |
| `test_chronology_retained.py` | `3bbb4cdc1575abdacb11ac3f0044386cd74747c788fa70b6a08e63ae347063cf` |

Important transitive inputs were:

| Input | SHA-256 |
| --- | --- |
| `chronology-direct/chronology_direct.py` | `11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c` |
| `integrated-dense-engine/frame_solver.py` | `567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5` |
| `frontier-subset-dp/frontier_dp.py` | `5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4` |
| `integrated-dense-engine/accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `integrated-dense-engine/historical_dense.py` | `c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68` |
| `integrated-dense-engine/current_action.py` | `3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62` |
| `integrated-dense-engine/selected_classifier.py` | `d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9` |
| max-history `corpus.json` | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| plan-decomposition `raw-results.json` | `c4f6c151ec6c360146e38d9ec189b5e8ef9f7a3f6df32cd0fe9cd9cd48e5f89c` |
| `uv.lock` | `3fc25408a947da0e68387262e47feecaf02df9571edf29a6f609f4c1f6bb6756` |
| `AUDIT` | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |

The executable is not frozen by the five local hashes alone: both candidate
modules dynamically load the transitive prototype files, and the benchmark
imports protected HSM, JAXMARL, fixtures/corpus, and dependency state. The
benchmark's own `_hashes` function covers only three local files
(`benchmark.py:180-188`).

I used these authorities directly:

- ADR-0024 for the one-engine/two-operation selected contract;
- `AUDIT` sections 6.1, 6.7, 7.1-7.3, 8.1-8.3, 10.1-10.7,
  11.1-11.6, 12, and 13;
- `replay/projection.py:132-181,228-358`;
- `replay/preparation.py:138-153,196-378`;
- `replay/archive.py:144-272,335-724,726-882`;
- `history/interpretation.py:118-314`;
- `solver/plan_compilation.py:76-267`;
- `solver/propagation.py:484-551` and `solver/matching.py:150-288`;
- the reviewed frontier lemma and both frontier proof/prototype reviews;
- `evidence/reviews/chronology-direct-proof-review.md`;
- the plan decomposition and authority-validated maximum-history corpus; and
- the current integrated-component reviews where the selected wrapper imports
  their work.

Protected sources and tests were read only.

## 3. Observable seam and claim disposition

The reviewed cache is not a cache of H-Group convention truth. Its semantic
payload at coordinate `(outer observer o, root r)` is exactly the supported
Candidate Identity Mask for each HSM Hand Slot of the historical actor at `r`.
The call still rebuilds:

- the privacy-safe Observer Replay Projection and all prepared actor rows;
- the complete literal 17-table `ActionLocalPlan`;
- the literal plan's `SolverState`;
- accepted history, both Source stages, Mistaken Action, current meanings, and
  final hierarchy in the selected wrapper.

This narrowness is important. `AUDIT` section 11 says none of those semantic
values currently survives a turn. The candidate changes only the direct
chronological hand-support seam; it does not claim an append theorem for
Sources, Decisions, Mistaken status, convention-derived beliefs, or final
Follow/Violation.

| Claim | Result |
| --- | --- |
| Literal `CURRENT_ACTOR` direct solve equals protected chronology | **PASS under frozen writer premises**, inherited from the independent direct proof and rechecked against current writers. |
| Old fixed-observer row is stable under ordinary append | **PASS.** |
| Non-ONTIC five-player ambiguity is at most eight cards | **PASS under canonical archive/projection premises.** |
| Width-eight subset DP preserves exact identity support | **PASS under its reviewed low-25-bit/current-cardinality premises.** |
| Ordinary paired turn has at most five newly installed roots | **PASS.** Physical kernel slots are always five, even when fewer rows are installed. |
| Grounded Repair invalidates every semantically affected cached suffix | **PASS for canonical repair admission.** |
| Same-generation current-observer branch/source change is caught | **PASS through exact stored-input comparison.** |
| Every malformed prepared input fails closed | **FAIL.** Adaptive output omits the failed hand/source certificate. |
| Cache state is collision-free/authenticated | **FAIL as external-state language; PASS only as trusted opaque carry.** |
| Exact MCVP-off selected wrapper | **NOT ESTABLISHED end to end.** Only boundary-zero prototype parity is present. |
| Exact full static HSM profile | **FAIL.** MCVP is hard-coded off. |
| Complete max-history/every-convention parity | **NOT TESTED.** |

## 4. Conditional proof of retained chronology

### 4.1 The direct physical input is exact

For a literal `CURRENT_ACTOR` frame at root `r`, protected
`compile_action_local_plan` emits one unguarded, unsourced Identity Restriction
for every card born by `r`. Its allowed mask is exactly
`observer_identity_mask_by_boundary[r, actor, card]`
(`plan_compilation.py:162-236`). Literal Cardinality rows belong only to the
outer-observer `ONTIC` coordinate (`plan_compilation.py:104-159`), and every
relationship/convention table is empty before accepted history is appended.

`boundary.actors.identity_domains[r]` is the same observer-relative all-card
domain (`preparation.py:243-260,315-348`). Therefore the generic literal frame
and the direct candidate own the same pair:

```text
card_valid[c] = 0 <= birth_boundary[c] <= r
domain[c]     = prepared_actor_domains[r,c] for valid cards.
```

The candidate canonicalizes invalid membership through `card_valid`, runs
standard-deck copy feasibility, and gathers the actor's hand. Protected
matching ignores invalid-card payload and returns identity-level supported
edges (`matching.py:150-288`). The frozen direct proof already establishes
that no discarded literal field can narrow this frame's supported domains.

The result is snapshot-scoped. `test_literal_writer_premise_is_still_exact`
checks a boundary-three instance, but no on-device runtime certificate proves
that a future literal writer still has this row family. The adaptive fallback
also bypasses the literal plan, so it is not a generic semantic fallback for a
future writer change.

### 4.2 Fixed-observer append stability is exact

Fix outer observer `o` and cached root `r`. An accepted ordinary transition
writes only the new checkpoint and transition row. Earlier boundary-indexed
archive rows remain unchanged by contract (`replay/state.py:197-220`; the card
and clue reducers in `archive.py:335-724`). A new Stable Card has birth at the
new post-action boundary, so `birth <= r` stays false at every older root.

For historical actor `a`, `build_observer_projection` at row `r` uses:

- `a`'s literal domain for cards owned by `a`; and
- outer observer `o`'s remembered-or-literal domain **at row `r`** for cards
  visible to `a`.

The later selected evidence boundary masks unavailable suffixes but is not
substituted into an old row (`projection.py:242-287,299-358`). Preparation then
indexes that row without later evidence (`preparation.py:243-260`). Thus old
domains, card validity, hand IDs, hand validity, and exact support are
unchanged under append.

This proof deliberately excludes a Grounded Repair declared available at or
before `r`, reset, rollback, and an alternate branch. Those cases require
validation/invalidation rather than append stability.

### 4.3 Eight-card frontier is the right bound

In five players the live hand size is four (`capacities.py:110-115`). For a
historical actor `a` and outer observer `o`, every nonsingleton born-card domain
lies in `H_a(r) union H_o(r)`:

- an `a`-owned card may retain `a`'s literal uncertainty;
- an `o`-owned card can be visible to `a` while retaining `o`'s uncertainty;
- a card in any third hand was visible and remembered as a singleton by `o` at
  deal/draw; and
- a departed card was publicly revealed.

Literal clues and Grounded Repairs only narrow. Hence the frontier is at most
`4+4=8`, or four when `a=o`. This is the corrected frontier, not a four-card
historical bound. The candidate checks the canonical topology before using the
width-eight route (`chronology_retained.py:646-689`).

### 4.4 Width-eight subset DP is exact

The imported `_frame_8` first removes invalid rows, rejects high bits on valid
rows, subtracts singleton copy consumption, compacts at most eight ambiguous
cards, and computes exact feasibility and supported identity edges with the
reviewed forward/reverse residual-capacity DP
(`frontier_dp.py:239-330`). The independent corrected component review passed
this seam for source-shaped invalid/full padding and current matcher
differentials.

For `CURRENT_ACTOR`, no applicable general Cardinality relation remains; the
only global physical condition is standard-copy capacity. The subset
assignment/copy-slot matching bijection therefore preserves precisely the
protected supported domains. An unsatisfiable but structurally valid frame
correctly yields zero masks and remains an exact semantic result; the candidate
does not incorrectly require satisfiability for cache validity.

### 4.5 At most five newly installed rows

Selected evaluation occurs before the accepted transition and the actor
rotates exactly once per accepted action. Starting from an empty generation,
observer `o` first acts within boundaries zero through four. Later visits are
exactly five boundaries apart. With every selected result and state adopted in
order, the contiguous cursor therefore lacks one to five rows.

`_fast_update` gathers five static roots, solves all five width-eight kernel
slots, installs only `roots <= target`, and advances the cursor by the installed
count (`chronology_retained.py:521-542`). This yields the same fixed-shape
`actor_candidate_identity_masks` as direct/protected chronology. The current
hand metadata and plan/solver state are rebuilt fresh
(`chronology_retained.py:504-518`).

The theorem does not apply after a skipped call, cache loss, repair suffix,
rollback, or midgame construction. The candidate correctly chooses a bounded
full route in those cases.

## 5. Invalidation and persistent-state review

### 5.1 Generation and rollback

A generation mismatch resets to an empty state. Boundary zero can then take
the ordinary one-root install. A reset paired with a nonzero target is marked
protocol-invalid; same-generation rollback also resets and is protocol-invalid
(`chronology_retained.py:373-420`). This is fail-closed for selected output and
source-correct for the rebuilt compilation.

The candidate does not implement an accepted rollback/restore protocol. A
workflow that wants rollback to remain a supported valid turn must restore an
archive/cache checkpoint atomically or define a new exact pairing operation;
the current choice is to reject the rollback result.

### 5.2 Grounded Repair

Grounded Repair admission writes cumulative valid/allowed/excluded rows from
its declared boundary `q` onward (`archive.py:726-882`). The candidate stores
all three exact arrays through its last observed boundary, finds the first
changed row, truncates every observer at that row, and marks affected observers
for lazy full work (`chronology_retained.py:315-334,389-396`). The current
observer reconstructs the complete missing suffix in the same call. Other
observers cannot serve a stale row: they were truncated globally and rebuild
on their next visit.

Comparing all three arrays is conservative when a syntactic repair change does
not alter a final domain, but it is exact. A rejected repair leaves the arrays
unchanged and needs no invalidation.

### 5.3 Birth facts and source changes

New `-1 -> q` births with `q > observed_boundary` are append-only and cannot
change an old frame. Other birth changes request global truncation. There is a
minor scope defect in `_birth_change_cutoff`: for an already born card moved
to an earlier birth, it chooses the old birth rather than `min(old,new)`
(`chronology_retained.py:337-351`). The current observer is still safe because
the exact row-source comparison detects changed `card_valid` at the true first
affected row; every other observer gets the same check before its next use.
Thus no stale compiler-produced row is served, but the claimed immediate
all-observer cutoff is false and stale rows live longer than documented.

Patch the cutoff to use the minimum nonnegative old/new birth boundary. Keep
the per-observer exact source comparison as the final safety net.

For the current observer, `_observer_source_change` compares every cached row's
complete direct inputs: all-card domains, hand IDs, hand validity, and card
validity (`chronology_retained.py:354-370`). A same-generation branch mutation
that changes the physical function input therefore truncates before lookup.
Another observer can retain a stale value in storage temporarily, but the same
comparison runs before that observer can consume it. This lazy behavior is
semantically safe and should be documented as such.

### 5.4 Blocking malformed-input counterexample

The README says malformed hand coordinates fail certificates and take an exact
adaptive reconstruction without serving invalid data. The source does not
fully implement that contract.

Construct a prepared row whose physical domains are canonical but whose hand
contains a duplicate born Stable Card, an out-of-range ID, an unborn-card
reference, or noncanonical invalid-slot geometry. `_source_certificates`
correctly makes the fast/full subset schedule ineligible
(`chronology_retained.py:186-208,545-598`). `_full_update` then selects
`_full_adaptive_update`.

The adaptive direct projection's `valid_input` covers the physical domain
solver, not hand range/uniqueness/membership. `_install_direct_rows` computes
and stores `row_input_valid=false`, but `_full_adaptive_update` returns:

```text
exact = all(~represented | projected.valid_input)
```

and never conjoins the failed source/hand certificate
(`chronology_retained.py:601-643`). `_finish_update` can consequently expose
`exact_output=true` for malformed prepared-hand geometry.

**Patch-ready fix:** make `_install_direct_rows` return the complete installed
source-valid predicate, or recompute it in `_full_adaptive_update`, and require:

```text
scheduled.exact = physical_exact
                  AND all(~represented | complete_source_certificate)
```

The direct gather should also clip both lower and upper card bounds before any
speculative indexing. Add persistent negative tests for duplicate, out-of-
range, unborn, and invalid-slot hand entries, requiring `exact_output=false`
and selected `valid_input=false`.

### 5.5 Trusted state versus cache authentication

The state is a JAX pytree and exact unchanged tree flatten/unflatten is a useful
serialization property. It is not a provenance or authentication proof.

`_canonical_state_valid` checks cursor range, row-prefix equality, mirrored
candidate equality, low identity bits, and limited padding
(`chronology_retained.py:232-262`). It does **not** check, among other things:

- `cached_through <= observed_boundary`;
- valid stored hand IDs are in range, unique, and reference `input_card_valid`;
- unfilled rows carry completely canonical padding;
- `row_input_valid`, `row_frontier_within_eight`, and
  `row_frontier_count` equal values recomputed from stored inputs; or
- a schema/specialization version, topology, or root-count coordinate.

More fundamentally, changing the same cached output in both
`candidate_masks` and `candidate_masks_mirror` passes the mirror check while
the stored source inputs remain unchanged. Contrary to the README's final
paragraph, an adversary need not replace “all source witnesses.” An unchecked
hash cannot repair this without weakening exactness.

There are two acceptable threat-model choices:

1. **Recommended internal-state contract:** declare the pytree opaque and
   trusted, accept only values returned by the exact compiler or an unchanged
   atomically paired archive/state round-trip, and treat external mutation as
   outside the semantic API. The mirror is a single-copy corruption sentinel,
   not authentication. Add explicit schema/profile fields and the minimum
   self-consistency checks below.
2. If untrusted restored state must be accepted, authenticate the serialized
   archive/cache envelope outside the semantic kernel with collision-resistant
   provenance, or recompute cached results. Do not claim exact adversarial
   detection from duplicated arrays or a finite unchecked hash.

Minimum patch-ready internal checks, without recomputing DP outputs, are:

```text
- exact schema/specialization version and five-player topology coordinate;
- -1 <= observed_boundary < R;
- -1 <= cached_through[o] <= observed_boundary for every observer;
- row_valid[o,r] iff r <= cached_through[o];
- valid stored hands have in-range, unique IDs and exact -1/false padding;
- every valid hand ID indexes stored card_valid;
- candidate masks are low-25-bit, zero on invalid slots, and equal mirrors;
- stored card_valid agrees with stored birth facts at every cached root;
- recomputed source-valid/frontier count/frontier<=8 equals stored evidence;
- every unfilled row is canonical zero/-1/false padding.
```

These scans are already in the same fixed `P*R*C` scale as current validation.
They do not authenticate a malicious replacement of both output copies; the
opaque-state contract must say that plainly.

The prototype also returns archive and retained state through separate values.
The benchmark adopts them in order, but no `scan` carry or wrapper state proves
atomic archive/cache serialization and reset in the intended runtime. That is
an integration requirement, not a counterexample to compiler-produced local
state.

## 6. MCVP and semantic-profile limitation

Both selected request constructors hard-code `mcvp_enabled=False`
(`selected_path_retained.py:126-174`). MCVP is a static, default-off but
supported convention profile: `HSMEvaluationRequest.mcvp_enabled` is a
non-pytree field (`projection.py:18-40`), and the MCVP writer emits distinct
Follow/Violation rows when enabled (`rules/clues/mcvp.py:22-62`). The protected
workflow scenario demonstrates an observable flip from `(True,False)` to
`(False,True)` for the same action.

The retained physical chronology payload appears independent of MCVP because
the literal writer does not read that option, while current convention plan
construction does. That plausible separation still needs an executable
contract.

Patch-ready requirements are:

1. Add a static `mcvp_enabled` argument to scalar and explicit-batch selected
   entry points, or expose two named fixed-profile entry points.
2. Pre-lower/compile both supported profiles before play; never trigger a
   data-dependent later recompile.
3. Prove and test that the same retained chronology state may cross a static
   profile switch, or include the semantic profile in state provenance and
   reset it. The former should hold only because cached data is strictly
   literal/physical.
4. Differentially compare retained and protected chronology plus final
   Follow/Violation with MCVP false and true, including the focused static MCVP
   scenario and five-player cases.
5. If lanes can use heterogeneous profiles, bucket them into precompiled
   homogeneous batches or implement one explicitly reviewed static batch
   representation.

Until this exists, the full wrapper models only the default-off subset of the
required H-Group contract.

## 7. Complexity and memory review

### 7.1 Ordinary and exceptional physical work

The source-level bounded work is stronger than a mere amortized claim.

For width eight, one exact subset kernel has three ternary scans, each with
`I*3^8 = 25*6,561 = 164,025` pair visits. Thus:

```text
ordinary scalar physical slots:  5 * 3 * 25 * 3^8 =  2,460,375
full subset physical slots:      73 * 3 * 25 * 3^8 = 35,921,475
```

These are topology-pair visits, not instructions or measured latency. Fast
execution always runs five physical kernel slots even if only one to four rows
are installed. Full subset execution always runs 73. In the explicit batch
path, every lane first runs the five-root ordinary batch; an exceptional lane
then runs the 73-root replacement, for 78 subset slots when the subset route is
eligible. Padding remains semantically inert but is not zero physical work.

`solved_root_count` reports installed rows, not executed kernel slots. The
README says this for speculative exceptional work, but the benchmark should
also report the fixed physical-slot count so the field cannot be read as an
invocation counter.

The adaptive route maps the full 73-coordinate array and executes valid direct
branches for every represented root, even when only a suffix is installed
(`chronology_retained.py:624-643`). Its `solved_root_count` likewise reports
installed rows rather than every represented direct solve.

### 7.2 History dependence

**PROVED BOUND:** ordinary chronological physical work no longer contains a
factor of `B`; full invalidation is capped by `R=73`. Exact state validation is
fixed `O(P*R*C + R*C)`, and literal plan construction retains its protected
fixed capacities. This removes the current `B+1` generic Knowledge-solve term
identified by `AUDIT` sections 7.3 and 8.2.

It does not remove:

- fixed 90-row Observer Replay Projection/preparation;
- accepted-history and Source-graph chronology;
- historical convention compilers and Early Game prefixes;
- Mistaken Action root passes and disabled-Source propagation;
- current semantic compilation and final classification.

The selected wrapper imports separate experimental replacements for some of
those terms. This review does not re-prove their complete semantic or capacity
certificates. Consequently the retained chronology bound alone does not rule
out a late-turn turn-level failure and cannot establish the hard gate.

### 7.3 Retained state bytes

The README's arithmetic is correct for the declared dtypes and shapes:

```text
RetainedChronologyState = 144,296 logical bytes/lane
                       = 140.914 KiB/lane
width 1,024            = 140.914 MiB logical retained payload
```

The test statically computes the same leaf-size total. This excludes the
current archive's audited 254,500 bytes/lane, raw authority state, plan,
semantic intermediates, compiler temporaries, alignment, device replication,
and input/output coexistence.

The complete literal plan was deliberately materialized as 8,208,713 bytes in
the plan decomposition. The selected batch source constructs it once per final
lane after exceptional replacement, but its logical lane batch is about
7.828 GiB at width 1,024 if materialized independently. XLA may fuse or remove
buffers; source cannot establish that. No integrated HLO or isolated process
peak exists for this candidate.

The state is therefore predictable but not yet demonstrated suitable for a
meaningful simultaneous-game width.

## 8. JAX and batch-control review

### 8.1 Static transformability

The retained state is a `flax.struct.dataclass` pytree of fixed-shape arrays.
Scalar and batch entry points have JIT wrappers; `shape` is static for the core
and the selected wrapper closes over one fixed five-player shape. The timed
candidate code contains array operations, `lax.cond`, `lax.map`, and `vmap`,
with no host callback, runtime Python loop, recursion, dynamic allocation, or
data-dependent shape.

This is a source-level JAX transformability pass. Each outer batch width is a
different static shape and must be compiled before gameplay.

### 8.2 Explicit batch routing

The explicit batch function avoids applying an outer `vmap` to the scalar
ordinary/full conditional:

1. prepare/certify all lanes with `vmap`;
2. run the fixed five-root ordinary batch for every lane;
3. compute one scalar `any(exceptional)`;
4. compact exceptional indexes into a fixed list;
5. use scalar `lax.map` iterations whose scalar `cond` runs full work only for
   active exceptional slots; and
6. scatter replacements only to exceptional lanes
   (`chronology_retained.py:742-819`).

Semantically this is exact. Lane-zero values used in padded replacement slots
are masked and cannot contaminate an ordinary lane. One exceptional lane does
not source-level execute 73-root work for every ordinary peer. It does add the
documented five-root speculative work for itself.

This is not yet a physical-scheduling proof. No optimized HLO verifies that
the backend retains the expected scalar conditional inside `lax.map`, and no
memory analysis measures ordinary/replacement state coexistence. The batch
function materializes large ordinary and replacement pytrees in its logical
dataflow.

### 8.3 Plan construction and production composition

At source level the plan is constructed exactly once per final lane:
exceptional schedule replacement occurs before the final `vmap(_finish_update)`,
and `_compilation` owns the sole literal-plan call
(`chronology_retained.py:504-518,787-819`). No full/ordinary branch constructs
a plan. This closes the obvious branch-duplication error in the proposed batch
control.

The selected batch then vmaps all accepted-history, Mistaken, current, and
classifier stages (`selected_path_retained.py:177-201`). It is a viable
batched research seam, but it is not the current production composition:
`AUDIT` section 12 places scalar selected evaluation inside an environment
`vmap`, nested scans, and `pmap`. Calling the scalar retained API under that
outer `vmap` could reintroduce batched conditional work. A future design must
lift the explicit batch operation to the correct seam or supply an equivalent
reviewed batching rule.

No persistent test embeds the state update in `lax.scan`, outer environment
`vmap`, or `pmap`; no batch wider than two is tested; and no heterogeneous
late-game batch or accelerator result exists. JAX compatibility is promising,
not production-composition evidence.

## 9. Static test review

The fifteen authored nodes cover meaningful narrow cases:

- 16 sequential seed-zero turns with exact compilation-tree comparison against
  both direct and protected chronology;
- boundary-zero generation reset;
- a skipped-call full catch-up;
- protocol-invalid midgame construction;
- one single-copy mirrored-cache mutation;
- one boundary-zero Grounded Repair detected at boundary six;
- one synthetic same-generation actor-domain change;
- pytree round-trip and exact logical byte count;
- one eager/JIT comparison;
- two-lane scalar/batch equality and one mixed repair lane;
- boundary-zero selected-wrapper parity with the nonretained prototype;
- five-player state geometry; and
- one boundary-three literal-writer census.

The code appears to assert exact pytree equality for chronological outputs, not
only hand masks. The author reports all fifteen nodes passed in one file. I did
not independently execute that report.

Important gaps are:

1. no every-turn run over any 72-action corpus game;
2. no use of all four maximum-history seeds;
3. no late/final-round protected chronology differential;
4. no play, failed-play/life-loss, score/firework, or terminal-reset corpus
   case—the max-history corpus has 40 clues, 32 discards, and zero plays per
   game;
5. no high-ambiguity/frontier-eight assertion across reachable frames;
6. no repair at late boundary, repair from a middle boundary, multiple repair,
   or repaired-card-after-zone-change case;
7. no rollback, earlier-birth mutation, skipped observer sequence, or restored
   paired checkpoint test;
8. no malformed prepared hand and no coordinated dual-mirror mutation;
9. no explicit adaptive fallback parity/fail-closed test;
10. no complete selected differential against canonical
    `evaluate_selected_action` beyond boundary zero;
11. no MCVP-enabled path;
12. no every-convention, priority interaction, or historical Mistaken mask
    parity;
13. no explicit-batch width 4/8/... test, late heterogeneous lanes, `scan`, or
    `pmap`; and
14. no runtime certificate test that forces a literal-writer premise failure.

Before semantic promotion, add targeted tests for the malformed adaptive bug
and state invariants first, then run protected chronological differentials on
selected nodes/captured rows rather than an aggregate protected H-Group suite.

## 10. Benchmark review

### 10.1 Is this genuinely the full selected path?

**Yes, for the current MCVP-off integrated research composition.** The timed
executable is `evaluate_selected_action_retained_batch_jit`, which includes:

- selected request construction and canonical observer preparation;
- retained-state validation/invalidation/update;
- literal plan and solver-state reconstruction;
- accepted-history compilation and first Source graph;
- dense Mistaken Action resolution;
- second Source preparation and current plan compilation;
- selected compaction, physical classification, and hierarchy reduction; and
- complete returned state and Follow/Violation synchronization.

The harness excludes only process/startup/lowering/compilation phases and
post-measurement archive advancement. Excluding authority/archive advancement
matches the semantic operation and the audited Timed Turn boundary; cache
maintenance is correctly inside the timed call. Repetitions use the exact same
pre-turn state, every output leaf is synchronized, and only one completed
output state is adopted before advancing. Whole-batch samples are stored
without dividing by batch size.

This does **not** make it a canonical or qualifying full path. It is hard-coded
MCVP-off, uses transitive prototype components with their own review gates, and
has no complete protected selected differential. “Complete” describes the
prototype call boundary, not proved HSM parity.

### 10.2 Blocking methodology gaps

No result file exists, so every performance field remains unmeasured. Before
running and retaining evidence, patch the harness as follows:

1. Report process startup/import/input-construction time. The current module
   imports JAX and dynamically loads the candidate before `main`, so startup is
   not measured.
2. Synchronize/measure host-to-device input transfer separately. Initial eager
   device work is not explicitly blocked before lowering/compilation.
3. Record the first post-compilation execution before warmups. It is currently
   consumed silently by the warmup loop.
4. Add `p99_seconds`; the current row has p50, p95, maximum, and variance only.
5. Measure and report output host-transfer time. `device_get` occurs but is not
   timed.
6. Report whole-batch throughput distributions and saturation. Do not divide a
   batch makespan and relabel it measured lane latency.
7. Record failures and actual timeout behavior separately from
   `deadline_exceedances`; counting samples above one second is not a timeout.
8. Measure isolated fresh-process peak RSS/process-tree memory and, where
   available, backend/device peak. XLA `memory_analysis` is buffer assignment,
   not observed peak.
9. Embed repository commit, dirty-tree snapshot, all transitive candidate and
   protected-source hashes, `uv.lock`, benchmark helper, and corpus hash.
10. Validate an exact expected complete output/checksum or differential for
    every benchmark coordinate. `all_valid_input` and flags do not prove
    Follow/Violation correctness.
11. Add first-call, warm, invalidation, repair, and transfer summaries across
    multiple fresh processes, not just one run.
12. Write raw JSON compactly or split it into linked files. With indentation,
    72 turn dictionaries and seven samples necessarily exceed the repository's
    1,000-physical-line rule.

Also make the physical-work counters honest: report five ordinary subset slots,
73 full slots, and the five-plus-73 exceptional route independently of
`solved_root_count`.

### 10.3 Workload coverage gaps

The authority-validated corpus is useful: four seeds each contain exactly 72
accepted legal actions, target boundaries zero through 71, and terminal count
72. It is not an adversarial semantic corpus. Each game is 40 clues plus 32
discards, score zero, three lives, and no plays. It cannot cover failed plays,
firework progress, many play-response/connection interactions, or all
convention families.

The harness examples run only seed zero. Qualification needs all four current
seeds plus additional play-heavy/high-ambiguity/adversarial legal games,
late/final-round states, the q=0 boundary-71 repair, middle-boundary repairs,
skips/restores/malformed fail-closed cases, repeated identical coordinates,
and heterogeneous batches. Sweep batch widths `1,2,4,8,...` until measured
saturation and declare a meaningful width. Record whole-batch latency,
throughput, memory, compilation, and failures for every width.

The repair command correctly inserts repair evaluation after ordinary
evaluation at boundary 71 and before archive advancement. It should also assert
that exactly the requested lanes are exceptional and verify complete output
parity. The current `repair_lanes` workload is the only heterogeneous dimension;
ordinary lanes otherwise duplicate one game and action.

## 11. Patch and promotion checklist

Before this candidate can become `VIABLE` as retained chronology:

1. Conjoin complete source/hand validation into adaptive `exact_output` and add
   the four malformed-hand negative tests.
2. Correct the earlier-birth cutoff and clarify lazy per-observer branch
   invalidation.
3. Choose/document the opaque trusted-state threat model; remove authentication
   and collision-free overclaims.
4. Add schema/topology/version fields and the minimum canonical-state checks in
   section 5.5.
5. Define and test atomic archive/cache carry, reset, checkpoint, and restore
   behavior under `lax.scan`.
6. Make the selected API MCVP-parametric at static compile time and test both
   profiles.
7. Extend protected chronology differentials to every selected boundary of
   multiple full games, repairs, all observers, frontier maxima, and late rows.
8. Compare complete Follow/Violation against the canonical selected operation
   on capacity-supported cases across convention families and priority
   interactions.
9. Inspect optimized HLO for ordinary and exceptional batch routing and retain
   executable memory analysis.
10. Repair the benchmark contract, run scalar/full-repair/heterogeneous batch
    sweeps in fresh processes, and retain compact raw samples.

Even after those items, promotion to `FINALIST` requires independent approval
of every transitive accepted-history, Mistaken, current, and final-classifier
component. `QUALIFYING` additionally requires every measured warmed complete
turn—including late/adversarial/full-invalidation cases—to remain below one
second, the preferred safety margin, parameterized hard-cap analysis, and
parallel JAX evidence.

## 12. Final disposition

The design idea is retained. It is a genuine structural optimization: ordinary
chronological copy solving becomes fixed five-root exact work instead of
re-solving `B+1` generic frames, while Grounded Repair has a fixed 73-root
ceiling. The privacy boundary, historical actor/outer-observer union, exact deck
copies, and supported-domain output are preserved under the reviewed premises.

The frozen artifact is not yet a safe executable contract or performance
candidate. Fix the malformed adaptive label, make the cache explicitly opaque
and versioned, support static MCVP, close the test/benchmark gaps, and then seek
independent re-review. Until then its correct funnel status is **CONCEPTUAL**.
