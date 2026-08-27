# Independent rereview: retained direct chronology candidate

Date: 2026-08-26

Reviewer: `/root/final_streaming_rereview`, independent of the candidate author

Review target: `prototypes/hsm-realtime/candidates/chronology-retained/**`

Execution boundary: read-only static inspection. I did not run Python, pytest,
JAX, lowering, compilation, or any benchmark. Candidate and protected files
were not edited. The only written file is this rereview.

## 1. Result first

**Overall candidate verdict: REVISE; retain `CONCEPTUAL`.**

The revised candidate closes the prior review's central semantic defects. On
the narrow supported profile, its retained chronology theorem passes source
review:

- a fixed outer observer's old literal `CURRENT_ACTOR` input is stable across
  an ordinary archive append;
- the five-player historical physical frontier is at most the union of two
  four-card hands, hence at most eight cards;
- the imported width-eight residual-copy DP is exact for that row family;
- a boundary-zero, every-turn, round-robin carry has at most five missing roots
  when an observer returns;
- repair, birth, generation, rollback, and current-observer source changes
  conservatively invalidate every row that can have changed; and
- malformed topology/source/frontier evidence can no longer enter an adaptive
  branch and emerge labelled exact.

The cache retains only literal physical supported domains. It does **not**
retain the append-unstable accepted Action Licenses, Decisions, Guards,
Formulas, Source graphs, Mistaken state, or final classifier. Those stages and
their fit certificates are rebuilt on each selected call. That is the correct
response to the current canonical-license and accepted-incremental reviews.

This is not yet an integrable or measured candidate. The principal blockers
are evidentiary and lifecycle-related:

1. The authored default benchmark runs the expensive protected selected
   operation at every coordinate inside the same one-hour worker. The canonical
   audit observed 10.923 seconds for Turn 0 and no Turn 1 completion before its
   300-second command ceiling. The benchmark writes its payload only after the
   full sweep, so a timeout loses all partial candidate measurements and parity
   rows. This harness is not ready for the advertised 72-coordinate run.
2. Full selected Follow/Violation parity remains unestablished. The revised
   authored tests are reported green, but the selected differential is still
   very narrow and this rereview did not execute it. There is no retained raw
   benchmark result.
3. Source-level batch compaction is sound, but optimized conditional behavior,
   nested production composition, and peak memory remain uninspected. The
   complete plan alone is about 7.828 GiB logically at width 1,024 before the
   archive, retained state, physical-DP temporaries, and other semantic state.
4. `RetainedSelectedCarry` atomically pairs replay archive and retained state
   for a nonterminal evaluate-and-advance step, but it is not yet the workflow
   owner for authority state, terminal generation reset, Grounded Repair,
   checkpoint admission, or restore. The public pytree is trusted internal
   state, not enforceably opaque or authenticated state.

### Required axis verdicts

| Axis | Verdict | Disposition |
| --- | --- | --- |
| Retained chronology semantic core | **PASS, conditional** | Exact for authority-legal, five-player, four-card, compiler-produced paired state under the frozen literal-writer/projection/frontier premises. |
| Invalidation | **PASS, conditional** | Repair, birth, generation/rollback, and exact current-observer source comparison cover every retained input; other observers are checked before consumption. |
| No-adaptive and fail-closed gate | **PASS** | Width eight is unconditional; failed topology/source/frontier evidence makes `exact_output=false`, and selected validity also conjoins protocol and downstream fit. |
| Source/Decision/Guard/Formula route | **PASS by static composition** | The plan, both Source stages, Mistaken state, current action, compaction, all-false certificate, and final fold are fresh; no append-stability is claimed for them. |
| MCVP | **PASS by source; runtime unverified** | It is a static argument and the retained literal payload is profile-independent; both profile-specific semantic plans are rebuilt. |
| Opaque state contract | **PASS only as trusted internal state; REVISE for integration** | Self-checks are strong accidental-corruption checks, not authentication, and construction/`.replace` remain public mechanically. |
| Atomic carry | **PASS for nonterminal replay/state adoption; REVISE for workflow lifecycle** | Invalid evaluation preserves the pair, but authority/terminal/reset/repair/restore ownership is absent. |
| JAX scalar | **PASS by static inspection only** | Fixed shapes, array control flow, and static profile/shape arguments are present; no lowering or execution evidence was produced here. |
| Explicit batch semantics | **PASS by static inspection** | Every lane gets the five-root speculative route and only compacted exceptional lanes enter scalar full replacement. |
| Batch scheduling and memory evidence | **REVISE** | Optimized HLO, nested `vmap`/scan/`pmap`, realistic widths, and observed peak memory are absent. |
| 144,304-byte retained-state formula | **PASS** | The arithmetic and dtypes are exact logical payload accounting, not peak memory. |
| Narrow complexity claims | **PASS** | Five and 73 width-eight roots give the stated pair-visit counts; this is not an end-to-end latency bound. |
| Benchmark methodology | **REVISE** | Candidate timing mechanics are substantially improved, but the live protected oracle and end-only persistence make the proposed default sweep impractical and lossy. |
| Performance evidence | **REJECT / NOT ESTABLISHED** | No result exists; no hard-gate, throughput, saturation, HLO, or peak-memory conclusion is available. |
| Integration readiness | **REJECT at this snapshot** | Keep isolated and `CONCEPTUAL` until lifecycle, full parity, batch memory, and measured performance gates close. |

Nothing here supports `VIABLE`, `FINALIST`, `QUALIFYING`, production-suitable,
or universal sub-second language.

## 2. Frozen snapshot and review fixed point

The candidate is untracked, so there is no meaningful commit/merge-base diff.
For the code-review workflow I used the six author-supplied digests as the
fixed point and reviewed both repository standards and specification against
that exact tree. All six SHA-256 values reproduce exactly:

| File | SHA-256 |
| --- | --- |
| `README.md` | `e0262056ba53b1bfde7b66e69cb8619dc4b5e6c8eab4890a92fb60c0bec1ae6b` |
| `benchmark.py` | `16ce947096aa0ba716251cd7855f8f0b6caf3a990f0aa431d05685eba8904196` |
| `chronology_retained.py` | `517b7a67c8ad00f00cb1736d7164e831a13686c81e6379bdb037a6dc5c293d84` |
| `run_benchmark.py` | `ff63a5151c6ca41ed2ca0d9271b63aea5c5449a255743a63b2cc2f6a2a341db8` |
| `selected_path_retained.py` | `7409455d0b94c924707cee6fb0ef47b48d216ae406faa6557eaa11e46b4c4ae5` |
| `test_chronology_retained.py` | `64f6d1682b4f11ef3d31650a7ca202b678e7ce8288fcabaa96117112d2464b02` |

The executable is transitive rather than frozen by those six values alone.
Decisive current inputs reproduced as:

| Input | SHA-256 |
| --- | --- |
| `chronology-direct/chronology_direct.py` | `11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c` |
| `frontier-subset-dp/frontier_dp.py` | `5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4` |
| `integrated-dense-engine/selected_path.py` | `ee9901136ef54142f8aa1120c909e5579c2841dcbdab82b0c042865ea8d3ceff` |
| `integrated-dense-engine/accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| protected `replay/archive.py` | `baa55f9a7a9b662e2113423c0e0b75316345a26398b1641e3685374ff31fc8c4` |
| protected `replay/projection.py` | `b44d3094dc08de30ffc96fae8dc7dffa7b91a8ff68c48e47f36878cdf379cf06` |
| protected `replay/preparation.py` | `d8631b64e4098dcd760a8737990cddb1f3a540a6daacb21b7e163e33d3ff7421` |
| protected `history/interpretation.py` | `61d522787f32fe0e4325b7e515c63e0924485ea398f0dab1b033b64e2fc483d4` |
| protected `solver/plan_compilation.py` | `67db60c0f50fe6f4bb606bc05d69f9857e1a0bacda371e030a7a240938014568` |
| canonical `AUDIT` | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |

Any change to these literal writers, projection rules, copy solver, or
transitive selected components invalidates the source-scoped pass.

### Repository standards

- Root `AGENTS.md`, `CONTEXT.md`, ADR-0024, and `AUDIT` sections 6--12 were
  applied. The explicit instruction not to execute tests/JAX superseded the
  ordinary test workflow.
- All six candidate text/source files are below 1,000 physical lines. Static
  definition-span inspection found no candidate callable over 100 physical
  lines; `benchmark._run` is exactly 100 lines through its return.
- Python callables use docstrings and the non-obvious invalidation/control flow
  is commented.
- The README is internally stale: lines 3--5 say the remediation tests have not
  run, while lines 187--197 report the final 26-node run as green. Patch the
  status paragraph to distinguish author-run tests, independent execution, and
  unrun benchmarks.
- The frozen directory contains
  `__pycache__/chronology_retained.cpython-311.pyc`. It is not reviewable source
  or durable evidence and should be removed before packaging. I did not remove
  it because the candidate was frozen read-only.

## 3. Authorities and semantic seam

The normative selected operation remains ADR-0024's one H-Group engine and
exact Follow/Violation result. `AUDIT` sections 6--9 own call order and nested
work; section 10 owns capacity/memory; section 11 says the current plan and
semantic state are rebuilt; section 12 owns the distinction between the
five-player profiler and production's batched/nested composition.

I also read the current `frontier-cardinality-lemma.md`,
`canonical-license-ir-stability-review.md`, and
`accepted-incremental-state-review.md`, plus the prior independent
`chronology-retained-review.md`, `chronology-direct-proof-review.md`,
`frontier-cardinality-proof-review.md`, and
`frontier-subset-dp-prototype-review.md`. Their verdicts were treated as
review evidence and cross-checked against current owners, not inherited as
automatic approval.

I rechecked the decisive writer/dataflow owners directly:

- archive append, draw/reveal memory, and repair admission:
  `replay/archive.py:335-882`;
- privacy projection and fixed-boundary observer domains:
  `replay/projection.py:132-181,228-358`;
- historical actor preparation:
  `replay/preparation.py:196-378`;
- literal restrictions and copy Cardinalities:
  `solver/plan_compilation.py:76-267`;
- accepted-root chronology:
  `history/interpretation.py:118-314`;
- exact direct literal component and residual-copy DP:
  `chronology-direct/chronology_direct.py` and
  `frontier-subset-dp/frontier_dp.py`; and
- the fresh accepted/Source/Mistaken/current/classifier route imported through
  `integrated-dense-engine/selected_path.py`.

The frontier lemma and its two independent reviews justify only the current
source-shaped physical rows. The canonical-license review rejects broad
append-stability for resolved accepted rows, especially historical
Play/Discard rows that read current fireworks or current literal-gotten state.
The accepted-incremental review rejects retaining the complete accepted/Source
pipeline. The candidate correctly does not cache either family.

The retained semantic payload at `(outer observer o, root r)` is only the
supported identity mask for each valid hand slot of the historical actor.
`_compilation` freshly constructs the literal plan and solver state
(`chronology_retained.py:624-638`). `_compile_selected_plan` then freshly runs
accepted history, the first Source graph, dense Mistaken resolution, final
disabled-Source preparation, current compilation, compact plan preparation,
and final fold (`selected_path_retained.py:80-137`).

## 4. Semantic rereview

### 4.1 Literal writer, physical base, and copy exactness — PASS

For literal `CURRENT_ACTOR` Knowledge at root `r`, the protected writer emits
born-card identity restrictions from the prepared historical actor domains and
standard-deck singleton copy upper bounds. It emits no relation-bearing
Decision/Guard/Source dependency that can further narrow the supported hand
domains. The protected chronology discards frame satisfiability and consumes
identity-level support, which is exactly what the direct component and
`_frame_8` return.

The retained core reconstructs `card_valid` from Stable Card births, gathers
the canonical actor domains and hand IDs, canonicalizes invalid rows, solves
residual standard-copy feasibility, and gathers support back to hand slots
(`chronology_retained.py:183-247`). It does not assume cards are independent.

This pass is snapshot-bound. `test_literal_writer_premise_is_still_exact` is a
useful authored tripwire, not a proof that future writers remain equivalent.

### 4.2 Frontier `<=8` — PASS under the five-player source premises

For historical actor `a` and fixed outer observer `o`, any ambiguous born card
is in `H_a(r) union H_o(r)`. A card in a third hand was visible and remembered
as a singleton; a departed card was publicly revealed; clues/repairs only
narrow. Five-player live hands have four cards, so the union has at most eight.
When `a=o`, the bound is at most four.

The candidate counts nonsingleton valid rows, validates low identity bits and
hand geometry, and requires `frontier<=8` for every installed row
(`chronology_retained.py:202-247`). Non-five-player topology is routed to the
full static solver but remains inexact (`chronology_retained.py:704-743`). A
two- or three-player ten-card union is therefore not silently accepted.

### 4.3 Ordinary append and the five-root schedule — PASS, narrowly

Fix outer observer `o` and old root `r`. An ordinary transition writes only the
new transition and checkpoint. It does not rewrite the old checkpoint, old
Stable Card birth, old hand geometry, or old observer-relative domain.
Projection uses outer-observer evidence at row `r`, not the later target row.
Thus the complete direct input and exact support at old `r` are unchanged.

Starting at boundary zero, evaluating and adopting every pre-transition
selected call, actors rotate round-robin. Initial fills contain at most five
roots; every later return of `o` is exactly five boundaries after the prior
one. `_fast_update` therefore needs five static slots and installs at most five
rows (`chronology_retained.py:641-661`).

The qualification matters:

- skipping enough calls can make the backlog greater than five, in which case
  `_base_force_full` correctly selects the 73-slot full suffix;
- any repair/source/birth invalidation can require more than five rows and is
  full work; and
- the five bound is not a theorem for an arbitrary unpaired cache, actor skip,
  rollback, branch, or externally fabricated state.

### 4.4 Repair, birth, generation, and source invalidation — PASS for trusted state

**Grounded Repair.** The candidate compares valid, allowed, and excluded rows
through `min(old_observed,target)`, finds the earliest change, and truncates all
affected observer suffixes (`chronology_retained.py:435-454,493-516`). The
current observer is rebuilt in the same call. Other observers retain a
`requires_full_rebuild` marker and truncated cursor; they are checked/rebuilt
before their next consumption. Refreshing the global repair snapshot cannot
make those stored suffixes consumable again.

**Birth.** A change from `-1` to a birth strictly after the old observed
boundary is an ordinary new Stable Card and cannot affect old rows. Every other
birth change invalidates all observers from the minimum nonnegative old/new
birth (`chronology_retained.py:457-471`). This repairs the prior stale-birth
cutoff defect.

**Same-generation source change.** Before consuming the current observer's
rows, the compiler exactly compares stored domains, hand IDs, hand validity,
and card validity and truncates from the first mismatch
(`chronology_retained.py:474-490,517-526`). Other observers are checked lazily
when selected; stale storage is never returned for the active observer.

**Generation/rollback/protocol.** Malformed state, generation mismatch, or
rollback resets computation to empty. A generation change is protocol-valid
only at target zero; rollback and unpaired midgame initialization can compute
exact fresh rows but cannot produce an adoptable selected result
(`chronology_retained.py:493-540`; `selected_path_retained.py:140-181`).

### 4.5 State validation and fail-closed behavior — PASS internally; REVISE at trust boundary

The revised validator checks schema/specialization/topology/root coordinates,
cursor ranges, `cached_through<=observed`, exact row prefixes, birth facts,
low-bit payloads, hand range/uniqueness/birth/prefix/padding, candidate-to-source
containment, mirrored output, recomputed source/frontier evidence, repair
padding, and canonical empty rows (`chronology_retained.py:250-382`). This
closes the concrete self-consistency gaps from the prior review.

There is no adaptive solver in the executable. `_solve_subset_batch` always
calls `_frame_8`; source/topology/frontier failure makes the full route inexact;
`used_adaptive_fallback` is a literal false (`chronology_retained.py:229-247,
730-770`). Selected validity additionally conjoins protocol and every downstream
semantic/capacity gate. That is fail-closed for the supported selected API.

It is not authentication. The authored negative example changes both
`candidate_masks` copies at one coordinate and `_canonical_state_valid` still
returns true (`test_chronology_retained.py:319-331`). The README now admits
this. A `flax.struct.dataclass` constructor and `.replace` are also mechanically
public, so “opaque” is a contract, not enforcement.

Patch before exposing restore across a trust boundary: keep the type and
constructor engine-private, accept only unchanged workflow-owned carry values,
and authenticate the complete archive/state checkpoint envelope or recompute.
Do not add an unchecked in-kernel hash and call it exact provenance.

### 4.6 Source routing and downstream fit — PASS by static composition

The candidate does not use retained rows as a license to retain semantic IR.
The current selected route:

1. installs clue Sources and compiles the first graph with the empty disabled
   mask in `accepted_history.py:115-169`;
2. emits every active accepted root with activation-normalized
   `accepted_complete_fit`;
3. resolves Mistaken Action and obtains the final disabled-Source mask;
4. passes that mask into `prepare_current_action` and `_prepare_action_plan`;
5. conjoins chronology exactness, dense capacity/validity,
   `accepted_complete_fit`, `current_complete_fit`, compact fit, and the
   all-false plan certificate; and
6. gives the conjunction to the final dense fold
   (`selected_path_retained.py:83-137`).

Thus Decision, Guard, Formula, Source, capacity, and all-false failures cannot
be promoted to a valid selected result. All nine classifiers and their
Follow/Violation hierarchy remain in the fresh transitive classifier rather
than in retained state.

This is a source-composition pass, not a new proof of every transitive
prototype. Full protected Follow/Violation differentials remain required.

### 4.7 MCVP — PASS by source; evidence incomplete

`mcvp_enabled` is static on scalar, explicit-batch, and carry JIT entrypoints
(`selected_path_retained.py:150-266`). It is placed in every selected request,
so accepted and current MCVP writers rebuild under the selected profile. The
retained state contains only literal physical support and does not read MCVP,
so reusing it across separately compiled static profiles is sound.

The authored test compares off/on protected output only at boundary zero. It
does not cover an MCVP-triggering maximum-history clue, accepted-root Source
interaction, or convention-family priority. Promotion still needs those
differentials.

### 4.8 Atomic carry — PASS for its stated value transition; REVISE for lifecycle

`evaluate_and_advance_selected_carry` computes selected output and a pure replay
advance, then uses scalar `lax.cond(result.valid_input)` to adopt both updated
archive and returned retained state or neither (`selected_path_retained.py:
228-253`). This is an exact nonterminal replay/cache atomicity seam. The authored
three-action scan and invalid-state non-adoption tests target the right failure
mode.

The carry does not own raw authority state, terminal reset, new-generation lane
creation, repair admission, or a checkpoint/restore policy. It also returns the
candidate state inside `result` even when the carry rejects it; an integration
must adopt only `next_carry`. Before production use, define one workflow-owned
carry/API that:

- accepts only authority-legal actions;
- advances authority and replay consistently;
- replaces lane and retained state together on terminal generation reset;
- applies Grounded Repair and retained invalidation as one admitted operation;
- checkpoints/restores the complete pair; and
- tests terminal, reset, repaired, restored, invalid-capacity, and scan paths.

### 4.9 Padding/capacity edge — PASS for selected boundaries 0..71; patch before widening

State padding validation is exact and the full suffix uses unique roots
`0..72`. There is, however, a latent generic-core edge in `_store_rows`: fast
roots outside `0..72` are clipped to 72 and installed with repeated-index
`.set` (`chronology_retained.py:543-595`). If root 72 itself is selected while
later padded fast slots are clipped to the same index, the selected update and
inactive old-value updates collide; repeated scatter-set winner order is not a
semantic contract.

The authority-legal selected corpus ends at selected boundary 71, and the
strict five-turn cursor schedule reaches root 72 without a short padded
backlog, so this is not a counterexample to the supported selected theorem. It
does make the exposed chronology core unsafe for a widened terminal/root-72 or
arbitrary-observer protocol.

Patch-ready fix: update rows under a five-step `lax.fori_loop`/`lax.scan` with
an `if selected[i]` scalar guard, or scatter into unique dummy rows and discard
them. Never map inactive padding onto a live row with `.set`. Add a root-72,
one-row-backlog core regression before widening the API.

## 5. JAX scalar and batch control

### 5.1 Scalar — PASS by static inspection only

The state is a fixed-shape JAX pytree. The scalar core uses array operations and
scalar `lax.cond`; shape is static. The selected wrappers close over the
five-player shape and make MCVP static. There is no runtime Python recursion,
host callback, or data-dependent allocation in the candidate operation.

This establishes source transformability, not successful lowering, absence of
recompilation, optimized branch placement, device support, or latency. Authored
eager/JIT results were not independently reproduced.

### 5.2 Explicit batch semantic control — PASS

The explicit batch route avoids directly vmapping the scalar full/ordinary
conditional:

1. `vmap` preparation/certification;
2. five-root ordinary `vmap` for every lane;
3. one scalar `any(exceptional)`;
4. fixed-size `nonzero` compaction;
5. scalar `lax.map`, with full work only in active exceptional iterations;
6. masked scatter back to selected lanes; and
7. one final `vmap` that constructs each lane's large plan after replacement
   (`chronology_retained.py:794-871`).

Padded replacement slots read lane zero but remain inactive and cannot replace
an ordinary lane. One exceptional lane source-level executes five speculative
roots plus its 73-root replacement; ordinary peers execute five, not 73.

### 5.3 Physical scheduling and memory — REVISE

No optimized HLO establishes that the backend preserves the intended scalar
conditional inside `lax.map`, nor has the explicit batch API been placed at the
production environment-`vmap`/nested-scan/`pmap` seam from `AUDIT` section 12.
Calling the scalar entrypoint under an outer `vmap` remains unsafe as a
performance assumption.

The imported width-eight solver scans a length-6,561 disjoint-pair topology per
identity and holds forward/reverse subset tables. There is no batch/root
chunking in this candidate: ordinary work vmaps five frame solves per lane, so
temporary pressure is at least linear in `5*batch_size` and is compiler-fusion
dependent. The batch true branch also has ordinary and replacement state
pytrees in its logical dataflow.

Most importantly, the complete call-local plan was previously measured at
8,208,713 logical bytes per lane. At 1,024 lanes that alone is about 7.828 GiB.
The retained state adds 140.922 MiB, before archive/authority state,
accepted/Source/Mistaken/current intermediates, DP temporaries, alignment, and
replication. A width-1,024 compile/run is therefore a memory risk, not a
reasonable default assumption.

Patch/evidence required: lower the explicit batch operation at widths chosen by
measured saturation; inspect optimized HLO for ordinary and mixed exceptional
routes; retain executable buffer analysis and isolated process/device peak;
then test composition under the actual outer batch/scan/device seam. If memory
is excessive, chunk lanes and/or the five root solves at a static reviewed
width before rebuilding semantic plans.

## 6. Logical memory and complexity

### 6.1 Retained state — PASS

The README's dtype arithmetic is exact:

```text
schema/specialization/topology/root                       8
generation + observed                                    6
five cursors + five flags                                15
row validity                                            365
candidate masks + mirror                             14,600
input domains                                        73,000
hand IDs + hand validity                              3,650
card validity                                        18,250
input/frontier booleans                                 730
frontier int16                                           730
birth int16                                              100
repair validity                                        3,650
repair allowed/excluded                               29,200
                                                     -------
                                                     144,304 bytes/lane
```

That is 140.921875 KiB/lane and 140.921875 MiB for 1,024 lanes. It excludes
alignment, aliases, temporaries, archive/authority state, and device
replication, so it must remain labelled logical payload rather than peak.

### 6.2 Work — PASS for chronology only

For width eight, forward reachability, reverse reachability, and support each
visit `25*3^8 = 164,025` disjoint topology pairs. Therefore:

```text
one root:       3 * 25 * 3^8 =    492,075 pair visits
ordinary five: 5 * 3 * 25 * 3^8 =  2,460,375 pair visits/lane
full 73:      73 * 3 * 25 * 3^8 = 35,921,475 pair visits/lane
```

There is additional fixed `25*2^8` choice/preprocessing and 50-card work.
Ordinary chronology is `5*O(I*3^8)`, independent of history length; a full
invalidation is `73*O(I*3^8)`; state validation is fixed
`O(P*R*C + R*C)`. At batch width `W`, pair work still scales linearly with
`W`. None of these counts bounds fresh plan, accepted-history, Source,
Mistaken, current, Formula, or final-classifier work.

## 7. Authored tests and remaining semantic evidence

The README reports one approved complete-file run with 26 passing nodes and
291.589 seconds accumulated wait. I did not execute or independently validate
that report. Authored assertions are useful falsification attempts, not review
authority.

The revised file now covers the prior malformed-hand bug, unsupported topology
and frontier, strong state invariants, the deliberate dual-mask forgery,
repair/birth/source invalidation, static MCVP at boundary zero, scalar/batch
parity at width two, a three-action scan, invalid non-adoption, state bytes, and
a literal-writer tripwire.

Material gaps remain:

- chronology differentials cover only 16 sequential seed-zero turns;
- complete selected parity is not established for every boundary of a full
  game, and no retained benchmark result supplies it;
- the maximum-history corpus has clues/discards but no plays or failed plays;
- no suite spans every convention family, MCVP-triggering history, priority
  interaction, late/multiple repair, or reachable frontier maximum;
- there is no terminal/reset/repair/restore atomic workflow test; and
- batch tests stop at width two and do not cover the production nested seam.

Run only targeted, approved H-Group/prototype scopes after the benchmark/oracle
design is repaired; do not infer parity from the authored tests alone.

## 8. Benchmark rereview

### 8.1 What is good

The revised harness times the complete explicit-batch retained selected
operation, including cache validation/update, while excluding archive advance
and repair admission. It synchronizes every output leaf, reuses the same
pre-turn state for first/warm/repetition measurements, adopts one completed
state only afterward, and never divides whole-batch makespan and calls it lane
latency (`benchmark.py:216-303,394-480`).

It records startup/import, input construction, transfer, lowering, compilation,
first execution, warm samples, p50/p95/p99/max/mean/variance, throughput,
output transfer, XLA memory analysis, RSS/device statistics, failures, static
profile, and broad source provenance. It compares candidate Follow/Violation
and the candidate valid gate with the protected selected operation at every
ordinary/repair coordinate. Physical five/73 root slots are separated from
installed rows. The launcher uses a fresh process and a real whole-worker
timeout (`run_benchmark.py:87-161`). These close most prior methodology gaps.

### 8.2 Blocking protected-oracle expense — REVISE

`_canonical_executable` compiles `jax.jit(vmap(evaluate_selected_action))`
(`benchmark.py:232-245`). `_coordinate` then executes that protected operation
once at every ordinary and repair coordinate after candidate measurement
(`benchmark.py:394-430`). The protected time is excluded from candidate sample
latency, but it is **not** excluded from the launcher's one-hour wall-clock
budget.

The canonical audit's only completed five-player HSM selected turn took 10.923
seconds at boundary zero. Turn 1 started but had no completion before the
command exceeded 300 seconds. That does not prove a numerical Turn 1 latency,
but it does prove that a 72-coordinate live-oracle sweep cannot be declared
runnable from present evidence. The one-hour default is especially implausible
once candidate first/warm/repeated calls, transfers, compilation, and repairs
are added.

The failure mode loses evidence. The worker accumulates rows in memory and
writes once after `_run` returns (`benchmark.py:637-642,673-790`). If the
launcher kills it, `run_benchmark.py` writes only launcher timeout metadata;
completed candidate samples and parity rows are gone (`run_benchmark.py:
107-128`). There is no per-coordinate oracle timeout.

Patch-ready design:

1. Separate candidate performance and protected parity into independently
   supervised fresh-process modes. The candidate timing process must never wait
   on the live oracle.
2. Persist compact JSONL/checkpoint evidence atomically after each coordinate,
   with a final manifest/hash; retain partial success and the exact first
   missing coordinate on timeout.
3. Generate protected expected `(follows,violates)` per coordinate in its own
   process and timeout envelope, or consume previously reviewed frozen oracle
   artifacts keyed by full archive/action/profile/source provenance.
4. Mark full parity false/incomplete until every expected coordinate has a
   completed oracle result. Never treat timeout as a semantic mismatch or
   silently skip it.
5. Run scalar candidate timings first, then separately supervised width/profile
   sweeps selected by memory/saturation evidence.

There is also a smaller phase-label issue: `_build_host_inputs` constructs JAX
arrays, synchronizes them, and transfers them back to host
(`benchmark.py:135-151`), after which `_run` measures another host-to-device
transfer (`benchmark.py:678-685`). `input_construction_seconds` therefore
includes device execution and D2H, not pure host construction. Build NumPy host
inputs without dispatch or report the device-construction/D2H phases explicitly.

### 8.3 Performance evidence — REJECT

No `results/**` artifact exists in the frozen candidate, and the README says no
benchmark ran. Consequently there is no retained latency distribution,
throughput/saturation curve, exceptional-repair measurement, optimized-HLO
inspection, executable memory record, observed peak, MCVP profile comparison,
or hard-sub-second result.

The benchmark corpus is also not a semantic qualification set: seed zero has
clues/discards and no plays, failed plays, fireworks transitions, complete
convention-family coverage, or all priority interactions. Even a successful
run would be diagnostic rather than qualifying evidence.

## 9. Patch-ready promotion gates

Before this candidate can become `VIABLE`:

1. **Repair benchmark supervision first.** Decouple candidate timing from the
   protected oracle, preserve per-coordinate partial artifacts, and give every
   oracle coordinate its own timeout/provenance.
2. **Complete semantic differentials.** Cover every supported selected boundary
   across multiple authority-valid histories, MCVP off/on, plays/failed plays,
   all classifier families/priorities, late and multiple repairs, and reachable
   frontier maxima. Compare complete Follow/Violation and validity against the
   protected operation.
3. **Own the lifecycle.** Integrate archive, authority, retained state,
   terminal reset, generation replacement, repair, checkpoint, and restore in
   one reviewed carry protocol. Hide or authenticate state at any external
   restore boundary.
4. **Prove batch placement and memory.** Inspect optimized HLO for ordinary and
   heterogeneous exceptional batches, compose at the actual outer batching
   seam, measure fresh-process/device peak, and statically chunk lanes/roots if
   needed.
5. **Harden the capacity edge.** Remove repeated-index fast padding scatter and
   add the root-72 short-backlog core regression before broadening the API.
6. **Retain measured evidence.** Run isolated scalar, q=0 full-repair, MCVP,
   and meaningful width/saturation coordinates with compact source-hashed raw
   results. Apply the hard gate to every warmed complete turn.
7. **Clean the freeze.** Reconcile the README's test-status contradiction and
   remove generated bytecode before the next immutable snapshot.

## 10. Final disposition

The retained chronology idea survives rereview. It is a real exact structural
optimization on the current literal physical seam: ordinary paired work is
five fixed width-eight solves, not a history-length replay of generic physical
matching, while the worst invalidation remains a fixed 73-root rebuild. The
candidate also correctly refuses to cache semantic structures whose append
stability has been disproved.

The frozen revision is nevertheless not ready to integrate or promote. Its
semantic pass is conditional on trusted paired state and frozen transitive
writers; its complete parity remains under-tested; its batch memory and
physical control are unmeasured; and its default live-oracle benchmark can
consume the supervision budget while discarding partial candidate evidence.
Keep the status **CONCEPTUAL** and verdict **REVISE** until the patch-ready gates
above are closed and independently reviewed.
