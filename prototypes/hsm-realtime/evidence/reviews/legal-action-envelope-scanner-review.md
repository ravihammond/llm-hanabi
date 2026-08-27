# Independent review: legal selected-action envelope scanner

Date: 2026-08-27

Reviewer: `/root/legal_envelope_review`, independent of the scanner author

Review target:
`prototypes/hsm-realtime/validation/integrated-final/scan_legal_action_envelope.py`

Initial target SHA-256:
`13ad321f5f2b14837e87587574ad64af04b2acff661d6373127b9c1433901fb1`

Execution boundary: static, read-only inspection. I did not run Python, JAX,
pytest, the scanner, or a benchmark. I did not modify the scanner, a candidate,
protected source, tests, or existing evidence. This review is the only file I
wrote. Existing smoke output mentioned elsewhere is author evidence and was not
used to infer correctness.

## 1. Verdict

**Overall: REVISE before using an output as finalist evidence.**

**Authority-legal action-set derivation: PASS, conditional on an active,
authority/archive-consistent standard five-player boundary.** The scanner's
actor-to-roster mapping and selected legal-mask row are extensionally the same
as the protected authority helpers. On that premise, it misses no legal
non-NOOP action and adds no illegal action. The acting player's NOOP, ID 48, is
correctly excluded.

**Counterfactual boundary method: PASS for a current-action work-envelope
diagnostic.** Preparing history once, compiling each legal selected action at
the unchanged pre-transition boundary, discarding every counterfactual, and
advancing only the corpus action is the correct action-local experiment. It is
also the architecture used by complete-action catalogue inspection. It does
not contaminate later boundaries.

**Evidence completeness and provenance: REVISE.** The JSON does not retain the
raw authority mask, actor/roster/archive consistency facts, accepted prefix,
generation/archive digest, terminal certificate, or complete source/corpus
manifest. A preset-only scan hashes the unrelated max-history corpus but does
not hash the Preset Game Corpus it actually consumes. The target dynamically
loads a large transitive candidate graph while recording only `integrated.py`.
Those omissions prevent an output from proving which legal coordinate or
executable semantics it measured.

**Backend route reporting: REVISE.** The scanner reports scalar/axis/pair from
rectangle count and scan cost even when the composed input is invalid. The
real selected fold takes its invalid branch and reports the unsupported route
instead. Valid legal rows are routed correctly; failed rows are mislabeled.

**Finalist scope: not satisfied by this scanner.** It compiles exact work facts
but neither executes the complete selected fold for every alternative nor
compares public/deep semantics with the protected oracle. It is not latency,
parity, universal reachability, or worst-case proof. Its status string and
README make the first two exclusions clear, but a result must also be labelled
as a finite corpus-boundary sample rather than the global legal envelope.

## 2. Authorities and inspected coordinate

I checked the scanner against:

- root `AGENTS.md` and `CONTEXT.md`, especially Canonical Transition,
  Canonical Action ID, Replay Boundary, HSM Result, and pre-transition selected
  evaluation;
- ADRs 0001 and 0002 for JAXMARL authority and seeded layout ownership;
- ADRs 0018 and 0022 for shared boundary preparation, independent legal-action
  compilation, and omission of illegal/NOOP rows;
- ADR 0024 for the distinction between one already-authority-legal selected
  action and a boundary catalogue of all legal actions;
- `docs/reference/hsm-runtime-complexity-audit.md` sections 4.1--4.2, 6.7,
  7.5, and 10.1 for the selected call boundary, action-local plan, current
  compiler, and five-player capacities;
- `evidence/validation/integrated-adversarial-plan.md` sections 3--5 and 9.2
  for authority certificates, all-legal snapshots, and the legal/schema
  distinction;
- protected `profiler/preset.py:acting_legal_actions`,
  `profiler/transition.py:validate_transition`/`accept_transition`,
  `replay/normalization.py:canonical_transition_from_action_id`,
  `replay/__init__.py:selected_evaluation_request`,
  `projections/selected.py:evaluate_selected_action`, and
  `history/interpretation.py:prepare_current_action`/
  `compile_current_action_plan`;
- the pinned JAXMARL Hanabi `get_legal_moves` and action encoding; and
- the integrated candidate's request, semantic preparation, current compiler,
  validity conjunction, and scalar/axis/pair dispatch.

The reviewed repository coordinate is branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The scanner and prototype tree are
untracked, so the target file hash, not the commit, identifies the review
revision.

## 3. Exact action-set audit

### 3.1 Five-player action geometry

For the standard five-player topology, hand size is four and there are 49 raw
authority positions:

| IDs | Meaning | Authority condition |
| --- | --- | --- |
| 0--3 | Discard actor-relative HSM/JAXMARL slot 0--3 | The slot contains a card and an information token can be regained. |
| 4--7 | Play actor-relative slot 0--3 | The slot contains a card. |
| 8--27 | Color clue; four relative recipients by five colors | An information token exists and the named color touches the recipient. |
| 28--47 | Rank clue; four relative recipients by five ranks | An information token exists and the named rank touches the recipient. |
| 48 | NOOP | Legal only for nonacting roster agents; never a selected Canonical Transition. |

The canonical replay normalizer consumes the same numeric geometry. It rejects
ID 48 as an acting-player Canonical Transition and derives relative clue target
and value from IDs 8--47. Casting enumerated IDs to `int8` is lossless.

### 3.2 Actor and roster mapping

The scanner computes:

```text
physical_actor = argmax(authority.cur_player_idx)
roster_player = authority.seat_order[physical_actor]
agent = environment.agents[roster_player]
legal = environment.get_legal_moves(authority)[agent]
```

This matches `acting_legal_actions` and the corresponding part of
`validate_transition`. JAXMARL first builds legal rows by physical seat and
then maps them to roster agents with the inverse Seat Order; selecting the
agent at `seat_order[physical_actor]` therefore recovers the physical actor's
row even when Seat Order is not identity.

`np.flatnonzero(legal[:-1])` then returns exactly the true IDs among 0--47.
Because the selected row is the acting roster player's row, position 48 is
false in a valid state anyway; slicing it is an additional correct exclusion.

### 3.3 Missed and extra actions

For a valid, active boundary:

- **missed legal non-NOOP actions: none;**
- **extra illegal actions: none;** and
- **deliberately omitted action: NOOP 48, correctly omitted.**

MCVP on/off does not change authority legality. It changes semantic writers
after admission, so using the same authority enumeration for both static
profiles is correct.

There are two qualifications to this exact set result:

1. The list is in ascending numeric-ID order. The profiler host presentation
   uses recipient-major order, interleaving each recipient's color and rank
   blocks. The set and each Canonical Action ID are still exact, but the JSON is
   not in command catalogue order. Either declare `numeric_action_id_order` or
   iterate `profiler.host.canonical_action_ids(5)` if downstream code expects
   the catalogue ordering.
2. `get_legal_moves` alone does not establish that a selected turn exists. In
   the pinned environment it does not mask all moves merely because
   `state.terminal` is true. A malformed corpus suffix could therefore cause
   the scanner to report apparent legal alternatives after terminal. The
   trusted sequences are intended to stop at terminal, but the scanner does
   not check that precondition itself.

## 4. Coordinate and authority-certificate findings

### 4.1 What source control flow establishes

At boundary zero, authority and CanonicalReplay are initialized from the same
JAXMARL reset state and Game Seed key. After every corpus action, the scanner
uses protected `accept_transition` and rejects the run unless
`archive_consistent` is true. That aggregate already entails acceptance,
authority/archive single-step advancement, identical archived action, post-step
actor agreement, terminal agreement, and equal turn/transition counts.

For every evaluated boundary, `_request_and_boundary` derives target and
evidence boundary from `archive.transition_count` and perspective from
`archive.current_player[B]`. The ONTIC frame is derived from the same request.
No counterfactual action changes authority, replay, or retained state before
the next counterfactual is compiled.

These facts make the in-process coordinate sound for the trusted corpora.
They are not preserved strongly enough to make the emitted JSON a fresh
authority certificate.

### 4.2 Missing certificate evidence

Each turn currently stores only boundary, accepted action ID, legal count, and
the rows for true legal actions. It omits:

- the complete 49-position raw authority mask, including the false NOOP bit;
- physical actor, acting Roster Player, archive actor, and selected perspective;
- one-hot actor validity and Seat Order permutation validity;
- authority turn, archive transition count, and both pre-step terminal bits;
- Archive Generation ID, archive digest, and complete accepted prefix;
- per-prefix `accepted` and `archive_consistent` evidence;
- proof that classification left the incoming archive unchanged; and
- final terminal/transition-count evidence for an untruncated complete game.

Seed plus boundary is not a substitute for these facts, especially because the
preset resource used to derive the prefix is not hashed. `legal_action_count`
and a list of true actions cannot prove the shape or false positions of the
mask.

The scanner should fail before inspection unless all of the following hold:

```text
num_players == 5
hand_size == 4
action_count == 49
not authority.terminal
not archive.terminal[B]
exactly one physical actor
Seat Order is a permutation of 0..4
physical actor == archive.current_player[B]
authority.turn == archive.transition_count == B
acting-row NOOP bit is false
```

For each returned ID, `validate_transition` should independently report all
preconditions true. Conversely, every ID 0--47 for which that validator reports
true should be in the enumerated set. Recording both set directions turns the
current source argument into machine-readable evidence.

### 4.3 RNG coordinate

The scanner uses the reset Game Seed key as its transition RNG. That reproduces
the max-history corpus generator, but the supported preset profiler initializer
uses `runtime_key_from_game_seed(seed)`. The current Hanabi transition is
deterministic and ignores the supplied step key, so this does not change the
reviewed authority states or action set. It is still a workflow-coordinate
discrepancy and should be removed: initialize preset traversal with the runtime
key contract, and explicitly record the max-corpus generator's legacy key
contract if exact generator replay requires it.

## 5. Counterfactual-scan soundness

### 5.1 Why advancing only the corpus action is correct

Selected-action semantics classify an action at its unchanged pre-transition
Replay Boundary. Historical chronology, accepted meanings, Source fixed point,
and current observer coordinate are independent of which mutually exclusive
current action is queried. `prepare_current_action` is explicitly the shared
resolved Source state from which action-local candidates are compiled.

The scanner therefore correctly:

1. prepares retained chronology and Mistaken semantics once at boundary `B`;
2. compiles each authority-legal action independently against those values;
3. discards every counterfactual result;
4. evaluates the one trusted selected action to obtain the next retained
   chronology state; and
5. advances authority and replay exactly once with that same trusted action.

This preserves the canonical trajectory while covering all selected-action
alternatives at each sampled boundary. Advancing each alternative would create
different games and would be wrong for an all-actions-at-one-boundary scan.

### 5.2 What the method does not establish

The scanner stops after `_compile_fast_program`. It does not run scalar, axis,
or pair folding for each alternative, does not record Follow/Violation, does
not compare protected semantics, and does not compare alternative outgoing
states. Consequently:

- it is sound for exact current-program work counts and predicted dispatch;
- it is not a complete selected-action evaluation of each alternative;
- it does not satisfy the adversarial plan's `ALL-B*` semantic-parity or
  state-action-independence requirements; and
- it covers all actions only at the finite corpus boundaries requested, not all
  reachable five-player histories.

The output status should add an explicit scope such as
`FINITE_CORPUS_BOUNDARY_WORK_SAMPLE`, and the summary should report requested,
observed, and missing boundary coordinates per game. A maximum over sampled
rows must not be called the universal authority-legal maximum.

## 6. Work-count and backend-route audit

For valid rows, the scanner follows the integrated selected path exactly:

- current clue and play/discard writers receive the selected ID and final
  internally derived disabled-Source cut;
- protected `_prepare_action_plan` performs selected root/action compaction;
- `_license_semantic_gate` derives enabled current rows;
- `_compile_fast_program` separates full-universe scalar groups, counts
  nonconstant rectangles, and computes scan cost as the sum of
  `min(popcount(mask), 25 - popcount(mask))` across four axes; and
- route 0/1/2 uses the same rectangle-zero and scan-cost-320 thresholds as
  `_classify_current_streaming`.

`max_axis_scan_width` is an exact maximum of the inner smaller-side identity
iteration width among packed valid rectangles. `license_count`, predicate-set
count, rectangle count, and scan cost retain exact integer values on a valid
program.

The concrete route defect is at scanner lines 128--137. `backend` is computed
before considering `valid`. In the real path, any false context, frame,
capacity, compaction, or program premise enters `_invalid_fold` and returns
`BACKEND_UNSUPPORTED = -1`. The scanner can instead publish 0, 1, or 2 and can
increment `pair_action_count` for that failed row. This is especially misleading
if rectangle overflow makes `program.valid_input=false`, because scan cost is
then computed only over the bounded packed prefix.

Patch it as follows:

```text
predicted = scalar/axis/pair using imported named backend constants
backend = where(valid, predicted, BACKEND_UNSUPPORTED)
pair_action_count = count(valid_input AND backend == BACKEND_PAIR)
```

Also record the component premises separately: context validity/canonicality,
frame equality, chronology/protocol, accepted completeness, Mistaken validity
and capacity, current fit, compact fit, all-false certificate, gate validity,
normalizer validity, rectangle fit, and final composed validity. Otherwise
`all_valid=false` has no adequate failure localization.

Hard-coded `25` and numeric backend IDs are correct at the frozen revision but
should use `NUM_IDENTITIES` and the component's named constants to prevent
silent drift.

## 7. Provenance defects

The current `source_hashes` object is not an executable manifest.

1. It hashes `integrated.py` but not the dynamically loaded chronology,
   adapter, normalizer, current compiler, historical compiler, final streaming,
   dense-mask, sparse backend, or certificate modules that determine every
   reported count and route.
2. It does not hash decisive protected replay, request, current-writer,
   compaction, vocabulary, or authority-transition owners.
3. It does not hash the pinned JAXMARL Hanabi authority source or action
   geometry.
4. It always hashes `max-history-corpus/corpus.json`, even for a preset-only
   scan. It never hashes the packaged Preset Game Corpus that `_actions`
   actually reads.
5. It does not record commit, branch, dirty/untracked status, exact command,
   requested seed lists, turn limit, Python version, x64 setting, or relevant
   JAX/XLA flags.
6. Hashes are sampled only while building the final result. A dependency can
   change after import or during a long scan, leaving a final disk hash that
   does not identify the code already loaded and executed.

This is material, not ceremonial. The integrated semantic review already
documents candidate behavior changing after an unrecorded transitive adapter
edit while the old two-file manifest remained identical.

Build a deterministic transitive manifest before any compilation, hash the
actual corpus resources selected, and compare the same manifest immediately
before persistence. If anything differs, emit a failed provenance record and
do not publish maxima as measured evidence. Store the manifest digest plus
individual paths/hashes. Keep preset and max-corpus identities separate.

Write output atomically through a same-directory temporary file followed by
replace. Refuse an output path equal to any source/corpus input. A truncated or
self-overwriting evidence file must not look like a completed scan.

## 8. Patch-ready validation cases

No tests were run for this review. The following focused cases would close the
identified gaps without requiring an aggregate H-Group test run.

### 8.1 Action-set equivalence

1. At fresh seeds with identity and nonidentity Seat Orders, compare the
   scanner set to both `acting_legal_actions` and all IDs accepted by
   `validate_transition`; require equality in both directions.
2. At full information tokens, require no discard IDs. At zero information
   tokens, require no clue IDs. At intermediate tokens, exercise both.
3. In final-round short hands, require empty-slot play/discard IDs absent while
   live slots remain present.
4. Construct target hands missing selected colors/ranks and require exactly
   those no-touch clues absent; exercise all four relative recipients.
5. Require acting-row ID 48 false and excluded; confirm a nonacting roster row
   has only NOOP and is never selected by the scanner.
6. Assert the set has no duplicates and every ID is in 0--47. Separately assert
   either recipient-major output order or an explicit numeric-order schema.

### 8.2 Coordinate/lifecycle

1. Record and check actor one-hot, shuffled roster mapping, archive actor,
   request perspective, authority turn, and archive boundary at B0, B3, B18,
   B51, and B71.
2. Append an action after a terminal corpus boundary and require rejection
   before legal enumeration, even if raw `get_legal_moves` contains true bits.
3. Run a complete untruncated max-history trace and require the last selected
   coordinate B71 followed by terminal transition count 72 and no B72 scan.
4. Request a boundary absent from one selected game and require an explicit
   missing-coordinate record rather than silent omission when another game
   supplies rows.
5. For preset traversal, assert the supported runtime-key derivation. For max
   traversal, record and verify the corpus generator key contract.

### 8.3 Counterfactual isolation and route reporting

1. Evaluate all legal alternatives from one immutable incoming state, require
   identical outgoing retained chronology trees, discard them, then require the
   canonical trajectory after the chosen action to equal a no-alternative
   control run.
2. Compare scanner program/count/route facts with facts exposed from one full
   selected call for scalar, axis cost 320, axis/pair boundary 321, and pair
   cases.
3. Inject one false premise at a time and require backend `-1`, neutral semantic
   output in the full call, no state adoption, and exclusion from valid pair
   counts.
4. Exercise exact rectangle capacity and one-overflow; require exact pre-pack
   count, invalidity, unsupported backend, and no claim based on truncated scan
   cost.
5. Check MCVP off/on on the same authority boundary: legal sets equal, semantic
   work allowed to differ, literal retained state equal.

### 8.4 Provenance

1. Preset-only output must contain the exact packaged preset resource hash and
   must not present the max corpus as the consumed corpus.
2. Max-only output must contain the selected max corpus and game-entry digest.
3. Mutate a transitive prototype file between initial and final manifest reads;
   require a provenance failure with no successful maxima.
4. Mutate the corpus after load; require the same failure.
5. Verify exact command/arguments, source state, environment, and manifest are
   sufficient to reproduce the requested coordinate set.

## 9. Disposition

Keep the scanner as a useful finite-sample diagnostic after the certificate,
route, and provenance fixes. Its core enumeration and unchanged-boundary
counterfactual design need no semantic redesign. Do not cite its current JSON
as an authority certificate, complete all-legal selected-action comparison,
semantic-parity result, latency result, or universal legal-envelope maximum.

Post-draft target recheck: unchanged at
`13ad321f5f2b14837e87587574ad64af04b2acff661d6373127b9c1433901fb1`.

## 10. Superseding changed-passage recheck

Recheck date: 2026-08-27

Superseding scanner SHA-256:
`a50ad400ca061c3ea3f11aa923a82673ea88645c8a2b7c7c01f785aff6f845db`

Target size at that hash: 860 physical lines. The hash is authoritative; the
five-line difference from the provisional 855-line description is the final
external-path labelling passage.

This is a narrow static recheck of the passages changed in response to
sections 3--8 above. I again did not run or import Python or JAX, run pytest,
execute the scanner, or execute a benchmark. Sections 1 and 9 are historical
verdicts for the initial hash; this section supersedes them for the hash above.

### 10.1 Superseding verdict

**Overall: REVISE before citing an output as the current integrated streaming
finalist's legal-action envelope.** The leading reason is target identity, not
authority enumeration: the scanner still loads the earlier
`integrated-retained-factorized` candidate. Invalid rows can also enter the
published maxima, and the manifest still does not bind the bytes imported
before its first snapshot.

**Exact authority-legal action enumeration: PASS.** At each inspected active
five-player boundary, the scanner misses no authority-legal Canonical Action
ID in 0--47 and adds none. ID 48 is the acting-player NOOP and is correctly
required false and omitted. The emitted numeric-ID order is explicit.

**Authority and coordinate certificate: PASS.** The raw 49-bit acting-row mask
and independent 0--47 validator mask are retained. Five-player topology,
four-card hand size, actor one-hot/equality, Seat Order permutation, acting
Roster Player equality, chronology, both terminal bits, active status, NOOP,
set equality, request target/evidence/perspective, and prepared-boundary status
are checked before a row can be emitted.

**Canonical-trajectory counterfactual method: PASS for selected-action coverage
at the sampled canonical boundaries.** Preparing one immutable incoming
boundary, compiling all of its legal alternatives, discarding those
counterfactuals, and advancing only the accepted corpus action is sound. It
covers mutually exclusive selected actions at that pre-transition coordinate
without inventing successor histories. It does not cover successor states of
the alternatives, all reachable histories, or full semantic parity because
the alternatives stop at program compilation.

**Changed evidence passages: PASS with the qualifications below.** The patch
now preserves the accepted prefix, archive and retained-state digests before
and after counterfactual inspection, every field of every accepted-transition
certificate, final owner/terminal/count/digest facts, requested/observed/missing
boundaries, the preset runtime-key contract, named backend IDs, backend `-1`
on invalid input, detailed stage gates, conditional corpus identities/hashes,
per-game action digests, a finite-sample status, before/after manifests, and
same-directory atomic replacement.

### 10.2 Exact action and provenance result

For the certified standard five-player coordinate:

- missed legal non-NOOP actions: **none**;
- extra illegal actions: **none**;
- excluded action: **ID 48 only, correctly excluded**; and
- order: ascending Canonical Action ID, now declared in the certificate.

The certificate's set comparison is genuinely bidirectional. `legal_ids`
comes from every true bit of the raw acting-authority row at IDs 0--47, while
`validated_ids` comes from vectorized protected `validate_transition` with all
five acceptance premises conjoined. Equality rules out both omission and
addition. The protected validator's `roster_mapping_valid` sorts Seat Order
against `0..4`, so the certificate does establish the permutation premise even
though it does not serialize the five raw Seat Order entries.

The recheck observed this current six-file finalist snapshot:

- `integrated.py`:
  `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088`;
- `batch.py`:
  `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b`;
- `test_integrated.py`:
  `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3`;
- `test_batch.py`:
  `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203`;
- `benchmark.py`:
  `40985b37ae117ec1623acc14cb728b6ee06588ef6adcded2a1aefcccdb11a323`;
  and
- `README.md`:
  `9e2f7dc724e9a28816595bc17f0f03000392349f0de1f0ca8e1a50d9bb234c9b`.

None of those six files is loaded or included in the scanner manifest. That
is decisive if the result is meant to characterize this finalist.

### 10.3 Remaining revision findings

#### 10.3.1 The scanner targets the superseded integration

Scanner lines 55 and 80--84 load
`integrated-retained-factorized/benchmark_max_history.py`; `integrated` and
`fixture` are obtained through that older benchmark. The manifest list at
lines 664--675 likewise omits both `integrated-streaming-finalist/` and its
`historical-derived-streaming/` dependency.

The final current-action compiler and fold files are shared, but that is not
enough to transfer an exact work envelope. The current finalist constructs a
direct ONTIC context and streaming historical/Mistaken result. Those values
determine the final disabled-Source cut, compact current plan, rectangle set,
scan cost, and backend. Intended semantic parity is not an identity of the
executed implementation and cannot substitute for measuring the frozen
finalist.

Patch-ready fix: load the frozen finalist `integrated.py` directly; load only
the trusted replay fixture and max corpus reader separately. In `_inspect_action`
use `historical_adapter.selected_classifier`,
`historical_adapter.historical_dense`, the finalist `_compile_current`, and
`_capacity_fit(..., action_valid=True)` after the authority certificate. Add
the finalist and `historical-derived-streaming` sources to the manifest and
record their exact dependency hashes. Also add the finalist-only
`action_valid`, `direct_context_valid`, `historical_complete`, and
`plan_complete` gates.

Test: construct one certified B0 input, one late boundary with a nonempty
Mistaken Source cut, and one MCVP-on boundary. For every legal action, require
the scanner count/scan/backend triple to equal
`current_rectangle_count`, `current_scan_cost`, and `current_backend_id` from
the same frozen finalist call. Deliberately perturb the direct-context or
historical-streaming dependency and require import/manifest rejection.

#### 10.3.2 Invalid rows still contribute to maxima

The backend fix is correct: an invalid row is `BACKEND_UNSUPPORTED = -1`, and
`pair_action_count` requires `valid_input`. However, `_summary` lines 605--636
computes every maximum over all rows. On rectangle overflow,
`_compile_fast_program` retains the exact pre-pack rectangle count but packs
only `_MAX_CURRENT_RECTANGLES`; its `scan_cost` describes that bounded prefix.
An invalid overflow row can therefore supply the published maximum scan cost
or axis width even though no supported selected fold executed that work.
`status` also remains `MEASURED...` when `all_valid` is false or requested
boundaries are missing.

Patch-ready fix: publish `invalid_action_count` plus stage-failure counts;
compute supported-work maxima only over `valid_input` rows and name them
`valid_row_maxima`. Either fail a positive envelope run when any row is invalid
or give it an explicit diagnostic-failure status. Likewise expose
`requested_coverage_complete` and do not label an incomplete request as a
complete scan. Retain invalid raw counts only under a clearly separate
diagnostic section.

Test: inject a program at exact rectangle capacity and one at capacity plus
one. The latter must report exact raw count, invalid status and backend `-1`,
but its truncated scan cost must not compete for a supported-work maximum.

#### 10.3.3 The manifest does not yet bind loaded executable bytes

The before/after comparison is a substantial improvement and catches ordinary
changes during the scan. It starts at line 805, after protected imports at
lines 31--49 and dynamic candidate execution at lines 80--84. A dependency
changed after import completes but before line 805 is therefore hashed
identically in both snapshots while the process continues with the older
module object. The manifest also omits JAXMARL `__init__.py` and
`registration.py`, even though `jaxmarl.make("hanabi")` executes that dispatch
to choose the authority class.

Patch-ready fix: use a small controller that hashes the declared closure
before spawning a worker. The worker must verify the controller digest before
loading candidate modules, then verify it again after scanning and immediately
before atomic replacement. Include JAXMARL package dispatch plus Hanabi source.
An alternative is to hash and execute the same already-read source bytes, but
a controller/worker split is simpler to audit.

Tests: pause between candidate import and first manifest and mutate one loaded
dependency; require rejection. Mutate `jaxmarl/registration.py`; require a
manifest mismatch. Mutate a corpus after the final scan but before persistence;
require no measured maxima.

### 10.4 Narrow robustness fixes

These do not change the passing action-set proof but should be fixed before a
general evidence run.

1. An untruncated max game must terminate consistently, but an untruncated
   preset game is allowed to end early and still receive measured status.
   Require terminal agreement and terminal true for every corpus kind whose
   action sequence is declared a complete game. A preset shortened by its last
   action is the focused rejection case.
2. The new manifest `external:` label is correct. The conditional preset
   corpus record at line 820 still calls `_PRESET_CORPUS.relative_to(_REPO)`.
   An installed package resource outside the checkout therefore passes
   manifest labelling and then raises `ValueError` while building `corpora`.
   Reuse one path-labelling helper for both records.
3. Output equality is checked only against paths that already exist in the
   manifest. A nonexistent output such as
   `src/obl/obl_train/conventions/h_group/new-result.json` is absent from the
   pre-scan `rglob`, passes line 803, and is created after the final manifest.
   Reject every output located under protected, frozen-candidate, corpus, or
   JAXMARL source roots, independent of existence and suffix.

### 10.5 Safe use at this revision

A one-boundary B0 smoke is statically safe to execute after concurrent writers
are idle if its output is placed in the intended evidence/raw-results area,
not under a protected, candidate, corpus, or source-manifest root. Such a run
is evidence only for the older retained/factorized component composition. It
must not be described as the current streaming finalist's legal envelope,
semantic-parity result, latency result, universal reachable-state result, or
hard-gate result.

The authority certificate, exact action set, canonical-path traversal, and
counterfactual isolation need no further semantic redesign. Retarget the
scanner, separate valid maxima, and close the executable-byte provenance seam
before using a full run as positive finalist evidence.
