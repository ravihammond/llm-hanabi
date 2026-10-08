# Ticket 4 validation record

Scheduling update (2026-10-03): the [updated objective](hgroup-tickets-4-5-goal-objective.md)
requires strict ascending completion of 4.01–4.56; the master checklist names the current item.
Later results below are historical checkpoints, subject to revalidation when
their turn arrives. They do not authorize skipping any unfinished predecessor.
The latest shared-preparation checks and protected-verifier review are recorded
in the [4.04 actor-state evidence](hgroup-ticket4-actor-residual-state.md#production-validation-of-shared-preparation).

## Starting boundary

On 2026-10-02, the clean worktree was at
`7a6d92c50dcee2eaf1a2970385241afef3dd0497` (restored Ticket 3).
The required comparison revision is
`92d21eab27306766ecbbb15759fffa30a67d9b66`.
The [master checklist](hgroup-tickets-4-5-checklist.md) records current
acceptance status. Ticket 5 has not started.

The user later requested undoing the last commit while preserving all work.
`git reset --soft 92d21eab27306766ecbbb15759fffa30a67d9b66` succeeded.
SHA-256 fingerprints verified that all 147 changed/untracked paths and the
index bytes were unchanged. Tickets 1–3 are now staged; subsequent edits remain
in place. The former commit remains available through `ORIG_HEAD`/the reflog.

`uv sync` succeeded. JAX reports version 0.4.33 and only `CpuDevice(id=0)`.
No GPU measurements are available.

## Protected baseline verification

Executed `uv run verify-hgroup` before any production changes. Exit status: 1.
The full local report is `/private/tmp/hgroup-ticket4-baseline-verifier.log`.

| Seed | Differences | Replay errors |
| --- | ---: | ---: |
| 0 | 2,642 | 0 |
| 1 | 2,492 | 0 |
| 2 | 2,624 | 0 |
| 3 | 1,004 | 0 |
| Total | 8,762 | 0 |

All 8,762 displayed difference rows were counted by label:

| Label | Count |
| --- | ---: |
| Duplicated | 3,442 |
| Note identities | 3,442 |
| Trash | 1,862 |
| Known playable yes to no | 7 |
| Known playable no to yes | 1 |
| Play Response | 2 |
| Bad Touch side card | 2 |
| Play meaning | 1 |
| Violation | 1 |
| Follows | 1 |
| Clue meaning | 1 |

The protected JSON in every game omits `meanings.duplicated` and
`note_identities`, including boundary zero. The production canonical snapshot
emits these fields, as required by the retained Ticket 3 semantics and this
objective. The protected comparator compares the full dictionary key union;
an absent field differs from an empty field.

Therefore a clean protected-verifier pass is incompatible with simultaneously
preserving these snapshots, preserving the comparator, and emitting the required
complete schema. The user subsequently resolved the acceptance conflict on
2026-10-02 by explicitly choosing **"Allow documented baseline differences in
acceptance."** The later clarification requires individual semantic review of
every difference, including pre-existing ones. An unchanged baseline is not
acceptance. No numeric count replaces that review, and neither fields nor
protected files may be changed to suppress differences. No protected file was changed.

The other differences are not all schema additions. Their action contexts are:

- Seed 0, boundary 6: Bob slot 2 known-playable diagnostic becomes false.
- Seed 0, boundary 46: Bob slot 1 retains B4 Play; its action changes from
  Violation to Follow, with Play Response and known-playable changes.
- Seed 1, boundary 6: Bob slots 1 and 2 known-playable diagnostics become false.
- Seed 1, boundary 11: Bob slot 1 known-playable becomes false; Cathy side R1
  ceases to be Bad Touch; Alice's Y2 delayed-clue meaning is absent.
- Seed 2, boundary 16: Cathy side Y1 ceases to be Bad Touch.
- Seed 2, boundary 21: Bob slot 1 known-playable becomes false.
- Seed 3, boundaries 4 and 9: Emily slot 1, then slot 0, known-playable
  diagnostics become false.

These are observed pre-existing differences. Their presence does not establish
that each is semantically required. The user's later acceptance allowance
covers the documented baseline; future runs must distinguish those baseline
differences from new or changed differences rather than comparing totals alone.

## Execution notes

The baseline run could read the configured shared JAX cache but could not write
to it under the workspace sandbox. Subsequent validation uses the writable
`JAX_COMPILATION_CACHE_DIR=/private/tmp/hgroup-ticket4-jax-cache` and
`MPLCONFIGDIR=/private/tmp/hgroup-ticket4-matplotlib`. These select cache
locations only; they do not change production semantics. A cold measurement
must use a separate empty enabled cache.

The root instructions reference
`tests/src/rl/hgroup_verifier/approved/AGENTS.md`, but that file is absent in
this checkout. The root's explicit protections still apply in full.

## First production-interface TDD case

Added one focused test at
`tests/src/rl/conventions/h_group/test_discard_inference.py`:
`test_trusted_discard_identifies_saved_two_without_creating_prompt`.
It uses `HSM.initialize`, the real authority transition through
`semantic_test_fixtures.selected_turn` / `HSM.step_selected`, and the production
profiled classifier's canonical evidence. No mocks or runtime test branches
were added.

The fixture has a complete physical deck, two actual R2 cards, Alice's exact
positively clued R2 in non-Chop slot 1, and Bob's saved R2/G2 in slot 1.
Both cards have independent positive evidence. Alice's weak positive record
does not reserve an additional useful copy. No other card supplies R2, and
Early Game is inactive.

Ran this node alone, serially after the protected verifier:

```sh
JAX_COMPILATION_CACHE_DIR=/private/tmp/hgroup-ticket4-jax-cache \
MPLCONFIGDIR=/private/tmp/hgroup-ticket4-matplotlib \
uv run pytest tests/src/rl/conventions/h_group/test_discard_inference.py::test_trusted_discard_identifies_saved_two_without_creating_prompt -q
```

The initial fixture lacked Bob's independent positive-touch record; that was
corrected without changing his R2/G2 domain. On the rerun, every precondition
passes: Save R2/G2, Good Touch G2, Duplicated R2, compact candidates G2.
The real selected discard returns Follow true, Violation false, overflow false.
The intended post-action assertion fails: Save remains mask 2050 (R2/G2),
instead of mask 2 (R2). This is a confirmed RED test, not implemented behavior.
The local failure report is `/private/tmp/hgroup-ticket4-discard-red.log`.

At this first red checkpoint, no production code had changed. The shared exact
relationship representation and its bounds remain to be derived; see
[predicate derivation](hgroup-ticket4-predicate-derivation.md).
Do not narrow this test with an isolated visible-supplier rule: later Ticket 4
cases require joint alternatives and complete actor knowledge.

At this first red checkpoint, no full acceptance criterion was complete. The
baseline allowance resolves the schema acceptance conflict but does not
implement discard inference. Existing baseline or research measurements do
not certify this ticket.

## Motivating boundaries before the grounding replacement

Both exact requested commands completed with exit status zero, serially, at
the unchanged production revision. Their reports are
`/private/tmp/hgroup-ticket4-seed3-boundary18.log` and
`/private/tmp/hgroup-ticket4-seed3-boundary19.log`. No capture command was run.

Boundary 18 retains Emily's W2/B2 Good Touch and Cathy's Y2 before G2 in the
original Prompt order. Boundary 19 has the requested fireworks, Bob's side-card
Grounded R3/G3/W3/B3, Good Touch G3/W3/B3, Duplicated R3, and Cathy's retained
R3 Play/Ready Play with R2 Trash and R3 Duplicated.

Ran these two existing nodes together in one serial pytest process:

```sh
uv run pytest \
  tests/src/rl/conventions/h_group/test_seed_three_duplicate_categories.py::test_rank_three_clue_keeps_duplicate_identity_and_cathys_compact_note \
  tests/src/rl/conventions/h_group/test_seed_three_duplicate_categories.py::test_rank_three_focus_keeps_established_white_play_and_blue_save -q
```

Both passed. They assert the canonical snapshot values, Cathy's exact
`[trash][r3]` live note, and action 40's W3 delayed Play / B3 critical Save
alternatives without a Prompt/Finesse route. This is preservation evidence for
the starting implementation, not acceptance of a later replacement.

The boundary reports measure 5,494 persistent bytes, 556,136 selected temporary
bytes, and 433,808 catalogue temporary bytes. These are existing five-player
allocations, not measurements of the forthcoming grounding change. The second
boundary's catalogue call measured 31.653 ms. Prefix means are not substitutes
for the complete seed workloads or retained per-call records.

## Independent cut-algebra validation

The predicate derivation now includes two subset-cut families covering
independent physical and useful lower/upper capacities, plus exact edge support
from tight cuts. The derivation eliminates the identity gateway cut choices
analytically; it does not visit complete card assignments at runtime.

An offline cross-check in `/private/tmp/hgroup-ticket4-cut-check.py` compared
the derived cut support against deliberately exhaustive small assignments for
20,000 deterministic random cases. Cases vary one through five occupied cards,
one through five identities, empty domains, physical capacities zero through
three, useful lower/upper bounds, promise flags, and public usefulness. All
20,000 comparisons passed. The enumeration exists only in this independent
offline oracle, not in production HSM code.

This confirms the independent constraint calculation on those cases. It does
not prove the retained-Route or observer/actor relationship representation,
resource compliance, or completion of the failing trusted-discard test.

## Literal grounding implementation and initial checks

`copy_grounding.ground_domains` now uses fixed subset algebra for its
physical-only calls, including the production literal-boundary preparation.
`grounding_support.physical_identity_support` derives support from tight Hall
cuts using packed identity unions and capacity planes. A fixed sequence of at
most ten supported selections constructs one valid assignment without trials
or backtracking. Frames are streamed within each game; the enclosing HSM game
vmap remains parallel. No retained state fields were added.

Useful-copy repair and correlated Route/Prompt/guard traversal remain on their
existing paths. The complete action-inference replacement is unfinished.

The following selected scope passed (14 tests, one pytest process):

```sh
uv run pytest tests/src/rl/conventions/h_group/test_copy_grounding.py -q \
  -k 'ground_domains or grounding_matches_all_three_card_unit_capacity_relations or infeasible_relation'
```

This includes exhaustive three-card unit-capacity relations, independent small
assignment oracles, supported reassignment edges, physical multiplicities,
empty/infeasible/padded frames, deterministic assignments, leading axes, and
eager/compiled equivalence. The resource ceilings in the four specified test
files now use 700,000 bytes. The two old hard mean-time assertions now report
mean and maximum against the soft target; individual calls still require less
than 100 ms. ADR 0025's resource wording matches these requirements.

The plain five-player compiled-memory test failed for both operations:

| Compiler setup | Operation | Arguments | Outputs | Temporary | Aliases |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain pytest, changed code | Selected | 29,864 | 5,713 | 904,040 | 0 |
| Plain pytest, changed code | Catalogue | 15,495 | 69,193 | 716,112 | 0 |
| Plain pytest, original code | Selected | 29,864 | 5,713 | 905,224 | 0 |

The original-code comparison used a read-only source copy at
`/private/tmp/hgroup-ticket4-baseline-src/rl` with the two grounding files
restored from the starting commit. Its import path was verified before the
test. The working source files were not swapped or reset. The changed selected
allocation is 1,184 bytes smaller under identical plain test settings, so the
failure is not introduced by this replacement. Nevertheless, these allocations
exceed the required ceiling and cannot be marked as passing.

The earlier 556,136 / 433,808-byte baseline came from the profiler's configured
compiler defaults. Plain tests do not call that compiler setup. Measurements
under those settings must be kept separate rather than silently substituting
them for the failed plain-test measurement. Logs are
`/private/tmp/hgroup-ticket4-literal-memory.log` and
`/private/tmp/hgroup-ticket4-baseline-memory.log`.

After calling the existing profiler `configure_compiler()` before importing JAX,
both nodes of the same compiled-memory test pass:

| Compiler setup | Operation | Arguments | Outputs | Temporary | Aliases |
| --- | --- | ---: | ---: | ---: | ---: |
| Profiler defaults, changed code | Selected | 29,864 | 5,713 | 555,512 | 0 |
| Profiler defaults, changed code | Catalogue | 15,495 | 69,193 | 433,552 | 0 |

Generated code sizes were 1,530,976 and 808,432 bytes respectively; those are
reported separately from runtime array storage. The log is
`/private/tmp/hgroup-ticket4-configured-memory.log`. This five-player configured
result does not resolve the default-compiler failures or certify all player
counts and workloads.

The same memory test now parameterizes player counts 2, 3, 4, and 5. A second
serial process selected only counts 2–4, since count 5 had already passed with
the same source and compiler setup. All six additional cases passed. Together
the configured measurements cover each standard geometry:

| Players | Operation | Arguments | Outputs | Temporary | Aliases | Generated code |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Selected | 25,802 | 6,087 | 384,920 | 0 | 1,524,352 |
| 3 | Selected | 28,019 | 6,092 | 451,112 | 0 | 1,537,664 |
| 4 | Selected | 28,088 | 5,709 | 492,296 | 0 | 1,522,456 |
| 5 | Selected | 29,864 | 5,713 | 555,512 | 0 | 1,530,976 |
| 2 | Catalogue | 13,429 | 28,213 | 284,064 | 0 | 808,520 |
| 3 | Catalogue | 14,648 | 42,076 | 347,328 | 0 | 809,384 |
| 4 | Catalogue | 14,517 | 55,401 | 377,296 | 0 | 803,160 |
| 5 | Catalogue | 15,495 | 69,193 | 433,552 | 0 | 808,432 |

The additional log is `/private/tmp/hgroup-ticket4-standard-memory.log`.
These pass the configured temporary-buffer ceilings independently. Full call
timing, mixed parallel workloads, and default-compiler failures remain open.

The separate persistent-state node
`test_persistent_state_fits_the_compact_variant_representation` also passed.
It verifies exact payloads of 5,868, 5,873, 5,490, and 5,494 bytes for player
counts 2, 3, 4, and 5 respectively, all strictly below 10,000 bytes. Its log is
`/private/tmp/hgroup-ticket4-persistent-memory.log`.

The post-change `uv run verify-hgroup` completed with exit status 1, 8,762
differences, and zero replay errors. After removing only the baseline's leading
environment/cache warnings, its entire 440,152-character report is identical
to the new report. This compares every detailed difference, not merely totals.
The new report is `/private/tmp/hgroup-ticket4-literal-verifier.log`; no new or
changed regression differences were introduced by the literal replacement.

## Original-game and canonical-output criterion

After the literal replacement, reran both exact required seed-3 CLI commands.
Both exited zero; their complete semantic presentation matches the earlier
boundary-18 and boundary-19 reports. Only timings and buffer measurements
differ. The logs are `/private/tmp/hgroup-ticket4-literal-boundary18.log` and
`/private/tmp/hgroup-ticket4-literal-boundary19.log`. The profiler prints a
suggested capture command at the end of its report; no capture was executed.

The following single-file selected scope passed all six cases:

```sh
uv run pytest tests/src/rl/conventions/h_group/test_seed_three_duplicate_categories.py \
  -q -k 'rank_three or yellow_three or green_three'
```

These verify the exact replays, Cathy's compact note, Emily's independent
connection, Bob's categories and W3/B3 alternatives, missing-Y1 exclusion, and
unsafe-Y2 Prompt ordering. The log is
`/private/tmp/hgroup-ticket4-literal-seed3-tests.log`.

The source audit confirms that `hsm_profiler.snapshot.project_snapshot`
serializes upstream profiled convention evidence, including `duplicated` and
`note_identities`. `capture.replay_boundaries` reads `runtime.snapshot()`;
the protected comparator compares the complete typed values and key union.
Profiler `boundary_inspection` delegates semantic rows to `snapshot_display`
and `action_report`. Live `profiler_notes` formats the canonical
`note_identities` and markers, while `profiler_actions` copies canonical Follow
and Violation. `profiler_report_bridge` consumes `report["snapshot"]`. No
reporting-side convention inference or HSM JSON round-trip was added.

The original-game/canonical-output checklist criterion is verified for this
current implementation. It must be revalidated after later semantic changes.
All other Ticket 4 criteria remain open, including the red trusted-discard test.

The final changed-size check against
`92d21eab27306766ecbbb15759fffa30a67d9b66` passed for 132 final-tree files.
No protected verifier or approved-game changes are present. This checkpoint
does not mark Ticket 4 complete or authorize starting Ticket 5.

## Independent useful-copy replacement in progress

Before generalizing the literal subset kernel, ran the entire explicitly
relevant `test_copy_grounding.py` file in one serial pytest process. All 32
cases passed. The log is `/private/tmp/hgroup-ticket4-useful-before.log`.

The next source change extends the same subset calculation to useful upper
capacities, required useful minima, and identity-dependent live/dead charges.
It derives ordinary support and duplicate masks together from the two tight-cut
families. Full-budget calls reuse a valid old matching or construct one through
at most N supported reservations. Prior-infeasible frames remain failed, and
the existing active-row schedule avoids calculating subsets for unused rows.

This replaces complete independent solves, including every `ground_domains`
call and `repair_grounding` calls whose allowance covers N frame positions.
The smaller-budget paths in `recipient_grounding` and `good_touch_semantics`
temporarily retain their previous seeding and attempt-budget behavior.
Correlated Route, guard, and Prompt traversal is not removed by this change.

All resource and original-game measurements in the preceding sections belong
to the earlier literal-only checkpoint. The generalized implementation needs
its own post-change checks before those claims can apply to it.

Post-change, the complete `test_copy_grounding.py` file passed all 32 cases,
including its small independent assignment oracles and deterministic-witness,
padding, infeasibility, useful-minimum, duplication, and batching checks. The
separate `test_useful_copy_identity.py` file then passed all six cases, including
72 exhaustive mixed live/dead identity problems. These ran in separate serial
pytest processes. Logs are `/private/tmp/hgroup-ticket4-useful-after.log` and
`/private/tmp/hgroup-ticket4-useful-identity.log`.

The fixed-revision changed-size check passes for 132 final-tree files after
extracting limited-budget orchestration into a documented helper. No test
expectations or approved bytes were changed for the generalized kernel.


## Complete independent grounding checkpoint

Removed the remaining internal assignment-attempt budgets and all independent
matching traversal. Every independent query now uses the exact physical/useful
cut kernel. `matching_paths.py` and `matching_minimums.py` are deleted; the
active-frame scheduler remains. Actual state-capacity overflow protections and
prior failed contexts remain intact.

The new public-helper regression
`test_complete_repair_keeps_alternatives_after_all_recipient_slots_change`
was first red because the old helper required `max_repairs`, then green through
the complete-query API. Logs are `/private/tmp/hgroup-ticket4-no-budget-red.log`
and `/private/tmp/hgroup-ticket4-no-budget-green.log`. Obsolete tests asserting
that an insufficient attempt allowance rejects feasible constraints now assert
complete support and preserved prior failure. Tests of private traversal order
now compare public outputs with tiny independent assignment oracles.

Serial post-cleanup results so far:

| Explicit file | Passed | Local log suffix |
| --- | ---: | --- |
| `test_copy_grounding.py` | 30 | `complete-copy.log` |
| `test_grounding_support.py` | 4 | `complete-support.log` |
| `test_matching_paths.py` | 8 | `complete-paths.log` |
| `test_fresh_grounding.py` | 10 | `complete-fresh.log` |
| `test_matching_batches.py` | 12 | `complete-batches.log` |

All log suffixes have prefix `/private/tmp/hgroup-ticket4-`. The current
whole-pipeline protected verifier and compiled resource checks are still
pending. None of these helper checks establishes trusted-discard inference,
removal of Route/Prompt/guard traversal, or closure of retained relationships.


The protected verifier completed after full independent-search removal with
exit status 1, exactly 8,762 baseline differences, and zero replay errors.
`/private/tmp/hgroup-ticket4-complete-verifier.log` is byte-for-byte identical
as decoded text (440,152 characters) to the preceding useful-copy report,
which was already compared against the documented baseline. No new differences
require acceptance. Protected fixtures and comparison code remain unchanged.

Two additional serial files passed: `test_matching_compilation.py` (two cases,
`complete-compilation.log`) and `test_matching_retention.py` (two cases,
`complete-retention.log`). The latter includes 11 controlled problems and 128
reproducible small four-identity problems checked by an independent oracle.
The fixed-revision changed-size check passed for 138 final-tree files.


Default-compiler five-player memory remains a hard failure after full cleanup:

| Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected | 29,864 | 5,713 | 1,013,968 | 0 | 1,787,880 |
| Catalogue | 15,495 | 69,193 | 819,160 | 0 | 1,020,432 |

Both explicitly selected nodes failed the unchanged strict 700,000-byte ceiling.
The log is `/private/tmp/hgroup-ticket4-complete-default-memory.log`. These are
worse than the earlier literal-only default compiler measurements, and the
baseline default compiler also exceeded the ceiling. Neither baseline failure
nor successful semantic tests waive this resource requirement.

Remaining work is broader than memory: trusted-discard inference is still not
implemented, general Route/guard/Prompt traversal remains, exact retained
relationships and actor elimination lack complete bounds, and final full-game
and parallel-workload validation are outstanding. Ticket 4 is not complete.


The same five-player nodes pass through the profiler's existing
`configure_compiler()` path, invoked before importing JAX/pytest:

| Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected | 29,864 | 5,713 | 547,032 | 0 | 1,419,032 |
| Catalogue | 15,495 | 69,193 | 428,848 | 0 | 728,936 |

The log is `/private/tmp/hgroup-ticket4-complete-configured-memory.log`.
These are actual compiled allocations for the current full independent kernel,
not source estimates. They pass the configured path only; default-compiler
failures, other current player-count measurements, and timing remain open.


## Identity-local occurrence integration in progress

After the final pre-occurrence source-comment cleanup, the protected verifier
again produced exactly the complete baseline report: 8,762 differences and zero
replay errors. Log: `/private/tmp/hgroup-ticket4-complete-final-verifier.log`.

The next red regression is
`test_occurrence_grounding.py::test_overlapping_distinct_groups_retain_joint_identity_support`.
Three cards with domains A, A/B, A/B and physical capacities A=2, B=1 must
become A, B, A when both overlapping pairs (0,1) and (1,2) have distinct
identities. Both factors must enter the same calculation. The public grounding
entry point initially rejected the proposed packed `occurrence_masks` argument;
log `/private/tmp/hgroup-ticket4-occurrence-red.log`.

The implementation in progress adds identity-local occurrence factors to the
existing grounding boundary, retaining the proven cut specialization for
independent frames. This is intended to replace terminal historical Prompt
permutations in production. It does not claim that arbitrary Route alternatives,
earlier changing-board prefixes, or actor elimination are identity-local.


The production regression
`test_retained_prompt_prefix.py::test_terminal_historical_prefixes_preserve_joint_support_without_overflow`
is also confirmed red. Two fixed historical terminal prefixes admit 24
bijections each, hence 576 complete joint explanations. The old 256-combination
traversal reports overflow and clears support. The fixture is explicitly a
source-representable synthetic retained state, not a demonstrated played history.
Log: `/private/tmp/hgroup-ticket4-terminal-prefix-red.log`.


The overlapping-constraint test now passes after adding the shared packed
occurrence backend. The first implementation run exposed a missing `jax`
import used by its tile mapping; adding that import resolved the execution
error. Successful log: `/private/tmp/hgroup-ticket4-occurrence-green.log`.

An isolated ten-card two-prefix grounding measurement also returned exact full
expected support and a valid complete witness. Its actual default-compiler
buffers were 3,275 argument bytes, 75 output bytes, 37,536 temporary bytes,
zero aliases, and 91,552 generated-code bytes. Preparation took 0.533 seconds
with the existing enabled cache (not a cold compilation claim). Ten separately
synchronized kernel calls ranged from 4.150 to 4.621 ms. Every call duration is
in `/private/tmp/hgroup-ticket4-occurrence-kernel-measurement.log`.

These measure only the grounding kernel. They do not establish whole-HSM
allocation, per-turn timing, or the parallel-game requirements. Production
terminal-prefix integration and its overflow regression remain pending.


Terminal historical-prefix integration now passes its original 576-explanation
regression through `grouped_grounding.repair_query_frame`, without raising the
traversal limit or dropping the relationship. The full explicitly relevant
`test_retained_prompt_prefix.py` file then passed all four cases, including
source removal, independent supplier reveals, and retained cross-stage group
conditions. Logs: `/private/tmp/hgroup-ticket4-terminal-prefix-green.log` and
`/private/tmp/hgroup-ticket4-terminal-prefix-lifecycle.log`.

The stage compiler leaves terminal prefix identities unresolved, conjoins their
all-different occurrence factors across selected groups, and supplies the same
bank to ordinary grounding and weak-source absence queries. Visible/removed
originals consume identity capacity in these factors. Earlier stages whose
outcomes affect later fireworks or consumed candidates retain their old
traversal, and general Route/guard traversal is still present.


All eleven tests in `test_occurrence_grounding.py` passed in a separate serial
process. Coverage includes arbitrary identity-local factors checked by a tiny
independent complete-assignment oracle, equality and supplier disjunctions that
retain unchanged marginals until later evidence, saved-witness validity and
prior failure, empty occurrence requirements, ten-slot word boundaries/padding,
and live/dead useful minima with duplication. Log:
`/private/tmp/hgroup-ticket4-occurrence-oracles.log`.


Post-integration protected verification completed with the same accepted
baseline: exit status 1, 8,762 differences, zero replay errors. The entire
440,152-character report is exactly equal to the final pre-occurrence report;
no new differences were introduced. Log:
`/private/tmp/hgroup-ticket4-occurrence-verifier.log`.

Four additional production rejection cases passed in one serial selected scope
of `test_retained_prompt_prefix.py`: physical duplicate availability does not
permit a repeated historical prefix identity; individually feasible overlapping
prefixes cannot impose opposite values on their shared card; visible and
removed original cards both consume their historical identity capacity. Each
case first proves literal physical feasibility independently. Log:
`/private/tmp/hgroup-ticket4-terminal-prefix-rejections.log`.


Five-player whole-HSM memory after occurrence integration passes through the
existing profiler compiler configuration:

| Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected | 29,864 | 5,713 | 555,272 | 0 | 1,490,016 |
| Catalogue | 15,495 | 69,193 | 432,832 | 0 | 779,000 |

Log: `/private/tmp/hgroup-ticket4-occurrence-configured-memory.log`. These are
whole-HSM compiled allocations, unlike the isolated kernel measurement above.
They do not resolve the earlier default-compiler failure or whole-turn timing.

The remaining standard player counts also pass through that same profiler
configuration. Six selected test nodes ran serially in one pytest process.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Selected | 25,802 | 6,087 | 387,176 | 0 | 1,490,552 |
| 3 | Selected | 28,019 | 6,092 | 456,168 | 0 | 1,500,776 |
| 4 | Selected | 28,088 | 5,709 | 484,888 | 0 | 1,484,984 |
| 2 | Catalogue | 13,429 | 28,213 | 284,048 | 0 | 786,048 |
| 3 | Catalogue | 14,648 | 42,076 | 347,456 | 0 | 786,760 |
| 4 | Catalogue | 14,517 | 55,401 | 376,352 | 0 | 774,712 |

Log: `/private/tmp/hgroup-ticket4-occurrence-standard-memory.log`. Every node
also checks persistent state against the strict 10,000-byte ceiling. These
results complete the configured allocation measurements for standard player
counts, but do not complete the resource criterion: default compilation and
the required synchronized timing workloads remain unresolved.

Both exact seed-3 CLI boundary commands were rerun after occurrence integration
and exited zero. A complete text diff against each literal-checkpoint report
shows only timing and allocation changes; all semantic presentation is equal.
Logs: `/private/tmp/hgroup-ticket4-occurrence-boundary18.log` and
`/private/tmp/hgroup-ticket4-occurrence-boundary19.log`. No capture was run.
The canonical-consumer source audit still holds: snapshot serialization reads
upstream evidence, capture reads the runtime snapshot, the protected comparator
uses the full typed key union, and profiler/live consumers read canonical facts.
All six focused seed-3 assertions passed in one serial pytest process; log
`/private/tmp/hgroup-ticket4-occurrence-seed3-tests.log`. The original-game and
canonical-output criterion is verified at this occurrence checkpoint. Future
semantic changes must preserve and revalidate these results.

## Historical prefixes with no later identity-dependent consumer

A new production-seam regression extends the two historical-prefix fixture
with fixed visible Finesse prerequisites: R2 then R3 supports R4, and Y2 then
Y3 supports Y4. Each earlier four-card prefix still admits 24 bijections, but
the later designated suppliers have no incidental prefix. The literal joint
frame is physically feasible. The existing traversal nevertheless counted
576 outcomes, exceeded 256, and cleared support. This is a source-representable
synthetic relation, not a claimed reachable replay. Red log:
`/private/tmp/hgroup-ticket4-earlier-prefix-red.log`.

The shared stage-dependency predicate now retains historical prefix outcomes
only when a later active stage has potential Prompt attempts. Fixed Play and
Finesse connectors depend on their required identity and consumed-card geometry,
not on incidental completed identities. Consumed geometry is identity-independent;
static attempt flags conservatively include cards later removed by that geometry.
Omission queries rebuild the same predicate from their own active stages. Live
prefixes keep their previous any-later-stage pairing because their separate
equivalence proof remains open. No additional solver or state was introduced.

The new regression passes with full expected support and no overflow; log
`/private/tmp/hgroup-ticket4-earlier-prefix-green.log`. Remaining earlier Prompt
dependencies, Route Cartesian choices, guards, and trusted-discard inference
are still unfinished. This change completes no additional whole acceptance
criterion on its own.

All nine cases in the single relevant `test_retained_prompt_prefix.py` file
passed after the change, including actual selected-update lifecycle cases,
overlapping-group rejection, and visible/removed original-card constraints.
Log: `/private/tmp/hgroup-ticket4-earlier-prefix-lifecycle.log`.
Independent review found no shape or dependency defect. The changed-size check
passed for 140 final-tree files against the fixed comparison revision, and
`git diff --check` was clean. Protected verification then exited 1 with the
accepted 8,762 baseline differences and zero replay errors. Its entire report
is byte-for-byte equal to the preceding occurrence-checkpoint report. Log:
`/private/tmp/hgroup-ticket4-earlier-prefix-verifier.log`. No protected files
were changed, and no new differences appeared.

Read-only parsing of the exact pre-occurrence default/configured selected
executable caches located concrete allocation contributors. The temporary
allocations match their logged 1,013,968 and 547,032 bytes exactly. The union
of temporary offsets attributed to `grounding_support.py` buffers of at least
512 bytes is 358,560 versus 79,440 bytes; actual tuple-root buffers occupy
90,312 versus 35,104 distinct bytes. These are overlapping allocation ranges,
not additive peaks or guaranteed possible savings. Default capacity-plane
intermediates explicitly occupy `[256,4]` uint32 arrays (4,096 bytes), while
the configured cut calculation's largest such buffers occupy 1,024 bytes.
The largest default response-loop tuple carries 1,246 pointers (9,968 bytes).

Exact cache paths and a reproducible parser recipe are preserved in
`/private/tmp/hgroup-ticket4-default-allocation-analysis.md`. No JAX backend,
compilation, or workload ran during that analysis. The first proposed source
experiment is sequential accumulation of the at-most-four capacity planes;
compiled savings and latency are unverified. A stronger proposed fixed
32-subset reduction is algebraically exact through AND feasibility and OR
forbidden-mask accumulation, but also remains unimplemented and unmeasured.

## User-requested verifier difference audit

The user challenged blanket acceptance of all 8,762 differences and asked to
continue the ticket checklist. A fresh count of every arrow row in the latest
protected report gives 6,884 required-field additions: 3,442 `duplicated` and
3,442 `note_identities`. Of 1,862 changed Trash rows, 1,845 exactly partition
old Trash into disjoint new Trash and new Duplicated. The remaining 17 Trash
rows and 16 other changed rows need semantic review; the old baseline alone
does not establish that these 33 rows are correct. They are field differences,
not necessarily 33 independent defects. Two Ticket 4 agents are reviewing the
Trash and other-result groups separately without changing protected artifacts.

The latest report is byte-for-byte equal to the preceding Ticket 4 report.
Against the original pre-Ticket-4 log, the only text difference is removal of
seven startup/cache warning lines; the entire semantic report is unchanged.
The focused-regression acceptance criterion remains unchecked. Earlier use of
the phrase "accepted baseline" must not be read as a completed semantic audit.

The pending default-compiler selected memory measurement completed at 911,152
temporary bytes, still above 700,000. Log:
`/private/tmp/hgroup-ticket4-capacity-planes-red.log`. The proposed capacity-plane
source experiment has not been implemented. Following the user's preference
for working behavior, further memory optimization is deferred while continuing
the correctness and inference work; the hard resource criterion remains open.

The user then clarified that fewer than 1,000 differences is NOT a hard gate.
The requirement is to read every complete `verify-hgroup` report and assess
each changed result against the original problems and decisions in session
`01a0f690-9a96-7df2-ae06-920546eb93d5`. The actual session transcript was located
and its original request, preference answers, and regression requirement reread.
It requires the smallest attributable changes, complete canonical facts, and
no protected-fixture or comparison edits. An unchanged baseline alone is not
semantic acceptance. No numeric threshold will replace this case review.

### Individual checks and the dead-focus correction

The pre-fix category audit checked all 3,442 affected cards and 6,884 added
fields, with zero invariant failures. Trash exactly matched grounded publicly
dead identities; Duplicated contained only grounded live identities. Notes
stayed within the first nonempty category in Good Touch → Duplicated → Trash
order, equalled nonempty Good Touch, and were empty when every category was
empty. The independent check includes established observed-Finesse identities
in positive support, as the canonical note calculation requires. Per-card
results are in `/private/tmp/hgroup-ticket4-category-row-audit.json`.

Of the changed Trash rows, 1,845 exactly partitioned the old set into disjoint
new Trash and Duplicated sets. The remaining 17 rows have plausible retained
identity explanations but lack complete compatible ordinary/absence witnesses
and remain semantically unverified. Source/spec review justified 14 of the
16 other changed rows: seven stricter known-playable flags, six related
independently known B4/Play fields, and one removed unsupported delayed Y2
interpretation. Exact locations and explanations are recorded in
`/private/tmp/hgroup-ticket4-verdict-difference-audit.md` and
`/private/tmp/hgroup-ticket4-trash-difference-audit.md`. The former report's
historical numeric-threshold sentence is superseded by the user's clarification.
These checks do not independently prove every Duplicated or Note result.

The two side-Bad-Touch changes required investigation. At seed 1, boundary 11,
Bob sees Cathy's focused W1 and side R1 already played. Cathy has not identified
the side as Trash. Her hypothetical useful Y1 focus cannot reserve a useful
copy when Bob knows the actual focus is dead. The canonical regression
`test_public_trash_focus_cannot_excuse_an_unknown_trash_side` first failed on
the missing side warning, with every replay and boundary precondition passing.

The shared `_redundant_clue_sides` calculation now requires its unique useful
focus identity to overlap the original observer-safe focus identities before
agreement across variants. This preserves recipient uncertainty and existing
Trash facts; it introduces no final-verdict gate or game-specific condition.
The red test now passes, as do six selected cases in `test_single_useful_clues`:
the valid duplicate-green-two clue, three invalid-focus cases, an alternative
useful identity, and side-Trash agreement across interpretations. Logs:
`/private/tmp/hgroup-ticket4-trash-focus-green.log` and
`/private/tmp/hgroup-ticket4-unique-focus-regressions.log`.

### Protected report after the correction

`uv run verify-hgroup` exited 1 with 8,803 differences and zero replay errors.
Log: `/private/tmp/hgroup-ticket4-focus-source-verifier.log`. Complete comparison
with the prior report found only two removed side-warning regressions and 43
added diagnostic rows: 31 side warnings and 12 Minimum Value checks. There are
no additional Follow/Violation or card-category changes. All 169 recorded
selected actions still Follow. All 3,442 per-card invariant checks passed again;
results: `/private/tmp/hgroup-ticket4-focus-source-category-audit.json`.

The 17 exceptional category rows now have ordinary and supplier-absence
assignments. Independent review checked all 45 logged assignments across 23
complete choices and 17 target queries against recorded identity domains,
target pinning, supplier exclusions, physical/useful capacities and minima,
occurrence factors, and visible-positive exclusion. Each target has at least
one compatible absence witness, without overflow. Thus the live identity is
not guaranteed Duplicated. This is evidence for these particular category
changes, not a general proof of the unfinished action-inference algorithm.

Both relevant suppliers have **strong positive** retained evidence, not weak
evidence. Bob card 7 retains all five rank-one identities; Emily card 33 retains
G3/B3. Their dead alternatives still consume physical capacity but no useful
copy. Bob's absence assignments use W1 at boundary 8, R1 at boundary 9, G1 at
boundary 10, and R1 at boundary 11. Emily's boundary-40 assignment uses G3 while
target card 44 is B3. Earlier temporary audit hypotheses describing these
suppliers as weak are superseded by the recorded evidence-kind check.
Exact per-target summary: `/private/tmp/hgroup-ticket4-17-category-witness-summary.json`.
Full logs: `/private/tmp/hgroup-ticket4-y1-witness-b8-v2.jsonl`,
`/private/tmp/hgroup-ticket4-y1-witness-b9-b11.jsonl`, and
`/private/tmp/hgroup-ticket4-b3-witness-b40.jsonl`.

All 31 new side warnings have individual explanations in
`/private/tmp/hgroup-ticket4-new-side-audit.md`: 25 publicly dead focus/side
pairs, two observer-impossible useful focus identities, three dead focuses
with visibly protected duplicate sides, and one dead focus with a possible
hidden duplicate supplier. Every side is newly touched and previously not
Known Trash; all clues were already rejected for a bad focus and are unselected.
For the last case (seed 2, boundary 15, action 11), Good Touch's documented
own-hand example explicitly rejects a clue when a clued own card **could**
duplicate its target. That side-warning predicate requires possible duplication,
unlike the universal proof required to classify an identity as Duplicated.

The 12 Minimum Value changes are individually recorded in
`/private/tmp/hgroup-ticket4-new-minimum-value-audit.md`. Each clue has a dead
focus and another live, newly touched side: W4 at seed 1 boundaries 27/31/33/34;
B2 at seed 2 boundaries 22/24/25; R5 at seed 2 boundaries 44/45/46; B3 at seed 3
boundaries 14/17. Removing the fictitious focus reservation preserves the live
side's independent value diagnostic. Every clue still violates; Early Game
availability separately requires Follow.

The complete current inventory is 6,884 required schema additions, 1,845 exact
Trash/Duplicated partitions, 17 witness-supported category corrections, 14
previously justified other fields, 31 side warnings, and 12 Minimum Value
checks. These total 8,803 individually classified differences. Criterion 4.35
is complete for this checkpoint; every subsequent verifier run still requires
review. Protected snapshots/comparator remain untouched and the command's
nonzero exit is reported unchanged.

## First trusted-discard inference through retained coverage

The motivating production-selected case was rerun on the current tree and
failed exactly at Bob's unchanged `{R2,G2}` Save mask. Original Follow remained
true and overflow false. The compact coverage implementation then made that
same test pass: Save, Good Touch, and compact notes narrow to R2; Duplicated
clears after the other copy leaves; no Prompt, Finesse, or ready response is
created. Criterion 4.08 is verified. Logs:
`/private/tmp/hgroup-ticket4-discard-current-red.log` and
`/private/tmp/hgroup-ticket4-discard-first-green.log`.

The [retained-coverage derivation](hgroup-ticket4-retained-coverage.md) records
the exact first-fragment premises, encoding, physical removal bound, common
grounding integration, lifecycle, and remaining limitations. It is not the
complete actor predicate or a substitute for the outstanding relationships.
Review also identified a missing retained-relation gate in restricted semantic
queries and a zero-length synthetic storage case; both need their own focused
production tests before those wider criteria can be completed.

Protected verification after this implementation exited 1 with 8,803 differences
and zero replay errors. The **entire** report is byte-for-byte identical to the
preceding individually reviewed report. All 3,442 card-category checks were
rerun and passed; the prior 17 witness proofs and 43 diagnostic explanations
therefore still cover exactly the reported rows. No new difference was accepted
merely because a total count matched. Logs:
`/private/tmp/hgroup-ticket4-discard-clause-verifier.log` and
`/private/tmp/hgroup-ticket4-discard-clause-category-audit.json`.

The next production test exposed the restricted-query gap rather than merely
testing marginals. Bob kept two R2/G2 suppliers after Alice's trusted discard,
but his rank-three clue to Alice lacked delayed R3. All original-trust and
ambiguous-marginal preconditions passed. Adding observer-scoped retained-clause
membership to `semantic_queries.conditional_query_mask` made that exact case
pass; query-coordinate and observer-scope review found no further defect.
Logs: `/private/tmp/hgroup-ticket4-discard-or-connection-red.log` and
`/private/tmp/hgroup-ticket4-discard-or-connection-green.log`.

All three focused discard cases subsequently passed, including a real G2 play
that resolves the other original supplier to R2 without transferring evidence
to the draw. This verifies the multiple-supplier checkpoint 4.10.
Log: `/private/tmp/hgroup-ticket4-discard-three-cases.log`.

After the restricted-query correction, protected verification again exited 1
with 8,803 differences and zero replay errors. The complete report is byte-for-byte
identical to the preceding reviewed report; all 3,442 card records were checked
again with zero failed invariants. The individual 17 category witnesses and
14 prior other-field, 31 side-warning, and 12 Minimum Value explanations still
match every exception. No new difference or selected-action regression appears.
Logs: `/private/tmp/hgroup-ticket4-query-gate-verifier.log` and
`/private/tmp/hgroup-ticket4-query-gate-category-audit.json`.

The matching-source lifecycle test also passes: Bob plays the original R2,
satisfying the retained OR; physical R2 exhaustion leaves the other original
supplier G2, and the new draw inherits no evidence. This complements the G2
reveal that narrows the surviving supplier to R2, completing checkpoint 4.18
for the current relationship grammar. Log:
`/private/tmp/hgroup-ticket4-satisfied-discard-clause.log`.

The targeted persistent-state test passes with retained coverage included:
2/3/4/5-player states occupy 6,268/6,673/6,690/7,094 bytes per game. The exact
expected byte table was updated for the new records, retaining the independent
strict 10,000-byte ceiling. No temporary-buffer or runtime claim follows from
this storage measurement. Log:
`/private/tmp/hgroup-ticket4-coverage-persistent-size.log`.

The visible-competing-supplier production test passes. Alice discards one of
two known R1s while retaining another positively supported R1 visible to Bob.
Bob's full semantic support remains R1/G1 before and after the discard; his
preferred G1 note does not falsely stand in for the complete supported set.
The draw is physically controlled to R2 so the third R1 remains possible.
This verifies one competing-explanation case, while the full 4.09 predicate
remains open. Log: `/private/tmp/hgroup-ticket4-competing-source.log`.

The subsequent two-case Chop regression also passes. Alice's negative-clue-known
R2 is unpromised and sits on positional Chop. If Bob actually holds R2, it is
Known Trash; if Bob holds G2, ordinary Chop independently justifies the same
discard. Both original classifications Follow and both resulting Bob states
retain complete R2/G2 semantic support, Save, and Good Touch. Together with the
visible competing supplier, this verifies checkpoint 4.09 for the implemented
necessary-condition fragment. The full predicate and actor elimination remain
separate unchecked criteria. Log: `/private/tmp/hgroup-ticket4-competing-chop.log`.

All four selected `test_other_actions_preserve_observer_prompts` cases pass after
the public-transition shape extension. Log:
`/private/tmp/hgroup-ticket4-public-transition-regression.log`.

The [restricted equality derivation](hgroup-ticket4-discard-equality.md) specifies
the next operator and a physically consistent production fixture. It distinguishes
necessary inference from full predicate equivalence, explicitly requires actor
nonemptiness, and documents the multiple-earlier-slot and multi-card reveal
limitations. Equality is not implemented or verified; criterion 4.11 remains open.

## Discard-order equality checkpoint

The production equality test first failed at the missing joint consequence:
after Alice's trusted later B1 discard, Bob retained both R1/G1 marginals but
neither card was established Duplicated. Pair equality now uses the same packed
record format and occurrence solver, with no persistent byte increase. The
same test passes: both marginals remain R1/G1, both identities are duplicated,
and a subsequent real R1 play identifies the other original card as R1/Trash.
The replacement draw inherits neither identity evidence nor a Prompt/Finesse.
This verifies criterion 4.11. Logs:
`/private/tmp/hgroup-ticket4-discard-equality-red.log` and
`/private/tmp/hgroup-ticket4-discard-equality-green.log`.

Independent source review found no soundness defect in the restricted necessary
inference or codec lifecycle. The implementation checks every live receiving
SELF interpretation, uses only receiver-visible actor cards for its existence
certificate, and preserves the original live-coverage gates. Documentation now
states the actual pair premise: public literal intersected with shared direct
constraints, which can be narrower than the public literal mask alone. General
actor elimination and the full predicate remain unverified and unchecked.

The mixed-source negative control passes: Alice can see positive R1 and G1,
so her earlier R1/G1 is known discardable and the later B1 discard violates.
The selected update preserves that violation, advances the physical discard
and draw, and leaves Bob's two R1/G1 possibilities without inferred equality.
All nine cases in `test_discard_inference.py` pass after the shared trust and
relationship changes, including the earlier coverage and competing-reason
cases. Log: `/private/tmp/hgroup-ticket4-equality-discard-regressions.log`.

Protected verification after equality exited 1 with 8,803 differences and zero
replay errors. The entire report is byte-for-byte identical to the previously
reviewed restricted-query report. Rechecking all 3,442 changed card records
finds no failed category invariant; every prior individual category witness
and diagnostic explanation still matches. There are no new snapshot changes
or selected-action verdict differences. Logs:
`/private/tmp/hgroup-ticket4-equality-verifier.log` and
`/private/tmp/hgroup-ticket4-equality-category-audit.json`.

The equality test with an unrelated shared strong R3 fact first failed at the
same missing-equality assertion. The global no-strong-facts restriction was
unnecessary: the receiver SELF certificate already includes all strong useful
loads, omission only relaxes the earlier card's own constraints, and either
weak or strong independent sources defeat an absence witness. Removing that
restriction makes the new case pass. All ten focused discard-inference cases
now pass, including both equality variants and the violating control. Logs:
`/private/tmp/hgroup-ticket4-equality-strong-red.log` and
`/private/tmp/hgroup-ticket4-equality-strong-regressions.log`.

The [cross-identity frontier derivation](hgroup-ticket4-cross-identity-frontier.md)
proves binary NAND storage closure and gives a concrete forbidden-mask DP
summary with a 125-state bound for five affected cards of at most five values.
It accounts separately for physical-only neighbors and shows a 125-state
fixed-order example. This is an algorithm design, not an implemented solver,
reachable-history proof, full actor-elimination closure, or resource result.

Protected verification after removing the unnecessary strong-fact restriction
also exited 1 with 8,803 differences and zero replay errors. Its entire report
is byte-identical to the reviewed equality report. The repeated per-card audit
checks all 3,442 card records and 6,884 added fields, with no failed invariant;
the same 17 nonpartition witnesses and individually justified action diagnostics
remain applicable. Protected source and approved fixture diffs remain empty.
Logs: `/private/tmp/hgroup-ticket4-equality-strong-verifier.log` and
`/private/tmp/hgroup-ticket4-equality-strong-category-audit.json`.

## Atomic relationship allocation checkpoint

Production selected-turn regressions with zero- and one-record banks first
failed at empty-axis indexing and accidental expansion to the normal 50-record
bank. Empty-bank insertion now reports failure only for enabled receivers;
empty banks contribute neutral occurrence factors without tracing an invalid
gather. Reset preparation clears records within the caller's existing shape.
Both cases pass after correcting a test assertion that treated the engine's
deck-size vector as a scalar. They preserve Bob's full R2/G2 Save and touch,
leave the relationship bank unchanged, report overflow without Follow/Violation,
and still perform the real discard, draw, and stable-card movement. No partial
R2-only inference is published. Logs: `/private/tmp/hgroup-ticket4-atomic-red.log`
and `/private/tmp/hgroup-ticket4-atomic-green-corrected.log`.
Both additional controls pass. A nonempty prior R1 relationship survives the
failed insertion, and the entire resulting HSM and physical state match the
frozen-evidence public-lifecycle control. A genuine violating discard with an
empty bank preserves its violation, publishes no inference, and does not set
overflow. All fourteen cases in the focused discard-inference file pass:
`/private/tmp/hgroup-ticket4-atomic-discard-regressions.log`.
Criterion 4.20 is complete; the full current-ticket view was printed immediately
after marking it. Ticket 4 now has 20 of 56 criteria complete; Ticket 5 is untouched.

Protected verification after the allocation fix exited 1: 8,803 differences,
zero replay errors. The complete report is byte-identical to the reviewed
strong-equality report. The repeated audit covers all 3,442 changed cards and
6,884 added fields with zero failed invariants; the same 17 category witnesses,
31 side-warning explanations, and 12 minimum-value explanations were reviewed
again and remain applicable. No new action or category differences appeared.
Logs: `/private/tmp/hgroup-ticket4-atomic-verifier.log` and
`/private/tmp/hgroup-ticket4-atomic-category-audit.json`.

The complete-tree changed-size check passes for all 146 files against
`92d21eab27306766ecbbb15759fffa30a67d9b66`; whitespace checks and protected-path
diffs are clean. HEAD remains that same revision after the user-requested soft
reset; no subsequent commit or further reset was made.

## Cross-identity discard checkpoint

The new selected-step case first failed because unchanged marginals still
permitted the excluded R1/G1 pair. The retained NAND codec and exact residual
signature solver now preserve that negative relationship jointly with copy
constraints. After a real R1 reveal, the remaining original source becomes
R1/Y1; the replacement draw inherits no evidence or response role. All fifteen
repository discard-inference cases pass after integration, including equality,
competing reasons, source removal, and synthetic atomic allocation failures.
Log: `/private/tmp/hgroup-ticket4-nand-all.log`. Criterion 4.12 is complete.
Protected replay/report checkpoints 4.33–4.35 have been reopened for this change.

Independent frozen-copy queries passed 24 complete-assignment oracle cases.
Exact skips for unreachable tiles and empty identity transitions reduced the
ten-slot query from 121–128 ms to 16–18 ms. Compiled temporaries are 556,720
bytes, arguments 2,575, outputs 75, and aliases zero. These are single-query CPU
measurements, not full HSM resource or GPU certification. Logs:
`/private/tmp/hgroup-ticket4-isolated/oracle-five.log` and
`/private/tmp/hgroup-ticket4-isolated/empty-identity-green.log`.
The frozen production selected regression also passed before integration.
Six-boundary checkpointing subsequently passed the extended repository oracle
cases in an isolated copy and was integrated. The ten-slot query's compiled
temporary buffer fell to 392,784 bytes; arguments, outputs, and aliases remained
2,575 / 75 / 0 bytes. Calls took 28–32 ms after the additional forward sweep.
Logs: `/private/tmp/hgroup-ticket4-checkpoint/oracle.log` and `resources.log`.
The five-player selected-step allocation check fails: 1,021,776 temporary bytes,
31,464 argument bytes, 7,321 output bytes, zero aliases, and 2,228,624 generated
code bytes. The hard temporary ceiling remains unmet. Log:
`/private/tmp/hgroup-ticket4-checkpoint/selected-memory.log`.
Protected verification after integration is running in
`/private/tmp/hgroup-ticket4-nand-verifier.log`; its result is not yet reviewed.
