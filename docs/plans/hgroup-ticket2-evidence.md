# Ticket 2 implementation evidence

Status: complete. Main functionality and all five functional criteria were
completed before the regression, speed, cold-compilation, and memory acceptance
phase. All remaining gates now pass or satisfy the explicit timing allowance.
The ordering
and accepted timing allowances are recorded in `hgroup-goal-objective.md`.
At this ticket's completion checkpoint, Ticket 1 was complete and Ticket 3
had not started. Subsequent Ticket-3 work is recorded in its own evidence file.

## Focused TDD results

- `test_redundancy_projection.py::test_weak_positive_duplicates_are_symmetrically_redundant`:
  observed RED with ordinary support `[1, 1, 4]` and incorrect absence support
  `[1, 1, 4]`; GREEN after shared identity-exclusion coverage, with absence
  `[0, 0, 4]` and no overflow. Both duplicate targets are checked.
- `test_profiler_save_focus.py::test_double_chop_twos_allow_clean_and_side_bad_saves`:
  observed RED because an accepted bad-side Save stored no positive facts.
  GREEN after retaining recipient-compatible weak positive information.
  Stable cards 10 and 11 retain positive rank-two information including Y2
  and R2 respectively; all original classification and Save assertions pass.
  This completes Ticket 2 criterion 5.
- `test_weak_positive_visibility.py`:
  compatible-mask control passed; contradicted visible weak fact failed as
  expected because Alice's interpretation incorrectly remained active.
  GREEN (2 cases) after shared visible-fact validation. Weak restrictions now
  must agree with visible cards, while only strong guarantees consume useful
  capacity. Other observers remain active.
- `test_redundancy_projection.py::test_positive_coverage_matches_independent_assignments`:
  5 cases pass: weak ambiguity, sole weak source, mixed-strength duplicates,
  weak coverage with retained guards, and strong collective coverage.
- `test_redundancy_projection.py::test_redundancy_support_matches_complete_assignments`:
  all 13 existing oracle cases pass, including target omission, physical
  exhaustion, Prompt groups, retained guards, and correlated strong support.
- `test_redundancy_projection.py::test_weak_coverage_unions_absence_across_complete_finesse_choices`:
  all 3 cases pass. One branch forces a weak duplicate, another permits a sole
  positive copy, and their union preserves absence support to veto Trash.
- `test_copy_grounding.py::test_ambiguous_secured_cards_make_an_unpromised_copy_trash`:
  the existing actual `{R2,Y2}` collective-deduction test passes. Together with
  the independent owner-query cases above, this completes Ticket 2 criterion 4.
- `test_weak_positive_discard.py`: both classifier cases pass. Exact duplicate
  R3 permits the clued non-Chop discard; `{R3,B3}` retains both positive
  identities, reports only R3 as Trash, and rejects the discard. This completes
  Ticket 2 criterion 3.
- `test_weak_positive_lifecycle.py`: all 4 real engine-transition cases pass,
  covering both survivor owners and discard/play departures after hand
  movement. Stable IDs and positive evidence survive shifting; discarding
  either duplicate restores the survivor's usefulness, while playing either
  leaves public Trash and retires obsolete positives. Departed records are
  removed and replacement draws inherit no facts. The seed-3 reproduction below
  confirms the named Bob/Cathy pair and completes criterion 2.

Logs are in ignored `outputs/hgroup-ticket2/`. Heavy test processes run
sequentially, with one relevant file or selected nodes per process.

## Shared semantics

`identity_coverage.exclusion_domains` prepares both Good Touch coverage and
target-relative absence questions. Weak sources refine the established
strong-copy residual result. The calculation pins each queried identity,
excludes it from other independent positive sources, and checks a complete
assignment with existing physical and useful-copy constraints. Grouped
support performs this comparison within each complete choice before union.
Visible weak copies also veto absence. No persistent winner or matching
state is added.

`clue_promises` retains the original clean branch and its strong guarantees.
Accepted bad-side meanings retain the recipient's semantic and literal
support, retaining a weak fact only when that support already excludes public
obsolete identities. It does not subtract convention Trash. The same masks
and strengths feed prospective and committed records.

ADR 0029 documents the distinction and complete-explanation redundancy rule.

## Consumer audit

- `card_notes.condition_card_notes` projects positive meanings and Trash
  independently, so both can coexist without renderer inference.
- `trash_semantics.known_trash_by_slot` requires nonempty supported identities
  entirely contained in Trash. `known_trash_for_subject` requires that result
  across every active actor interpretation.
- `discard_semantics` separately permits Chop; the focused conditional test
  therefore uses an already-clued non-Chop card to isolate Trash permission.
- `play_semantics` keeps supported identities, positive meanings, readiness,
  and current Trash as separate inputs.
- `hand_geometry` derives Chop from occupied cards and literal clue markers.
- `save_semantics` continues using current usefulness and Known Trash for new
  Save decisions; retained positive evidence does not grant new protection.
- `selected_update._advance_public_registry` already removes departed stable
  cards and publicly obsolete evidence. Lifecycle tests use real engine
  transitions, without a discard restoration hook.

## Exact seed-3 reproduction

Both requested CLI prefixes completed without capacity overflow.
`boundary-18.json` has an identical canonical snapshot to the pre-Ticket-2
`before-boundary-18.json`. Action 40 still follows despite its failed Good
Touch check and retains its W3 Play/B3 Critical Save meanings.

At boundary 19, Bob's slot 0 retains Good Touch W3/B3. Slots 1 and 3 retain
Good Touch R3/G3/W3/B3 together with Trash R3, and neither becomes Known
Trash. Cathy's slot 2 retains Good Touch R3 and Play R3, while gaining Trash
R3 alongside its existing public R2 Trash. This completes criteria 1 and 2.
The snapshots are `outputs/hgroup-ticket2/boundary-18.json` and
`outputs/hgroup-ticket2/boundary-19.json`.

Emily's incorrect W2 Finesse remains at boundary 19, as expected before the
separate, still-unstarted Ticket 3.

## Acceptance gates in progress

- `uv run verify-hgroup`: PASS, 4 games, 0 differences, 0 replay errors.
  Protected verifier and approved-fixture paths have no changes. Criterion 7
  is complete. Log: `outputs/hgroup-ticket2/verify-hgroup.log`.
- The changed-size check initially found `_prepare_omitted_owner` at 54 code
  lines. Extracting the coherent target geometry/eligibility preparation
  brought it to 50 without changing its expressions. The complete-tree check
  now passes for 30 files against the fixed baseline. Four focused
  post-extraction oracle cases pass; read-only source/style reviews found no
  blockers. Payload documentation consistently distinguishes positive evidence
  from useful-copy guarantees. Criterion 11 is complete.
- `test_giver_supplier_variants.py`: all 9 cases pass.
- The Save public-path regression found an actual defect: subtracting public
  Trash from weak recipient possibilities converted `{R1,R2,R3,R4,R5}` into
  an unsupported useful-only `{R2,R3,R4,R5}` fact on an already-played side R1.
  `test_save_exception_agrees_across_public_paths_without_promising_side_trash`
  failed; `test_save_exception_cannot_cross_actor_interpretations` passed.
  Fixed by retaining a weak fact only when recipient/group support already
  excludes all public-Trash alternatives, without a giver-private identity gate.
  The formerly failing public-side Save and the required double-two bad-side
  Save both pass together after the fix. No test assertions were weakened.
  Log: `outputs/hgroup-ticket2/public-obsolete-green.log`. The size check still
  passes for all 30 files. Seed-3 and approved verification were repeated
  after this semantic correction, with the successful results below.
- The corrected seed-3 boundary-19 snapshot is identical to the first successful
  Ticket-2 reproduction, with no overflow (`boundary-19-final.json`).

The requirement-driven scope totals **69 distinct passing tests**. In addition
to the functional cases above, the final sequential regression queue passed:

| Scope | Cases |
| --- | ---: |
| Actor-interpretation discard agreement | 1 |
| Strong residual redundancy and literal reuse | 2 |
| Target's own Prompt omission | 1 |
| Good Touch play safety across identities/variants | 9 |
| Complete conditional overflow publication | 1 |
| Prospective touch strength | 2 |
| Conditional side meanings and atomic capacity | 4 |
| Canonical snapshot contracts | 5 |
| Real seed-3 live snapshot/notes/actions | 1 |

The fixed baseline and Ticket-1 evidence record the prior unchanged contracts.
No surrounding assertion was skipped or weakened. This is scoped
requirement-driven coverage, not an aggregate repository suite. Criteria 6 and
8 are complete. Incomplete weak-positive traversal is handled by the existing
shared completion/overflow path; the weak-positive cases themselves do not
deliberately trigger overflow.

## Final verifier and fresh cold measurement

The final `uv run verify-hgroup` also passes all 4 games unchanged, with zero
differences and replay errors (`verify-hgroup-final.log`).

The fresh-cache boundary-19 run used
`JAX_COMPILATION_CACHE_DIR=/private/tmp/hgroup-ticket2-cold.O70nFv`, created
empty by `mktemp`, and `JAX_ENABLE_COMPILATION_CACHE=true`. It recorded zero
hits from 237 eligible compilations, with no concurrent heavy workload.

| Measurement | Result |
| --- | ---: |
| Combined cold compilation | 39.136582 seconds |
| Persistent state/game | 5,110 bytes |
| Selected temporary buffers/game | 556,032 bytes |
| Catalogue temporary buffers/game | 429,720 bytes |
| Boundary-19 catalogue call | 27.517 ms |
| Existing capacity overflow | False |

Cold compilation satisfies the user's approximately-40-second allowance;
all memory limits pass. Criterion 10 is complete. Logs and canonical JSON are
`cold-boundary-19.log` and `cold-boundary-19.json`.

## Complete selected and catalogue timing

Each seed ran separately with `uv run hsm-profiler --num-players 5 --num-games 1
--seed X`, sequentially without other heavy work. All individual durations are
retained in `seed-X.json`; stdout is in `seed-X.log`.

| Seed | Turns | Selected maximum (ms) | Catalogue maximum (ms) |
| ---: | ---: | ---: | ---: |
| 0 | 53 | 4.512 | 17.682 |
| 1 | 51 | 6.182 | 17.162 |
| 2 | 55 | 8.764 | 16.740 |
| 3 | 56 | 10.740 | 19.843 |
| 4 | 55 | 5.161 | 26.368 |
| 5 | 54 | 5.428 | 16.044 |
| 6 | 52 | 26.284 | 35.978 |
| 7 | 53 | 9.660 | 20.512 |
| 8 | 54 | 11.072 | 21.501 |
| 9 | 54 | 8.557 | 17.143 |

All 537 selected turns are below 30 ms. Three of the 537 catalogue calls exceed
30 ms: seed 6 boundaries 7, 8, and 9 measured 34.803, 35.978, and 33.282 ms.
These rare calls satisfy the user's approximately-40-ms allowance, without
claiming they meet the original 30-ms target. All other catalogue calls are
below 30 ms.

`scripts/measure_hgroup_catalogue.py` completed all ten terminal games and
verified selected/catalogue verdict parity at every boundary, with no overflow.
Persistent and temporary allocation maxima stayed at the cold-run values.
Individual samples are in `catalogue-sweep.jsonl`; compact summaries are in
`selected-summary.json` and `catalogue-summary.json`. The sweep's stdout also
includes runtime messages; parse its lines beginning with `{` as JSON records.

Final changed-size check: PASS, 30 changed/untracked files against the fixed
baseline. Whitespace and protected-path checks are clean. All Ticket-2 agents
have completed. Criteria 9 and 12 are complete; Ticket 3 may now begin.
