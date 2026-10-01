# Ticket 1 evidence

Baseline revision: `f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`.
The master acceptance checklist is in `hgroup-goal-objective.md` and records
each verified criterion. The user accepts cold compilation around 40 seconds
and rare turns around 40 ms while aiming for under 30 ms; all measurements and
strict memory limits still apply.

## Baseline

- `uv sync`: passed; 156 packages resolved, 132 checked.
- `uv run python -c "import jax; print('JAX:', jax.__version__)"`: JAX 0.4.33.
- `uv run pytest tests/src/rl/conventions/h_group/test_promise_ledger.py -q`:
  four failures in the parametrized
  `test_prepared_supplier_geometry_keeps_original_hand_position_bits`.
  Log: `outputs/hgroup-ticket1/baseline-promise-ledger.log`.
- `uv run verify-hgroup`: **PASS**, 4 games, 0 differences, 0 replay errors.
  Log: `outputs/hgroup-ticket1/baseline-verify.log`.

## Implemented slices

- Post-change `uv run verify-hgroup`: **PASS**, 4 games, 0 differences,
  0 replay errors. Log: `outputs/hgroup-ticket1/verify-after-strength.log`.
  Protected verifier and approved-fixture paths have no git diff.
- Mixed-strength insertion/projection: observed RED (unsupported strength
  argument), then GREEN. Equal card/mask facts deduplicate only at equal
  strength; three memberships retain identical positive information while
  only the strong membership reserves a useful copy.
- Initialization, padding, reclamation, and reuse: observed RED (padding
  defaulted to weak), then GREEN with strong empty-row defaults.
- Prospective/temporary/committed evidence: observed RED (prospective masks
  could not receive strength), then GREEN. The production projection carries
  strengths through matching and insertion and continues emitting only strong
  facts for this ticket.
- `test_good_touch_strength.py`: 3 tests passed.
- `test_good_touch_strength_lifecycle.py`: 9 tests passed, including public
  selected reset, insertion atomicity, omitted-target projection, and cache keys.
- `test_promise_ledger.py`: all 24 tests passed after restoring candidate-window
  behavior and adding the new strong default to its direct fixture.
- `test_query_feasibility.py`: 12 tests passed after updating its direct
  prospective-query fixture to provide explicit strong evidence. The first
  post-change run found the two missing-argument errors before this update.
- `test_clue_strength_insertion.py`: passed through actual preparation and
  group insertion, including observer-specific side guarantees and unchanged
  focus Play commitments, notes, and readiness.
- `test_prospective_touch_strength.py`: both alternative orders passed through
  complete prospective matching. Equal side masks with different strengths
  retain only the compatible focus explanation; a duplicate strong commitment
  cannot borrow feasibility from the weak alternative.
- `test_ordinary_meaning_support.py`: six cases failed on both the extracted
  fixed baseline and current source because the existing fixture omitted
  `action_kind` and `program`. Adding the real clue kind and `program=None`
  repaired the fixture without changing any oracle or assertion; all six pass.
  Logs: `ordinary-baseline.log`, `ordinary-before.log`, `ordinary-green.log`.
- `test_conditional_side_touches.py`: the selected focus/side relationship node
  and all three distinct-fact capacity/atomic-advancement cases passed (4 total).
  Existing assertion values remain unchanged. Log: `conditional-side-touches.log`.
- Initial changed-size check passed for 14 files; final-tree recheck remains
  recorded as an intermediate result. The final check passed for all 19
  changed/untracked files against the fixed revision; `git diff --check` passed.
- `test_profiler_snapshot.py`: five selected contract tests passed, covering
  formatting independence, complete catalogues, explicit empty meanings,
  narrow-classifier parity/read-only behavior, and explicit explanations.
- `test_hidden_duplicate_notes.py::test_seed_three_red_finesse_keeps_cathys_original_focus`:
  passed through the real seed-3 runtime and live notes/action adapters.
  Log: `live-snapshot-parity.log`.

The requirement-driven regression scope totals **67 passing tests**, plus all
four approved games and selected/catalogue parity at all 537 corpus boundaries.
Each HSM/profiler test process selected one relevant file or nodes from that
file, and all heavy workloads ran sequentially. This is the requested contract
coverage, not a claim to have run every repository test. The baseline's four
ledger failures and six ordinary-fixture failures have been resolved without
changing their expected assertions. There are no unresolved observed failures.

The four ledger failures are present at the baseline revision. Its historical
diff replaces positional candidate windows with `retained_candidates` at two
ledger call sites. That helper excludes negative card IDs, losing the absent
hand positions explicitly retained by the ledger geometry. Expected bitsets
36 and 37 become 0 and 1. Restore positional windows in the ledger while
retaining nonnegative eligibility checks for other consumers. Keep the tests'
existing expectations.

## Test seams

The requested implementation and criteria authorize tests at record insertion
and preparation, prospective clue projection and committed advancement,
initialization and pruning, temporary query banks, cache validity, and the
canonical snapshot. New tests proceed one slice at a time with observed failure
before implementation. Resource-heavy processes run sequentially.

## Design audit

The compact Good Touch strength field adds one boolean per existing fact row.
Empty and padded rows must default to strong evidence so existing direct-array
fixtures retain their behavior. Deduplication compares strength as well as
card and mask; reuse overwrites strength. Positive restrictions and notes apply
regardless of strength; useful-copy commitments use only strong evidence.
Route guarantees stay unchanged. Production clue evidence remains strong in
Ticket 1.

Prospective group collapsing must compare masks and strengths together.
Temporary records and committed insertion receive the same evidence.
Grouped query cache equality already checks every shared HSMState field;
prepared promise reuse requires strength to remain unchanged with the other
record fields. Tree-based reset, slicing, and rollback carry the new field.

## Canonical snapshot audit

`semantic_model.py` supplies evidence from the shared classification operation.
`hsm_profiler/snapshot.py` projects complete convention results;
`capture.py` obtains each boundary through `runtime.snapshot()`.
The protected verifier compares complete recursive values, key unions, exact
types, and ordered arrays. Profiler boundary presentation and the live report
bridge, notes, and actions consume the snapshot. No changes to those semantic
reporting paths were changed for Ticket 1. The approved verifier, five snapshot
contract tests, and real seed-3 live-adapter regression validate this path.

## Measurement requirements

Save profiler stdout as well as JSON: structured reports omit the performance
appendix containing executable buffer allocations and combined compilation
wall time. Compute rollout maxima from each `timed_turns` duration rather than
the summary mean. A boundary report measures catalogue duration and both
executables' buffers. Selected and catalogue compilations overlap, so use
the measured combined wall time instead of adding their durations.

Normal cache writes under the default home-directory JAX cache are disallowed
by this session's filesystem profile. Subsequent runs should explicitly select
a writable cache directory. Cold measurements must instead use a fresh empty
directory with caching enabled. Never treat a cache warning as evidence of a
valid cold measurement.

## First post-change cold boundary measurement

Command: `uv run hsm-profiler --inspect-boundary --preset-actions
43,29,12,5,4,47,0,2,29,4,0,0,2,17,21,13,7,7,40 --num-players 5 --seed 3
--turn 19 --json-output outputs/hgroup-ticket1/cold-boundary-19.json`.

The fresh process used `JAX_ENABLE_COMPILATION_CACHE=true` and a newly created,
empty `JAX_COMPILATION_CACHE_DIR=/private/tmp/hgroup-ticket1-cold.sv120S`.
The report recorded zero cache hits from 237 eligible compilations.
No concurrent heavy workload ran. Full stdout is retained in
`outputs/hgroup-ticket1/cold-boundary-19.log`.

| Measurement | Result |
| --- | ---: |
| Persistent state per game | 5,110 bytes |
| Selected temporary buffers | 553,936 bytes |
| Catalogue temporary buffers | 427,368 bytes |
| Combined cold compilation | 41.889385 seconds |
| Boundary-19 catalogue call | 24.947 ms |
| Existing capacity overflow | False |

All measured memory limits pass. Cold compilation exceeds 30 seconds and is
approximately unchanged from the objective's earlier 42-second baseline.
The user explicitly accepted the result: "accept around 40 seconds, but keep it
close to that or less." This measurement satisfies the amended cold gate;
future measurements must remain around 40 seconds or less. Individual-turn
seed 0–9 measurements and complete catalogue coverage are recorded below.

## Selected rollout timing

Each command was a separate sequential process, with no concurrent heavy work:
`uv run hsm-profiler --num-players 5 --num-games 1 --seed X --json-output
outputs/hgroup-ticket1/seed-X.json`. Warm runs used the measured cold run's
writable cache. Stdout is retained separately as `seed-X.log`.

| Seed | Turns | Maximum individual HSM turn (ms) | Peak turn |
| ---: | ---: | ---: | ---: |
| 0 | 53 | 4.851 | 22 |
| 1 | 51 | 6.346 | 7 |
| 2 | 55 | 11.634 | 5 |
| 3 | 56 | 11.267 | 10 |
| 4 | 55 | 5.306 | 11 |
| 5 | 54 | 5.419 | 44 |
| 6 | 52 | 26.352 | 8 |
| 7 | 53 | 9.829 | 3 |
| 8 | 54 | 11.889 | 14 |
| 9 | 54 | 7.065 | 31 |

All 537 timed turns are below 30 ms. Every run reports zero capacity overflows
and 5,110 persistent bytes/game. Exact values are in
`outputs/hgroup-ticket1/selected-summary.json`. Catalogue timing remains a
separate requirement; the selected timing results do not establish that gate.

## Complete catalogue sweep

`uv run python scripts/measure_hgroup_catalogue.py` inspected all 537 decision
boundaries across the ten complete games, sequentially. Every catalogue
verdict agreed with the subsequent selected action. All games reached terminal
without overflow; persistent and executable temporary allocations remained
identical to the cold measurement. Full samples are in
`outputs/hgroup-ticket1/catalogue-all-seeds.jsonl`.

Catalogue maxima in milliseconds, seeds 0–9 respectively:
17.810, 17.382, 16.806, 20.295, 26.411, 16.561, **40.920**, 21.333, 21.766,
18.078. Seed 6 boundaries 7, 8, and 9 measured 36.732, 37.986, and 40.920 ms.
The user explicitly accepted these rare outliers: aim for under 30 ms, but a
very small number of turns around 40 ms must not block progress. This completes
the amended timing criterion without concealing the three calls above 30 ms.

An isolated reproduction of seed 6 boundary 9 used the exact prefix
`43,10,7,34,12,47,31,47,0`. A separate extraction of the fixed baseline under
`/private/tmp/hgroup-ticket1-baseline.bhaOnk` imported independently through
`PYTHONPATH` and measured 33.829 ms. The current source measured 34.266 ms in
the same isolated CLI inspection. Logs and JSON are retained as
`baseline-seed6-boundary9` and `current-seed6-boundary9` under the output
directory. The original sweep maximum is retained, not replaced by the faster
isolated sample. The user's timing clarification explicitly accepts this
catalogue result and is recorded in the master objective.
