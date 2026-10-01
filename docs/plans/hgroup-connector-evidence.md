# Exact connector inference evidence

Objective: implement the single ticket in the user attachment
`731342dd-dfb3-453e-abcc-2500993dbc28/goal-objective.md`.
The attachment explicitly restores the preceding goal's soft timing acceptance:
aim below 30 ms, accept very few calls around 40 ms, and keep fresh cold
compilation near 40 seconds or below. State and buffer targets remain 6,000 and
600,000 bytes/game. Measurements are required; these targets are not evidence.

## Implementation and TDD

- The first exact seed-3 replay failed because Good Touch was `[W2, B2]` rather
  than `[W2]` after action 40. JAX version was checked: 0.4.33.
- Observer-wide child selection fixed the final identity but exposed an earlier
  error: action 13 at turn 16 removed Emily's B2 interpretation. Her possible
  clued R2 globally vetoed Bob's recognizable blind R2 response.
- The shared connection resolver now retains possible clued attempts per owner
  and excludes only that owner's blind response. Proven clued suppliers retain
  their global precedence. This follows `docs/h-group/finesse.md`'s same-owner
  Prompt-before-Finesse rule.
- The exact replay test passes with W2/B2 before action 40, W2 afterward, no
  blind W2, a following ordinary play, and Bob's own W3/B3 uncertainty intact.
  Emily's duplicate R3 Trash returns without losing positive meanings.
- Three mixed-game insertion cases pass, covering supported children, another
  observer's fallback, inactive rows, unaccepted actions, and violating clues.
- Five selected `test_semantic_examples.py` cases pass: literal-only fallback,
  accepted violating clues and literal elimination, recipient contradiction,
  and waiting Play readiness.
- Two independent-meaning controls pass: a visible B3 Critical Save and a W3
  connected through a second, independently known W2 preserve the observer's
  separate W2/B2 card. The latter uses one supplier owner, preserving the
  existing multiple-owner ambiguity rule.
- Eight established-connection cases and all seventeen Prompt-identity cases
  pass, including weak positive suppliers and waiting Plays.
- Five selected conditional-side-touch cases verify literal fallback, reclaimed
  capacity, and catalogue/narrow/commit agreement for overflowing, exact-fit,
  and spare-capacity insertion. Three allocator cases verify removal and atomic
  capacity failure. The source audit confirms packed and searched refinement
  re-evaluate semantic validity before the same final survivor selection.
- A direct replay control starts from one Emily interpretation for packed
  refinement and two equivalent Emily interpretations for searched refinement.
  Both produce the same two surviving interpretations and identical canonical
  snapshots. No private scheduler hook or test-only production path is used.
- Total: **45 focused passing cases**, one relevant file per pytest process,
  sequential processes, all through `uv run`. Logs are retained under
  `outputs/hgroup-connector-inference/`.

## Canonical snapshot audit

Capture records `BoundaryRuntime.snapshot()`. Runtime and boundary inspection
use `snapshot.project_snapshot`; the verifier recursively compares complete
objects. Live bridge code passes snapshot cards to the shared note formatter
and copies snapshot action verdicts. No reporting code or protected verifier
was changed, and no capture or regeneration command was run.

## Approved regressions

`uv run verify-hgroup` passed all four games with **0 differences and 0 replay
errors** after the final production changes. SHA-256 checks confirm all four
approved JSON files and every verifier source file stayed unchanged. Evidence:
`verify-hgroup.log` and `protected-before.sha256` in the output directory.

## Resource measurements

The exact boundary-19 command ran in a fresh process with caching enabled and
new empty directory `/private/tmp/hgroup-connector-cold.LkI3Vv`. It recorded
**0 hits / 237 eligible compilations**:

- Combined cold compilation: **40.685336 seconds**, accepted under the restored
  approximately-40-second allowance; this exceeds the original 30-second aim.
- Persistent state: **5,110 bytes/game**.
- Selected temporary buffers: **566,336 bytes/game**.
- Catalogue temporary buffers: **430,712 bytes/game**.
- No capacity overflow. The JSON confirms Emily's Grounded remains
  `[R2, G2, W2, B2]`, while Good Touch and Play are exactly `[W2]`.

Each selected rollout ran as its own `uv run hsm-profiler --num-players 5
--num-games 1 --seed X` invocation, sequentially for seeds 0–9. The separate
catalogue sweep inspected every boundary and checked selected/catalogue verdict
agreement. All ten games reached terminal states; no call overflowed.

| Seed | Turns | Selected maximum (ms) | Catalogue maximum (ms) |
| ---: | ---: | ---: | ---: |
| 0 | 53 | 4.720 | 17.842 |
| 1 | 51 | 6.534 | 17.248 |
| 2 | 55 | 8.942 | 16.901 |
| 3 | 56 | 10.942 | 19.992 |
| 4 | 55 | 5.319 | 26.428 |
| 5 | 54 | 5.612 | 16.199 |
| 6 | 52 | 26.434 | 36.174 |
| 7 | 53 | 9.976 | 20.681 |
| 8 | 54 | 11.483 | 24.082 |
| 9 | 54 | 8.871 | 18.950 |

All **537 selected calls** are below 30 ms. Three of **537 catalogue calls**
exceed that aim: seed 6 boundaries 7–9 took **34.984, 36.174, 33.474 ms**.
These rare calls satisfy the restored near-40-ms allowance. State and buffer
maxima across the sweep match the fresh measurements above.

Every individual timing is retained in `seed-0.json` through `seed-9.json` and
`catalogue-sweep.jsonl`. Validated summaries are `selected-summary.json` and
`catalogue-summary.json`; fresh measurement evidence is `cold-boundary-19.log`
and `cold-boundary-19.json`.

## Final style and size audit

The complete changed tree is checked against
`f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`, including earlier uncommitted work.
Changed Python functions have docstrings; the new functions and edited contracts
have Google-style argument/return documentation and narrative comments.
The final changed-size command checks the 800-code-line file and 50-code-line
callable limits, with the prescribed exclusions.
