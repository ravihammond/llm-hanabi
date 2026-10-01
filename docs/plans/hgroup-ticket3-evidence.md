# Ticket 3 implementation evidence

Status: complete. Main functionality, scoped regressions, unchanged approved
verification, canonical publication, timing, memory, and size gates are verified.
Tickets 1 and 2 are complete. Broad regression, timing, fresh cold-compilation,
and memory gates began after the functional work, as required by the amended
working objective.

## Seed-3 connector regression

`test_profiler_finesse.py::test_seed_three_clued_white_two_prevents_an_unclued_finesse`
replays the exact 18-action prefix and action 40 through `BoundaryRuntime`.
Before the Ticket-3 implementation it failed on the unwanted W2 Finesse in
Emily's unclued slot 3. After implementation it passes: the clue follows,
Bob's focus retains W3 Play, Emily's clued slot 1 retains Good Touch W2/B2
and W2 Play, and slot 3 has neither W2 Finesse nor ready Finesse. The snapshot
reports no capacity overflow. Criterion 1 is complete.

Logs: `outputs/hgroup-ticket3/seed3-precedence-red.log` and
`outputs/hgroup-ticket3/seed3-precedence-green.log`.

## Shared implementation

`GoodTouchContext` now carries owner-compatible positive support separately
from useful support. Both use the same observer-compatible reduction; only
the positive channel retains convention-duplicate identities. Public obsolete
identities remain excluded. Parent knowledge preserves these possibilities
through hypothetical guards, while real literal clue restrictions still apply.

`established_connections.candidate_masks` separates established permission,
current compatible Prompt support, and original owner attempts.
`connection_semantics.resolve_prerequisites` uses eligible owner possibilities
to veto a blind fallback, independently of the proof needed to establish the
giver's clue. Existing candidate ordering and giver-proof checks remain in use.
ADR 0028 records the distinction and conditional supplier relationship.

The focused test uses production execution and the canonical snapshot. No
test-specific production paths, presentation fixes, or new reporting paths
were added. Functional evidence follows; remaining acceptance gates are open.

## Weak established supplier relationship

`test_conditional_established_plays.py::test_weak_good_touch_established_supplier_retains_its_dependency`
passes with the current implementation. Bob's sole weak Good Touch W2/B2
provides established Play, without becoming a Prompt. A later real blue clue
identifies B2 and removes the old focus's W3 Play while preserving immediate
Y3/G3 meanings. No blind W2 Finesse or overflow appears.

An initial static concern about `_supplier_stage` requiring strong promises
was disproved by this test and a complete-path audit. `group_choices` also
enumerates PLAY suppliers; `prompt_order.attempt_masks` restricts the chosen
supplier identity independently of useful-copy strength. `_repair_choice`
applies that local restriction before exact matching. Multiple hidden suppliers
are existential complete-choice alternatives, so a ledger change would be
unnecessary. Log: `outputs/hgroup-ticket3/weak-dependency-first.log`.

## Prompt and transition checks

- Save-only and weak-Good-Touch-only W2/B2 suppliers both receive a new W2
  Prompt when B2 is not yet playable. The pre-clue owner view confirms the
  sole positive source and absence of established Play. Classification and
  real advancement agree, preserving W3 Play without a blind W2 Finesse.
- The four existing real positive/negative clue cases across color/seat
  rotations pass, as does rejection of an unsafe earlier yellow Prompt card.
  Log: `positive-prompt-functional.log` (7 cases).
- The existing giver-possibility rejection, three stable-card removal cases,
  and three successful connector revelations pass. They cover discarded,
  failed, and successful supplier departures, hand movement, matching draws,
  preserved independent Saves, and waiting established Plays.
  Log: `conditional-functional.log` (7 cases).
- The independently excluded versus hypothetical earlier Prompt test now
  passes for both strong and weak positive records (4 cases). Together with
  real negative clue rotations and the unsafe earlier-candidate case, this
  completes criterion 3. Log: `prompt-independent-strength.log`.
- Existing ready-Play reuse, waiting-Play reuse, and literal duplicate supplier
  tests pass (3 cases). Combined with the weak dependency and transition cases,
  this completes criterion 4. Log: `established-functional.log`.
- The duplicate connector case passes: Cathy's retained W2/B2 keeps positive
  W2 together with duplicate Trash W2, B2 is not Trash, and classification and
  actual clue advancement create no W2 Finesse. This case has two eligible
  owners, so it verifies the required behavior without isolating the new
  Trash-preserving candidate channel as its sole cause. The shared source
  audit confirms that channel subtracts public obsolescence only. Together
  with the split Save/weak-touch cases, criterion 2 is complete.
  Log: `duplicate-connector-functional.log`.

All four functional criteria are verified. Acceptance gates may now begin.

## Acceptance gates

The fixed-revision changed-size check passes for 41 final-tree files, and
`git diff --check` is clean. Read-only review confirms Google-style docstrings,
clear narrative comments, and no test-specific production branches in the
Ticket-3 changes. Criterion 10 is complete.

### Approved regression diagnosis

The first Ticket-3 verifier run failed all four games, with 1,482 differences
and no replay errors. No approved files or verifier code changed. Focused
canonical tests reproduce two early seed-1 regressions: boundary 1 action 26
incorrectly changes Good Touch from false to true, and boundary 2 action 21
loses its valid W1 Finesse connection.

Restoring the old conditional-Prompt mask alone left the first test failing.
Disabling only the new veto made it pass. Both probes were reverted before
the correction. The veto counted owner-positive possibilities already
disproved by original joint visibility: Cathy sees Bob's clued B1/Y1, even
though Bob's own meanings allow W1. It also bypassed the existing independent
identity guarantee for a giver's hidden self-supplier.

The correction separates original joint connector eligibility from full owner
attempts. Original eligibility survives hypothetical guards; real literal
exclusions still apply, while complete owner attempts preserve ordering.
The first correction passes both seed-1 regressions but reintroduces the
seed-3 W2 Finesse (`connector-eligibility-green.log`: 2 pass, 1 fail).
Criterion 1 is reopened. Original joint eligibility must also combine
compatible owner alternatives before parent capture; otherwise a stored B2
branch erases its sibling W2 possibility. Verification of this adjustment and
all remaining gates are pending.

Unioning original joint eligibility with the existing owner-compatible
reduction restores seed 3 while retaining both seed-1 fixes. All three focused
canonical regressions now pass (`original-eligibility-union.log`). Criterion 1
is verified again. No approved mismatch has been accepted; complete approved
verification still needs to be repeated on the corrected implementation.

The repeated verifier reports 3 games passed, 1 failed, 16 differences, and
no replay errors (`verify-hgroup-eligibility.log`). Seeds 0, 1, and 3 are
unchanged. Seed 2 gains an extra Y4 delayed Prompt interpretation for yellow
clues to Bob at eight boundaries, beginning after prefix `9,4,13,14`.
This remaining mismatch is being isolated; the approved gate is still open.

The focused seed-2 test confirms RED: delayed identities are `[Y3,Y4]` rather
than `[Y3]`. In the same process, all four joint/stored-split Save and weak
Good Touch cases and the duplicate-Trash case pass. Stored cases explicitly
verify both original W2 and B2 owner rows are active before the clue.
Log: `seed2-and-stored-split-red.log` (1 failure, 5 passes).

The recipient-only fallback is now restricted to retained Play relationships.
New Save/Good Touch Prompts still use the normal giver-proven path; full
positive attempts and original eligibility remain unchanged. This removes
an invented self-Prompt on Bob's actual Y5 without discarding positive
connector evidence. The complete targeted Prompt-identity file passes all
17 cases (`prompt-identity-final.log`), including the seed-2 regression, both
joint and stored-split positive sources, duplicate Trash, unsafe earlier
candidates, multistage Prompt prefixes, and real negative clue rotations.

### First fresh resource measurement and combined-feature regression

A fresh empty cache at `/private/tmp/hgroup-ticket3-cold.AlHmtP`, with caching
enabled, reports zero hits from 237 eligible compilations. Cold compilation
is 39.824374 seconds, persistent state is 5,110 bytes/game, and selected and
catalogue temporary buffers are 566,336 and 431,800 bytes/game. The inspected
catalogue call is 25.935 ms with no overflow. These measurements satisfy the
timing allowance and memory limits. A changed Trash display in the same
snapshot prompted a functional investigation before further gates.

Bob's side cards retain positive R3, and Cathy retains Good Touch/Play R3,
but their duplicate Trash R3 is absent after removing the incorrect finesse.
Ticket 2's exact snapshot included symmetric Trash R3 on these cards. The
existing seed-3 test was extended to require both fixes together. Logs/JSON:
`cold-boundary-19.*`. The initial diagnosis of a regression was too broad;
the observer-specific evidence below corrects it.

### Combined-feature observer diagnosis

`duplicate-before-after-probe.jsonl` shows that Emily's active B2 row 4
already has no Cathy Good Touch/Play record before action 40. After the clue,
that row retains literal knowledge without conventional meaning. Row 7
correctly proves symmetric R3 Trash; the absence solver loses no evidence.
Universal Trash cannot be inferred by combining facts from different rows.
The rejected W3 explanation does not justify deleting Emily's entire B2
interpretation: ADR 0028 explicitly retains literal facts when conventional
meaning contradicts grounding.

Canonical production snapshots in `owner-snapshots.jsonl` confirm:

- Bob sees R3-positive information and conditional R3 Trash on both side
  cards. Needed B3 remains possible and neither card is known Trash.
- Cathy sees the same Bob meanings and her own Good Touch/Play R3 with
  Trash R2/R3; her card is known Trash.
- Bob cannot prove Cathy's R3 redundant from his own ambiguous side cards.
- Emily retains positive meanings but cannot prove R3 Trash universally.

The extra unconditional Emily Trash assertion was therefore an incorrect
test expectation, not the requested observer-safe behavior. The combined
regression now checks all three perspectives through `BoundaryRuntime` and
the canonical snapshot, without any production change. All five tests in
`test_profiler_finesse.py` now pass (`profiler-finesse-final.log`). No approved
fixture or comparison was changed. The size check still passes for 41 files.

### Correlated protection review finding

A source review identified that original connector eligibility combines
identities across sibling interpretations before checking whether each source
card is protected. Retained Finesse protection can differ between siblings.
The diagnostic `gotten-correlation-probe.log` reproduces two feasible Bob
interpretations: protected B2 and unprotected W2, with no overflow. The former
incorrectly acquires W2 eligibility from the latter. All reachability assertions
pass before the diagnostic assertion fails. A public behavioral regression is
being constructed before the correction; further gates wait for this work.

The public regression is now verified RED then GREEN:
`test_connector_protection_correlation.py` accepts Alice's W3 clue, advances
Bob's successful B2 play, and checks Bob's subsequent profiled view. Before
the fix it loses Cathy's independent W2 Finesse; after the fix it retains both
W2 Finesse and readiness, with no overflow. Qualification now requires
protection and identity together in each original source row before sibling
reduction. No test-specific runtime path was added. ADR 0028 records this
correlation rule. Logs: `gotten-public-red.log`, `gotten-public-green.log`.
The final-tree size check passes for 42 files. Regression and resource gates
must now validate this corrected implementation; older resource measurements
are historical evidence only.

### Canonical path audit

Read-only review of the final reporting paths found no separate semantics.
`BoundaryRuntime.snapshot()` and inspection both publish completed HSM evidence
through `snapshot.project_snapshot()`. Capture yields those snapshots, and the
verifier recursively compares complete keys, types, and ordered values. Live
notes use canonical hand records through `snapshot_display`; live action
verdicts copy canonical `follows` and `violations`. Changed semantic modules
introduce no snapshot imports, rendering logic, or JSON round-trip.

Profiler, verifier, live adapters, and approved fixtures have no worktree
changes. The dedicated snapshot and live integration tests remain pending on
the final protection correction; the audit alone does not close criterion 7.

### Final regression execution

- `test_prompt_identity.py`: all 17 cases pass after the protection correction
  (`prompt-identity-protection-final.log`).
- `test_prompt_observer_inference.py`: all 8 cases pass, including weak/strong
  independent exclusions, observer inference, and real Prompt hand movement
  (`prompt-observer-final.log`).
- `test_established_connections.py`: all 9 cases pass, covering existing ready
  and waiting Plays, observer deductions, independent supplier promises, and
  literal duplicates (`established-final.log`).
- `test_conditional_established_plays.py`: 8 selected cases pass for weak
  dependencies, giver possibility versus proof, stable-card removal, failed
  plays, and successful connector revelations (`conditional-final.log`).
- `test_profiler_finesse.py`: all 5 cases pass on the final correction,
  including the exact combined seed-3 case and both seed-1 diagnostics
  (`profiler-finesse-protection-final.log`).

Together with the new public protection-correlation regression, the final
requirement-driven scope is 48 passing cases, executed in separate sequential
processes selecting one relevant file at a time. Existing assertions remain
unchanged except the newly added, overbroad Emily-specific assertion corrected
using the observer evidence above. The fixed baseline and Ticket-1/2 evidence
establish the prior contracts; new behavior has recorded RED/GREEN evidence.
Criterion 5 is complete. Approved verification remains a separate open gate.

Final `uv run verify-hgroup`: **4 games passed, 0 failed, 0 differences,
0 replay errors** (`verify-hgroup-final.log`). All approved snapshots pass
unchanged on the protection correction. No fixture, verifier, comparator, or
capture changes were made. Criterion 6 is complete.

Five canonical snapshot contract tests pass (`canonical-snapshot-final.log`),
covering formatting independence, complete catalogues, explicit empty meanings,
narrow-classifier parity without advancement, and semantic explanations. The
real seed-3 live snapshot/notes/action integration test also passes
(`live-snapshot-final.log`). Together with the source audit and unchanged
approved verification, criterion 7 is complete. Final Ticket-3 coverage now
totals 54 focused passing cases plus all four approved games.

## Final fresh resource measurement

The corrected implementation was measured in a fresh process with caching
enabled and an empty `/private/tmp/hgroup-ticket3-final-cold.4TRwDT` directory.
The exact seed-3 boundary-19 inspection reports 0 hits from 237 eligible
compilations and no capacity overflow:

- Combined cold compilation: **39.366218 seconds**, accepted under the user's
  approximately-40-second allowance; it does not meet the original 30 seconds.
- Persistent state: **5,110 bytes/game**.
- Selected temporary buffers: **566,336 bytes/game**.
- Catalogue temporary buffers: **431,800 bytes/game**.
- Inspected catalogue call: **25.879 ms**.

Both hard memory limits pass. Logs and canonical JSON are
`cold-boundary-19-final.log` and `cold-boundary-19-final.json`. Criterion 9 is
complete; the complete selected and catalogue timing sweeps remain pending.

## Final selected and catalogue timing

Each selected rollout ran in its own process with `uv run hsm-profiler
--num-players 5 --num-games 1 --seed X`, sequentially for seeds 0–9 with no
other heavy workload. Every individual duration is retained in `seed-X.json`.
The separate production catalogue sweep checks all 537 boundaries, reaches
every terminal game, and verifies selected/catalogue verdict agreement and
no overflow at each step.

| Seed | Turns | Selected maximum (ms) | Catalogue maximum (ms) |
| ---: | ---: | ---: | ---: |
| 0 | 53 | 5.018 | 17.961 |
| 1 | 51 | 6.603 | 17.412 |
| 2 | 55 | 9.026 | 17.541 |
| 3 | 56 | 11.080 | 20.136 |
| 4 | 55 | 5.261 | 26.531 |
| 5 | 54 | 5.667 | 16.806 |
| 6 | 52 | 26.572 | 39.024 |
| 7 | 53 | 10.018 | 20.811 |
| 8 | 54 | 11.573 | 20.794 |
| 9 | 54 | 8.914 | 17.385 |

All 537 selected calls are below 30 ms. Three catalogue calls, seed 6
boundaries 7–9, measure **35.131, 39.024, and 34.839 ms**. These rare calls are
accepted under the user's approximately-40-ms allowance; they are not claimed
to pass the original 30-ms target. All other catalogue calls are below 30 ms.
State and buffer maxima remain 5,110 / 566,336 / 431,800 bytes respectively.
Criterion 8 is complete.

Individual catalogue samples are in `catalogue-sweep-final.jsonl`; compact
validated summaries are `selected-summary.json` and `catalogue-summary.json`.
The final cold snapshot also confirms that the independent B3 Critical Save
remains alongside dependent W3 Play and the clued W2 connection.

## Completion audit

The final changed-size check passes for all **42 changed/untracked files**
against `f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`
(`changed-size-final.log`). Whitespace checks pass. Protected verifier,
comparator, and approved-fixture paths have no changes against that revision.
All Ticket-3 agents have finished, and no heavy process remains running.

The audit rechecked the Ticket-1/2 functional evidence logs and all three
approved-verifier and fresh-cold results, alongside the final Ticket-3 source,
54 focused tests, canonical paths, exact reproduction, and 537 selected plus
537 catalogue timings. Every required gate is verified; the two explicit
timing allowances are recorded with actual values. No unresolved failure or
required work remains. Criterion 11 is complete, and all three tickets are
complete in the master objective. Changes remain uncommitted.
