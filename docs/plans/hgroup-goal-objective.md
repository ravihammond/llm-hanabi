# H-Group implementation objective

## Timing acceptance amendment — 2026-09-30

Cold compilation is acceptable **around 40 seconds or less**. The measured
41.89-second combined cold compilation is explicitly accepted. Keep subsequent
tickets and refactors close to 40 seconds or below.

For selected and catalogue HSM calls, aim for **<30 ms**, but a very small
number of turns taking **around 40 ms** is acceptable and must not block
progress. The observed three catalogue outliers among 537 boundaries (36.73,
37.99, and 40.92 ms) are explicitly accepted; all 537 selected calls were below
30 ms. This allows rare outliers, not widespread or substantially slower calls.

Record actual measurements, every individual duration, and the actual maximum.
Identify results accepted under this amendment without claiming they are below
the original targets. Accepted timing results may be checked off, and work may
proceed to the next ticket once every other criterion is satisfied.

This amendment applies to all three tickets and takes precedence over stricter timing language below. All required measurements remain mandatory, including separate seeds 0–9, catalogue calls, fresh empty compilation-cache measurements, and combined boundary compilation. Memory and capacity limits, correctness, unchanged approved regressions, ticket ordering, and all other requirements remain unchanged. No timing criterion is completed merely by adopting this amendment.

Implement all of these exact implementation steps from <goal-objective> using $tdd, implement these decisions exactly.

**Strictly follow Google Style:**
When making code changes, strictly limit every code file to 800 lines of code and every function to 50 lines of code, this does not include blank lines, comments, and docstrings. All functions should have google-style docstrings, and all functions need to have everyday human understandable narrative-like comments that explain the functions like a story (google commenting style). All functions should have newlines to break up the function when appropriate.

**Strictly write simple code:**
Apply Occam’s Razor throughout: implement everything requested with the simplest design and the smallest amount of code that fully satisfies the requirements. Eliminate duplication, keep the code modular, and follow professional Google style. Every function and variable name should be immediately understandable, and each function should have a clear, logical narrative that is easy for another developer to follow. Most importantly, avoid scattering bespoke implementations and isolated decision-making across the codebase. Aim for the cleanest, most streamlined, and most unified solution - one that handles the behavior comprehensively and consistently, including relevant existing code. When necessary, perform a clean refactor so the result is general, cohesive, maintainable, and still extremely fast. The final implementation should centralize shared logic and apply it everywhere it is relevant, rather than solving the same problem through separate one-off implementations in multiple locations.

**Non-negotiable speed and memory requirements:**
The maximum turn time of all HSM turns in the complete five-player seed-9 game must remain below 30 ms for any individual turn, or close enough to accept under the timing amendment above. Verify by separately running the 10 seeds `uv run hsm-profiler --num-players 5 --num-games 1 --seed X`, where X is from 0 to 9, without concurrent heavy workloads. HSM persistent state needs to remain under 6 kb per game, and temporarily runtime buffers must remain under 600 kb range per game. Also, the HSM Cold compilation time must be under 30 seconds, or close enough to accept under the timing amendment above. Memory limits remain hard gates for all code changes and refactors; timing gates permit the near-target acceptance described above.

**Non-negotiable regression compatibility:**
All convention results must pass through one canonical JSON-compatible snapshot: game capture records it, the verifier compares it in full, and profiler presentation and live notes/action verdicts derive their convention facts solely from it. No separate semantic reporting paths are allowed; the HSM computes results upstream without a JSON round-trip. Never omit convention results, weaken the verifier, or modify approved fixtures to obtain a pass. The completed implementation must pass every existing approved H-Group regression unchanged, except for the minimum differences demonstrably required by the requested behavior changes. Use `uv run verify-hgroup` as an acceptance criterion at every verification regression checkpoint. Document each permitted difference with its game, boundary, observer, affected field, expected and actual values, and why the requested change requires it. Fix all unrelated or unexplained regressions before completing the ticket or moving on, and report the verifier’s actual result without describing remaining failures as a pass.

**Ticket order and checklist reporting:**
Process tickets strictly in ascending order. Maintain a single master checklist containing every ticket and all of its acceptance criteria as checkbox items. Work on only one ticket at a time, and do not begin the next ticket until every acceptance criterion for the current ticket has been completed and verified.

**Implementation before acceptance gates:**
This ordering is a user requirement for every ticket, including remaining work
on the current ticket: **main implementation → focused functional verification
→ regression gates → speed, cold-compilation, and memory gates**.

Within each ticket, implement the main code changes and requested functionality
first. Work through and verify its functional acceptance criteria before running
the broader regression, speed, cold-compilation, and memory acceptance gates.
The early acceptance criteria in each ticket normally identify this functional
work and should be addressed first. Focused red/green TDD checks belong to
implementation and must still accompany each functional change.

Only after the ticket's main functionality is implemented and its functional
criteria are verified should the acceptance-gate phase begin. Do not let speed,
regression, or memory gate work displace unfinished core functionality within
that ticket. All gates remain required, with the timing allowances above, and
must be satisfied before starting the next ticket.

If a gate exposes a functional defect, return to implementation and focused
verification before continuing the remaining gates. Keep affected acceptance
criteria open until their required behavior is verified.

Use two checklist views:

- **Full view:** Every ticket, every acceptance criterion, and every checkbox’s current completion state.
- **Current-ticket view:** Only the ticket currently being worked on, including all of its acceptance criteria and their current checkbox states.

Print the **full view before implementation begins**. Immediately after completing and verifying each individual acceptance criterion, mark its checkbox complete and print the **current-ticket view** before continuing work. Do not batch these updates. When that criterion completes the ticket’s final checkbox, print the **full view instead**, showing the completed ticket before starting the next one. After all tickets are complete, print the **full view once more in the final response**.

Print each required view directly in a user-visible assistant message. Tool output, repository files, links, summaries, or statements that the checklist was updated do not substitute for printing it. Preserve the complete criteria and checkbox states within whichever view is required.

**Separate subagents for each ticket:**
Create a fresh set of subagents for each ticket’s acceptance criteria. Name every subagent `ticket<N>_<descriptive_task>`, using the current ticket number`. Each subagent belongs exclusively to one ticket: never reuse, rename, resume, or reassign an older ticket’s subagent for a later ticket. Follow-up work within the same ticket may use that ticket’s existing subagents. Apply these ownership and naming rules to any nested subagents as well. Finish all subagent work for the current ticket before creating subagents for the next ticket, so every ticket has a separate, disjoint set of agents throughout the goal.

<goal-objective>
## Problem to be solved

The H-Group convention engine has two related inference problems in a reproducible five-player Hanabi game. The relevant implementation lives in `src/rl/conventions/h_group`, with profiler support in `src/rl/hsm_profiler`.

Reproduce the state immediately before the problematic clue:

```bash
uv run hsm-profiler --inspect-boundary --preset-actions 43,29,12,5,4,47,0,2,29,4,0,0,2,17,21,13,7,7 --num-players 5 --seed 3 --turn 18
```

Then reproduce the state after Donald gives Bob a rank-3 clue, action `40`:

```bash
uv run hsm-profiler --inspect-boundary --preset-actions 43,29,12,5,4,47,0,2,29,4,0,0,2,17,21,13,7,7,40 --num-players 5 --seed 3 --turn 19
```

Both commands were reproduced successfully and reported **`Existing capacity overflow: False`**. These are semantic inference problems, not demonstrated storage-overflow problems. Card slots below are zero-based.

At boundary 18, the fireworks are `R2 Y0 G1 W1 B1`. Relevant hands are:

| Player | Relevant cards and prior information |
|---|---|
| Bob | Slots `0–3`: `W3, B3, B1, R3`. All are literally unclued before Donald’s clue. |
| Cathy | Slot `2`: an already red-clued R3 with retained `Play: R3`. |
| Emily | Slot `1`: a rank-2-clued W2 with `Good Touch: W2,B2`, `Play: B2`, and `2 Save: W2`. Slot `3`: an unclued G1. |

The physical identities above are debugging context. Inference must respect what each player can know, including their hidden own hand.

**Accepted bad touches erase too much information.** Donald’s rank-3 clue touches Bob’s slots `0`, `1`, and `3`, focusing slot `0`. The profiler classifies it as `FOLLOWS`, with delayed W3 Play and B3 Critical Save possibilities, despite a failed Good Touch check: Bob’s actual R3 duplicates Cathy’s already promised R3.

After the clue, Bob’s touched cards correctly retain their literal rank-3 information, but none receives Good Touch information. Slots `1` and `3` show only Grounded, Trash, and Clued information. The implementation currently uses one clue-wide Good Touch acceptance flag to gate every newly touched card’s Good Touch facts.

The required behavior is to retain supported positive clue information even when an accepted clue has a bad side touch. Simply removing the gate is insufficient: the existing promise model also treats positive information as a guarantee of a distinct useful copy, making duplicated positive R3 meanings potentially contradictory.

Positive clue information, stronger useful-copy guarantees, and current redundancy therefore need separate treatment within the shared inference calculation. Good Touch or Play information may coexist with `Trash: R3`. Duplicate redundancy must be symmetric: Cathy’s card must not automatically win because it was clued first.

Where each player’s knowledge establishes the relevant duplication, both R3 copies may be individually redundant. If Cathy discards hers, Bob’s surviving R3 possibility should lose its duplicate-Trash status through the ordinary next-state calculation; the reverse must also work. If either R3 **plays**, the remaining copy instead becomes public Trash. No special restoration handler or persistent winner designation should be needed.

This must remain identity-conditional and observer-safe. `Trash: R3` does not make Bob’s card safely discardable if it could instead be a needed B3. Another card merely *possibly* being R3 is insufficient to prove redundancy. Existing valid clean-clue deductions must remain intact.

**An eligible clued connector is bypassed by a finesse.** After Donald’s clue, Emily’s unclued slot `3` incorrectly acquires `Finesse: W2` and `Ready Finesse: W2`, although her already-clued slot `1` can supply W2. A competing interpretation assigning slot `1` B2 must not allow the engine to invent a W2 finesse elsewhere.

For the same missing connector, an eligible clued W2 possibility must take precedence over an unclued finesse candidate. The interpretation should preserve the relationship **“Bob’s W3 requires Emily’s slot 1 to supply W2.”** An incompatible B2 assignment must not replace that relationship with a slot-3 finesse.

There is an established-play qualification: an additional inspection of Emily’s own pre-clue perspective showed that playing slot `1` already `FOLLOWS` and is `Known playable`, since both W2 and B2 are playable. An established connection may therefore be appropriate in this exact position; where a new obligation is needed, it should be a Prompt. The essential requirement is that the eligible clued connector prevents the incorrect finesse.

Both fixes must live in the shared semantic calculation used by classification, advancement, and canonical snapshot generation—not in profiler rendering or a separate belief path. **Every existing approved H-Group regression must pass unchanged.** Do not modify approved fixtures, omit snapshot fields, weaken the verifier, or accept explained approved mismatches as completion.

## How the problem will be solved

Use three sequential tickets:

1. Separate positive information from stronger useful-copy commitments without changing behavior.
2. Retain accepted bad-touch information and calculate symmetric redundancy through the existing shared inference.
3. Resolve clued connecting-card possibilities before considering a finesse.

The first ticket is a necessary prefactor. The second keeps recording, inference, transitions, and public results together. The third consumes the same positive information rather than introducing another interpretation mechanism.

Two implementation limits need to remain explicit:

- The current redundancy shortcut assumes unique useful copies. Its replacement must prove redundancy over complete compatible explanations; overlapping identity masks are insufficient.
- Earlier reproductions measured approximately **42 seconds of cold compilation**. The measured **41.89 seconds is accepted** under the timing amendment; keep subsequent results around 40 seconds or less. This accepted result does not require further optimization before moving forward.

The snippets below illustrate the intended changes inside existing functions. Proposed fields are identified explicitly; they are not presented as already implemented interfaces.

## List of Tickets

### 1. Separate positive clue information from useful-copy commitments

**Blocked by:** None.

**What it delivers:** The existing HSM retains and projects exactly the same meanings, while its shared ledger can distinguish positive identity information from a guarantee requiring a useful copy.

**Implementation**

Add a compact strength flag to each existing Good Touch record. Keep the current record bank, stable card IDs, observer memberships, and public note kinds.

```python
# Proposed HSMState field, aligned with the existing Good Touch records.
good_touch_requires_useful_copy: jax.Array  # [games, facts]
```

Existing records remain strong. Initialization, temporary records, and fixtures that directly populate the current arrays must preserve that behavior.

In `promise_records.apply_records`, applying an identity restriction and requiring a useful copy become separate operations:

```python
# Every applicable record contributes its positive identity information.
local = current.local_masks & jnp.where(
    applies, restriction, hsm_types.FULL_IDENTITY_MASK
)

# Only stronger evidence contributes a useful-copy commitment.
promised = current.promised | (applies & requires_useful_copy)
```

Carry this distinction through `HSMState`, `observer_state.empty_good_touch`, `insert_good_touch_facts`, `promise_ledger.prepare_good_touch`, `CluePromiseProjection`, and `ClueInsertion`. Include strength in fact deduplication so records with different guarantees cannot merge incorrectly.

Prospective admission and committed advancement must receive identical evidence. Update `clue_promises._target_promise_masks`, `prospective_groups._write_touches`, and `clue_update._insert_good_touch_facts` accordingly. Preserve consistent initialization during query-bank padding, record reuse, reset, and pruning. Audit prepared-promise and grouped-query cache validity for the new field.

Route records retain their existing guarantees. This ticket does not enable weaker facts yet.

Evaluate cold compilation against the timing amendment above. Optimize shared preparation or compilation work only where measurements fall outside the accepted allowance. Existing parallel compilation and cache configuration are already implemented; enabling them again is not a solution.

**Acceptance criteria**

- [x] Existing supported inputs produce identical classifications, card meanings, readiness, and canonical snapshots. All production Good Touch records retain their original strength.
- [x] Tests cover record deduplication, observer membership, initialization/reset, temporary query records, and agreement between prospective and committed evidence.
- [x] Full requested regression coverage is checked against a recorded baseline. Resource-heavy HSM, profiler, and verifier tests run in isolated, sequential processes.
- [x] `uv run verify-hgroup` passes every approved game unchanged. No approved fixture edits, captures, regeneration, weakened comparisons, omitted fields, or accepted mismatches.
- [x] Capture, verification, profiler presentation, and live notes/action verdicts continue consuming one canonical JSON-compatible snapshot. HSM inference remains upstream, without a JSON round-trip or another semantic reporting path.
- [x] Run `uv run hsm-profiler --num-players 5 --num-games 1 --seed X` separately for every seed **0–9**, without concurrent heavy workloads. Check maximum individual turn duration, not the mean: every measured turn must be **<30 ms** (or rare turns around 40 ms, accepted under the timing amendment), including seed 9. Validate catalogue calls separately where ordinary rollout timing covers only selected calls.
- [x] Persistent state is **<6,000 bytes/game**; selected and catalogue temporary buffers are each **<600,000 bytes/game**. Cold compilation is **<30 seconds** (or close enough to accept under the timing amendment), measured in a fresh process with caching enabled and a fresh empty `JAX_COMPILATION_CACHE_DIR`. Include boundary inspection to measure catalogue allocation and combined compilation; missing measurements are not passes.
- [x] Every added or modified code file has **≤800 code lines**, every callable **≤50 code lines**, excluding blank lines, comments, and docstrings. Functions have Google-style docstrings, understandable names, narrative comments, and appropriate spacing. Run `uv run python scripts/check_changed_size.py f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`.
- [x] Do not complete this ticket or start its dependent ticket while correctness, approved compatibility, capacity, or performance gates fail.

### 2. Retain bad-touch information and derive symmetric duplicate Trash

**Blocked by:** Ticket 1.

**What it delivers:** Bob’s accepted clue retains positive information. Duplicated clued identities can carry positive meanings and Trash simultaneously. Discarding either duplicate updates the survivor naturally through normal advancement.

**Implementation**

Replace the clue-wide gate in `clue_promises._touch_identity_masks` with shared touch evidence that separately describes accepted positive information and stronger guarantees.

The core distinction should look like:

```python
# An accepted touch retains the recipient's supported positive information.
accepted_touches = geometry.newly_touched & clue_accepted[:, None]
positive_masks = jnp.where(
    accepted_touches, recipient_positive_masks, jnp.uint32(0)
)

# A bad-touch exception does not manufacture a clean useful-copy guarantee.
requires_useful_copy = clean_touch_guarantee[:, None]
```

Here, `recipient_positive_masks` is proposed shared evidence. It must respect literal information, observer safety, and compatible clue interpretations. It cannot come solely from `_good_touch_domains` masks that already subtract convention Trash. The giver’s private identification of the bad card must not leak into the recipient’s knowledge.

Use the same evidence for prospective matching, temporary records, and final insertion.

Generalize the existing target-relative redundancy calculation. For target card `c` and identity `i`, establish:

> A complete explanation with `c=i` exists, and no complete explanation with `c=i` exists in which every other independently supported positive card differs from `i`.

The shared identity-exclusion query has this shape:

```python
# Ask whether this card could hold the identity without another positive copy.
other_sources = independent_positive & ~target
query_domains = domains & jnp.where(
    target, identity_bit, hsm_types.FULL_IDENTITY_MASK
)

# Exclude that identity from the other independently supported positive cards.
query_domains &= jnp.where(
    other_sources & ((positive_masks & identity_bit) != 0),
    hsm_types.FULL_IDENTITY_MASK & ~identity_bit,
    hsm_types.FULL_IDENTITY_MASK,
)
```

Generalize the existing identity-exclusion preparation used by `good_touch_semantics` into shared coverage machinery consumed by both Good Touch and `convention_trash`. Reuse existing `semantic_queries`, `copy_grounding`, and complete-explanation checking, preserving physical capacities, strong useful-copy constraints, and applicable route relationships.

A failed absence query proves redundancy only when the proof is complete. Union ordinary and absence support across compatible alternatives before deriving universal redundancy. Preserve the existing proven residual shortcut where applicable; additional bounded work must remain inside the ordinary shared projection and meet the performance gates.

Audit consumers in `card_notes`, `play_semantics`, `authority`, `route_state`, `hand_geometry`, and `save_semantics`. Positive information must survive duplicate status, while current clue usefulness, readiness, and discard permission retain their distinct meanings.

Normal stable-card removal in `selected_update` should remove departed evidence. The next ordinary projection recalculates redundancy for surviving cards. No discard restoration hook, persistent winner flag, or separate belief calculation is added. Preserve existing public-obsolescence behavior rather than expanding this into historical-note retention.

Amend ADR 0029 to distinguish retained positive information from strong useful-copy commitments.

**Acceptance criteria**

- [x] Reproduce seed 3 with prefix `43,29,12,5,4,47,0,2,29,4,0,0,2,17,21,13,7,7`, then append `40`. Boundary 18 remains correct; boundary 19 retains supported positive information on Bob’s touched cards.
- [x] Bob’s and Cathy’s R3 can each retain positive meaning and duplicate Trash without clue-order preference. Test both discard orders, hand movement, replacement draws, and the alternative where either R3 plays.
- [x] Conditional `Trash: R3` does not authorize discarding a card that could be a needed B3. Known Trash still requires every supported identity across the actor’s interpretations to be Trash.
- [x] Independent-assignment oracle tests cover correlated ambiguity, sole-copy protection, target-omission safeguards, and absence of circular Trash support. Clean `{R2,Y2}` commitments still establish their existing collective deductions.
- [x] Replace the obsolete ordinary test assertion that accepted bad-side saves create no Good Touch facts with positive assertions for the new behavior. Do not skip, weaken, or broadly whitelist surrounding tests.
- [x] Full requested regression coverage is checked against the baseline, using isolated sequential processes for resource-heavy tests. Every failure is resolved; unrelated behavior remains unchanged.
- [x] `uv run verify-hgroup` passes every approved game unchanged. No approved fixture edits, captures, regeneration, weakened comparisons, omitted fields, or accepted mismatches.
- [x] All convention results reach capture, verification, profiler presentation, and live notes/action verdicts through the same canonical JSON-compatible snapshot. No renderer inference, JSON round-trip, second reporting path, or discard-specific semantic pass.
- [x] Run `uv run hsm-profiler --num-players 5 --num-games 1 --seed X` separately for every seed **0–9**, without concurrent heavy workloads. Every measured individual turn is **<30 ms** (or close enough to accept under the timing amendment), including seed 9; validate catalogue calls separately where needed.
- [x] Persistent state is **<6,000 bytes/game**; selected and catalogue temporary buffers are each **<600,000 bytes/game**. Cold compilation is **<30 seconds** (or close enough to accept under the timing amendment), using a fresh process and an empty `JAX_COMPILATION_CACHE_DIR` with caching enabled. Include combined boundary compilation. Exactness and complete overflow reporting cannot be traded for speed.
- [x] Every added or modified code file has **≤800 code lines**, every callable **≤50 code lines**, excluding blank lines, comments, and docstrings. Require Google-style docstrings, clear names, narrative comments, and appropriate spacing. Run `uv run python scripts/check_changed_size.py f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`.
- [x] Do not complete this ticket or start its dependent ticket while correctness, approved compatibility, capacity, or performance gates fail.

### 3. Prefer eligible clued connectors before creating a finesse

**Blocked by:** Ticket 2.

**What it delivers:** Emily’s possible clued W2 prevents the incorrect slot-3 finesse, even when another interpretation assigns her clued card B2.

**Implementation**

Use the shared owner-compatible positive candidates from Ticket 2 in `GoodTouchContext` and `established_connections.candidate_masks`. Preserve real literal/public exclusions and supported relationships. Do not derive the complete candidate set by unconditionally subtracting Trash.

In `connection_semantics._prompt_options` and `_clued_prerequisites`, keep three questions separate:

- Does the owner have an eligible clued possibility?
- Does the owner already have established play permission?
- Can the giver prove a supported connection?

The finesse veto must use eligible possibility, rather than the current count of proven suppliers:

```python
# A supported clued possibility prevents a blind fallback for this connector.
prompt_possible = jnp.any(prompt_candidates, axis=(-2, -1))
use_finesse = finesse_found & ~prompt_possible

# Giver proof remains separate; possibility alone cannot make a clue follow.
connection_supported = existing_connection_proof
```

`prompt_candidates` must be computed per connector from the modeled owner’s compatible knowledge before a hypothetical identity choice narrows it. It must not mix unrelated observers or use unsupported raw literal possibilities.

Keep established Play → Prompt → Finesse selection centralized in `resolve_prerequisites`. Preserve existing established-play permissions and ordered prompt attempts.

Reuse `promise_ledger.prepare_choice_promises` and `_supplier_stage` to retain the relationship:

```text
Bob’s W3 interpretation requires Emily’s slot 1 to supply W2.
```

An incompatible B2 assignment must reject that W3 explanation rather than invent a W2 finesse on slot 3. Independent B3/Save alternatives remain available.

Clarify the owner-possibility versus giver-proof distinction in the relevant convention/architecture documentation. No rendering-specific correction is required.

**Acceptance criteria**

- [x] At the reported seed-3 boundary 19, Emily’s slot 3 has no W2 finesse or ready-finesse meaning caused by this connection. Slot 1 supplies the supported W2 connection, preserving established Play where appropriate and using Prompt where a new obligation is required.
- [x] Split `{W2,B2}` alternatives, Save-only candidates, and Good-Touch-only candidates obey the same precedence. Duplicate Trash does not erase retained connecting-card evidence.
- [x] Real negative information can remove W2 eligibility and permit a finesse. Multiple prompt candidates preserve their existing order, and hypothetical guards cannot skip an eligible earlier candidate.
- [x] Conditional focus/prerequisite relationships survive projection and later transitions. Merely possible suppliers do not establish giver `FOLLOWS`; genuine established ready or waiting plays remain established.
- [x] Extend the existing prompt-identity, observer-inference, established-connection, and seed-3 profiler regressions. Full requested regression coverage is checked against the baseline, with resource-heavy tests isolated sequentially.
- [x] `uv run verify-hgroup` passes every approved game unchanged. No approved fixture edits, captures, regeneration, weakened comparisons, omitted fields, or accepted mismatches.
- [x] Capture, verification, profiler presentation, and live notes/action verdicts consume the same canonical JSON-compatible snapshot. HSM inference stays upstream, without a JSON round-trip, second reporting path, or presentation-specific interpretation.
- [x] Run `uv run hsm-profiler --num-players 5 --num-games 1 --seed X` separately for every seed **0–9**, without concurrent heavy workloads. Every measured individual turn is **<30 ms** (or close enough to accept under the timing amendment), including seed 9; validate catalogue calls separately where needed.
- [x] Persistent state is **<6,000 bytes/game**; selected and catalogue temporary buffers are each **<600,000 bytes/game**. Cold compilation is **<30 seconds** (or close enough to accept under the timing amendment), measured in a fresh process with caching enabled and an empty `JAX_COMPILATION_CACHE_DIR`, including combined boundary compilation.
- [x] Every added or modified code file has **≤800 code lines**, every callable **≤50 code lines**, excluding blank lines, comments, and docstrings. Require Google-style docstrings, understandable names, narrative comments, and appropriate spacing. Run `uv run python scripts/check_changed_size.py f7147634c35b8d81a3dd490b6cb67c07a4e0e9f9`.
- [x] Do not complete this ticket while correctness, approved compatibility, capacity, or performance gates fail.

## Concise summary of each ticket

| Ticket | Result |
|---|---|
| **1 — Separate evidence strength** | Prepare the existing ledger to distinguish positive information from useful-copy guarantees, preserving current results. |
| **2 — Symmetric Good Touch and Trash** | Retain accepted bad-touch information and derive duplicate redundancy naturally through normal inference and transitions. |
| **3 — Clued connectors before finesse** | Use supported owner possibilities to prevent an alternative interpretation from inventing a finesse. |
</goal-objective>
