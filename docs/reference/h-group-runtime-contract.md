# H-Group runtime contract

The production H-Group Semantic Model (HSM) is a topology-specialized,
batch-native, bounded forward classifier. [ADR 0025](../adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md),
as amended by [ADR 0026](../adr/0026-profiler-retains-forward-explanation-evidence.md)
and [ADR 0027](../adr/0027-hsm-retains-bounded-observer-variants.md), governs
this contract. [ADR 0028](../adr/0028-clue-giver-follow-trusts-conventional-meaning.md)
and [ADR 0029](../adr/0029-hsm-keeps-convention-support-internal.md)
further amend ADR 0027.

## Interface and shapes

`HSM.initialize(authority_state)` creates one `HSMState` lane from each reset
authority lane.

`HSM.evaluate_actions(state, authority_state, action_ids, legal_mask)` accepts
action IDs and legality with shape `[B,A]`. It returns `HSMClassification` with
three Boolean masks of the same shape:

- `follows`
- `violations`
- `capacity_overflow`

Candidate inspection returns masks only. It creates no candidate
authority state, candidate `HSMState`, witness, or search result. The installed
profiler may retain bounded explanation evidence from the same private
classification call; that projection is not a training or package result.

`HSM.step_selected(state, authority_before, authority_after,
selected_action_ids, selected_legal, reset_mask)` accepts one real selected
action per lane and returns `HSMUpdate`:

- `next_state`
- selected `follows[B]`
- selected `violations[B]`
- selected `capacity_overflow[B]`

Training and profiler call this same classifier. The selected classification
uses only the pre-action HSM and authority state. The post-action authority
state is used only to advance persistent convention state after the real
transition.

## Classification rules

Candidate inspection evaluates only the current actor's feasible outer
variants. Rule evidence is reduced before hierarchy resolution: Follow must
hold for every active variant, while one established variant Violation is
sufficient. Mixed Follow/unclassified evidence remains `False/False` unless a
Violation is established.

The public classification has no `Unknown` value:

| Follow | Violation | Meaning |
| --- | --- | --- |
| true | false | follows the active Level-1 hierarchy |
| false | true | violates the active Level-1 hierarchy |
| false | false | implicitly unclassified |

Both true is invalid. An authority-illegal or masked action always returns
`False/False`, cannot report a new capacity overflow, and cannot advance HSM
state. A classification is advisory: it never changes authority legality,
the selected action, reward, or environment transition.

A play follows when the actor's internal semantic support is entirely playable
now or a ready Play, Prompt, or Finesse meaning licenses it. Good Touch records
usefulness; it independently establishes a play only when all supported
identities are playable now. Prompt and Finesse response priority uses only
the acting player's ready responses. A waiting meaning or another player's
response cannot impose an immediate obligation on the actor. During Early Game, a non-Trash chop
discard violates while any matching play or Play/Save clue resolves to final
Follow across the actor's variants. A deduced known-Trash discard remains a
Follow regardless of those alternatives.

A card is known Trash when its nonempty semantic support is entirely contained
in its Trash mask. Discard rules and the Good Touch known-Trash exception share
this predicate. The clue exception uses the recipient's pre-clue knowledge;
a proposed clue cannot create the redundancy that excuses its own bad touch.

## Forward state advancement

`HSMState` contains bounded current facts rather than a history:

- stable current-hand card IDs;
- at most 32 symbolic outer-observer guards with Early Game state;
- compact Good Touch facts tagged by exact variant membership;
- compact Save, Play, Prompt, and Finesse Routes tagged by exact variant
  membership; and
- sticky lane-level Capacity Overflow.

Raw authority access is centralized in `authority.py`. Literal owner
knowledge, positive clue touches, tokens, fireworks, discards, current card
owner/slot, and current Route projections are derived at the call boundary and
are not duplicated in persistent state. Grounded masks, semantic support, and
matching witnesses are transient. No Source, dense persistent literal/meaning
table, possible-world table, matching cache, or card-correlation matrix remains.

For a legal real action, `step_selected` reuses the selected actor analysis.
Public hand compaction, clue knowledge, draw, fireworks, discards, and existing
Route lifecycle advance regardless of classification. A clue giver's final
Follow makes the clue's conventional meaning trusted. Other observers retain
the meanings with a local joint witness; inability to prove the giver's facts
from hidden self-knowledge is not a veto. A local contradiction retains only
literal clue facts. Only an accepted current non-Trash chop discard ends an
Observer Variant's Early Game; known-Trash and clued-card discards preserve it.
Illegal lanes retain their current state. A terminal auto-reset lane is
initialized directly from its returned reset authority state. Lanes are
independent.

Each connection prerequisite retains its established Play, Prompt, or Finesse
role. An established Play requires evidence from the modeled owner's knowledge
or accepted meanings before the clue, including an independently playable
Good Touch card. The giver seeing an exact physical card is insufficient.
An established dependency creates no Prompt minimum and does not demand a
new Prompt response when its owner takes an unrelated action.
An accepted waiting Play remains established for later connections. Established
candidate groups retain only cards with their own pre-clue Play evidence;
the ready-predecessor check for a 2 Save still requires current readiness.

Successful intermediate plays advance the connection from actual fireworks;
they do not complete the final focus. A required card's loss still retracts
unsupported connections. Retained waiting stages survive unrelated actions
before their responses become due. Prospective clue interpretation, installed
promises, Early Game recognition, and lifecycle use the same prerequisite
semantics.

No replay history or search exists in the runtime HSM. There are no archive
generations, replay checkpoints, retrospective solves, feasible-world tables,
hypothetical candidate steps, backtracking, diagnostic snapshots, or
verification passes. Runtime HSM code has no deck/seat verification, action
chronology verifier, corpus validator, or semantic parity harness. Those
checks belong to tests and the external corpus-validation script.

MCVP is absent. It is not a configuration field, stored bit, semantic branch,
or classifier output. Stale configuration input cannot enable it.

## Capacity contract

All persistent storage is fixed-capacity and JAX-compatible. Variant, Good
Touch fact, and Route capacity exhaustion is explicit:

- the action that would require unavailable storage returns
  `capacity_overflow=True` and `False/False`;
- selected semantic allocation is atomic and retains no partial new rows;
- accepted state records a sticky lane-level overflow bit; and
- subsequent classifications cannot silently treat the lost state as valid
  semantics.

Overflow is operational evidence, not an `Unknown` semantic category. Normal
corpus and training validation requires zero overflow.

## Static topologies

Standard Hanabi compiles separately for each player count:

| Players | Hand size | Action count | NOOP ID |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 20 |
| 3 | 5 | 31 | 30 |
| 4 | 4 | 39 | 38 |
| 5 | 4 | 49 | 48 |

The action count is `2 * hand_size + 10 * (players - 1) + 1`. Code must not
reuse a compiled executable across topologies.

## Batched capacitated grounding

The public runtime remains batch-native. Authority projection first constructs
literal frames by independent game, outer player, and modeled owner. One
capacitated matching pass produces Grounded support from literal positive and
negative clues, public facts, and physical copy capacities only. It then
repairs each transient witness under the corresponding Observer Variant's
trusted meanings to produce internal semantic support. Hidden cards stay together
inside each frame because both physical copies and promises couple assignments.

Within one variant, all accepted Good Touch, focused Play or Save, active Prompt
or Finesse, and waiting Route obligations are conjunctive. A promised useful
card consumes a second capacity of one for its identity. Alternatives remain
separate variants and never reserve identities across variants.

Duplicate Trash uses paired comparisons through the same matching
implementation. For each target, construct comparison constraints from literal
support and retained records, omitting the target's own local Good Touch,
Play, Save, Finesse, and semantic guard restrictions. Other cards retain their
records, guards, and usefulness. Physical capacities and public facts remain
in force. Already narrowed semantic marginals cannot supply comparison inputs,
because they include consequences of the target's own meaning.

Prompt groups containing the target contribute neither their minimum nor their
eligibility restrictions; their other candidates retain their usefulness.
Recompile the remaining groups from records instead of decrementing aggregate
minimums. Unrelated groups remain enforced, and the promoted target cannot
satisfy their obligations merely by becoming a new useful copy.

Compare the target's supported identities as an ordinary physical copy with
its support as an additional useful copy. The first support minus the second
is duplicate Trash. This preserves deductions from correlated ambiguous cards
and makes direct Play, Prompt, and Finesse identification behave consistently.
A card cannot establish its own redundancy, and physical impossibility alone
creates no duplicate deduction. Comparison masks cannot prune actual variants
or replace actual semantic support.

The comparisons add bounded matching work. A fixed loop over hand slots can
batch the two comparison lanes, reuse transient matching witnesses for repair,
and avoid per-identity solves. This explicitly amends ADR 0029's former
no-additional-pass requirement. No matching cache, observer variant, or
candidate-action search is introduced; runtime and peak memory must be measured.

Training therefore continues passing one array of games; it never invokes the
HSM once per game. On multiple devices the existing `pmap` first shards the
outer batch, and grounding vectorizes local games and independent frames on
each device. Belief projection, including redundancy comparisons, occurs before
candidate actions acquire an action axis; matching witnesses remain transient
within that HSM call. Every call
uses the fixed stored width of 32 variants; inactive rows are masked and no
batch-global 10/32 dispatch changes the operation graph.

## Authoritative card notes

One observer-relative projection produces all runtime and profiler card notes
with shape `[batch, variant, owner, hand slot, 9]`. `Grounded` is physical
support `G`. Positive meanings are their stored masks intersected with the
internal identities supported by a complete joint assignment for that variant.
Public or literal Trash is `G` intersected with current known-useless
identities. Convention Trash uses the ordinary-versus-useful comparison above
for both promised and unpromised cards, including untouched cards. Exclusion
by a card's own meaning alone is insufficient. These deductions leave `G`
unchanged and use only observer-safe knowledge about each modeled
owner. Current hands and trusted meanings determine the masks afresh, so a
supporting card's departure or invalidated promise can remove redundancy.

Profiler aggregation preserves the trusted disjunction. It unions every
positive meaning over surviving variants. For duplicate Trash, it unions the
ordinary comparison support and subtracts the union of useful comparison
support. Possibility here comes from the comparison, not actual semantic
support. An impossible alternative does not defeat that conditional deduction,
but a useful alternative does. An identity unsupported in every comparison
variant gains no new duplicate deduction. Public or literal Trash
remains independently reportable. Grounded is projected from literal frames
even when convention variants are refuted.

The public note order is Grounded, Good Touch, Play, Prompt, Finesse, 5 Save,
2 Save, Critical Save, and Trash. All nine rows are represented
for every valid card; the human report omits empty optional rows. Play, Prompt,
and Finesse notes retain waiting meanings. A separate private readiness
projection has Play, Prompt, and Finesse lanes; only ready responses license
an immediate route-based play. Several Prompt candidates may retain meaning
without each being identified as the required card. Only the current stage's
effective candidate is actionable; a successful off-suit attempt can advance
to the next candidate. Inactive variants and literal fallback views clear
readiness. This projection adds no persistent HSM state or public Waiting field.

## Training integration

`HGroupTrainingState` pairs the logged environment state with one batched
`HSMState`. `HGroupRuntime.step_selected` makes one batch-level HSM call for
the real selected actions. Its stopped-gradient acting-roster projection
publishes only:

- `is_acting_player`
- `hsm_follow`
- `hsm_violation`
- `hsm_capacity_overflow`

Only the acting roster-player coordinate receives the selected classification.
RCPO consumes `hsm_violation`; no replay, search, profiler report, or diagnostic
state enters the training carry.

## Profiler integration

`uv run hsm-profiler` owns two small workflows.

Boundary Catalogue Inspection resets one Game Seed, compiles one complete
`step_selected` executable when the prefix is nonempty, and reuses it while
advancing the causally ordered raw-JAXMARL transitions. It then builds the
acting player's legal mask once and makes one separately compiled `[1,A]`
profiled classifier call. The report contains current game state, authoritative
card notes, legal
action descriptions, retained rule evidence, classification masks, overflow,
and measured phases. Card notes cover every valid card in every hand from the
acting outer observer's exact variant relation. Runtime classification and the
profiler consume the same `[batch, variant, owner, hand slot, note]` masks. The
profiler uses the existential/definite aggregation rules above; it performs no
second belief solve. The report contains no replay solve, search, hypothetical
state, or candidate transition. Host-only physical card labels are display
overlays and cannot affect classification.

BELIEF uses retained meanings; play-action explanations use actionable
responses. The existing clue mechanism labels remain Direct, Prompt, and
Finesse. Direct clue evidence includes delayed connections supplied entirely
by established plays; a mixed established-Play/Prompt connection reports
Prompt. Direct evidence for a play action still requires current Play readiness.

Selected Rollout Timing loads complete committed histories, steps raw
JAXMARL outside the timer, and times one compiled batched `step_selected` call
per synchronized turn. Completed lanes freeze while longer lanes continue.
Compilation is reported separately and excluded from every Timed Turn.

The structured schemas are `hsm-profiler-boundary-v6` and
`hsm-profiler-selected-rollout-v2`. The installed command writes JSON only
when `--json-output PATH` is supplied and always prints the human report.
Boundary v6 exposes Grounded and concrete convention notes without a
compatibility alias or legacy boundary-schema path.

## Exactness boundary

Observer guards are conjunctions of per-card Candidate Identity Masks under
exact public copy capacities and Hall feasibility. Semantically distinct
guards are never approximated by merging equal marginals. Equal guarded
relations may converge and reclaim their slot. If another exact distinction
cannot fit within 32 rows, Capacity Overflow applies instead of approximation.

Each surviving Observer Variant is one trusted conjunction. The complete set
is a disjunction: any joint witness may support a positive-note identity, while
duplicate Trash must hold in all survivors whose ordinary comparison supports
the target identity. Actual semantic exclusion alone is not duplicate evidence.
Variants are removed only by observer-safe literal, public, copy-capacity, or
trusted-joint contradictions; they are never ranked or voted on.

The HSM trusts the raw authority inputs supplied at its interface. Correct
Game Seed layout, seat mapping, action legality, terminal chronology, and
physical score are independently checked when corpora are authored or
validated. Runtime execution must not duplicate that verification machinery.

The committed 2–5-player profiler corpora have zero observed divergence and
zero HSM capacity overflow. See the [corpus contract](hsm-profiler-preset-game-corpus.md)
for the seed-parity and terminal-tail rules.

## Measured state and latency

The bounded persistent state per lane is 5,387 bytes (2p), 5,392 bytes (3p),
5,009 bytes (4p), and 5,013 bytes (5p).

Before paired redundancy comparisons, on an Apple M3 CPU with JAX 0.4.33,
installed-profiler warm selected-turn means
for 5p batch widths 1, 2, 10, and 1,024 were 2.578, 5.182, 26.893, and
2,669.929 ms. The widest batch is 2.607 ms per game/turn (about 384
game-turns/s). Every measured run had zero overflow, exactly one HSM call per
timed turn, and fixed 5,013-byte per-game persistent state. Measurement details
and peak RSS are in the [timing contract](hsm-profiler-selected-rollout-timing.md).
These historical results do not measure the additional comparison work.

For the five-player seed-zero boundary-6 prefix `28,7,9,4,14,46`, one fresh
profiler process per revision on the same Apple M3 / JAX 0.4.33 environment
gave the following measurements. The updated run includes retained response
projection, established dependencies, and paired redundancy comparisons.

| Measurement | Starting revision `fc16572` | Updated HSM |
| --- | ---: | ---: |
| Selected-step compilation | 8.480 s | 10.152 s |
| Warm six-action prefix replay | 1.282 s | 1.623 s |
| Catalogue compilation | 6.633 s | 8.332 s |
| Warm catalogue HSM call | 0.403 s | 0.464 s |
| Process peak RSS (`/usr/bin/time -l`) | 1,455,947,776 bytes | 1,659,699,200 bytes |

Both runs retained 5,013 state bytes per game, one catalogue classification
call, and zero capacity overflow. These are single-run measurements of the
supplied scenario; timing and process memory vary between runs.

These CPU measurements do not establish the desired sub-10-ms synchronized
turn for `B=1024`. That goal requires a named accelerator, software stack,
percentile, warm-up/sample protocol, and peak-memory ceiling. Fixed-width JAX
control flow guarantees a static operation graph, not identical wall-clock
duration for every turn.
