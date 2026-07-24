# H-Group intent and architecture reconstruction

## Purpose and decision precedence

The canonical target is `src/obl/obl_train/conventions/h_group/**`: a Level-1 H-Group convention engine for standard two-to-five-player Hanabi that can inject convention shaping into RL while retaining both aggregate action classification and convention-specific evaluation detail. The direct modules under `src/obl/obl_train/conventions/*.py` are the currently active legacy verifier path, not the architecture to extend as the new HSM.

The intent developed through four decisive refinements:

1. The initial goal was persistent public H-Group reasoning rather than independent one-action predicates, with Play/Save ambiguity, waiting connections, obligations, aggregate training output, and per-convention diagnostics.
2. Strategy ranking was then excluded. The engine determines hard convention meaning, explicit priorities, and violations; RL learns which of several convention-valid actions is strategically best. The proposed `not-followed`/missed-opportunity category was removed. Follow and violation became independent masks; actions outside both masks receive no classification.
3. Local rule evidence and aggregate legality were separated. An action may locally express Play while locally violating Good Touch; peer Play/Save alternatives suppress one another’s failures, whereas higher-priority vetoes and explicit overrides resolve the aggregate result.
4. The final architectural decision replaced persistent semantic families and incremental contradiction repair with per-turn reconstruction. Only physical history, stable card identity, grounded repairs, lengths, and faults persist. At the beginning of every acting player’s turn, one chronological JAX replay compiles a guarded temporal constraint program, exact interpretations are streamed through propagation and DFS, current-actor outputs are aggregated, and all transient semantics are discarded.

Later decisions also made these points final:

- There is no separate Delayed Play type, family, mask, or note.
- Tempo is legal by default and MCVP is disabled by default.
- Trash may be established by grounded or convention-implied knowledge.
- A known-trash discard does not end Early Game.
- Save Principle does not erase the clue receiver’s observer-relative Good Touch inferences.

## Semantic boundary

The engine is a convention reasoner and classifier, not a strategy engine or action chooser. It must encode hard convention licensing, explicit obligations, explicit overrides, and physical legality. It must distinguish those from soft preferences, unsupported behavior, and out-of-scope rules.

Preferences such as which teammate should save, whether Play is strategically better than Save, color-versus-rank efficiency, or which of several legal clues scores better belong to RL and environment return.

Every card note, local diagnostic, and aggregate mask is computed from the current acting observer’s information. The actor’s hidden self-card identity, raw deck order, and favorable later outcomes may be available to physical simulation or debugging, but may never license or forgive an actor-facing action. Observation-equivalent states must produce identical HSM outputs.

The supported semantic baseline is standard Hanabi:

- Five colors and ranks with standard copy multiplicities.
- Five-card hands for two or three players and four-card hands for four or five.
- Slot `0` is the oldest/rightmost card; the highest occupied slot is newest/leftmost.
- Draws shift slots, so semantic claims must bind stable physical card IDs rather than mutable slots.
- A turn is one complete nonempty clue, discard, or play, subject to ordinary Hanabi legality.

Incomplete convention reasoning leaves both action masks unset; it never invents a violation. Only complete hard rules may prune retrospective worlds or emit convention-implied identity evidence. Otherwise an unimplemented convention could falsely turn a historical action into evidence about hidden cards.

## Notes, focus, and ambiguity

A current note is an observer-relative projection of the surviving semantic explanations for a card, after positive and negative clue information, public stacks and discards, exhausted copies, copy limits, uselessness, and convention evidence have been applied.

Notes are not authoritative event logs and are not persisted. They are reconstructed current summaries. Eliminated explanations do not constrain current actions, although their source and rejection provenance remain recoverable through replay diagnostics.

Literal clue facts and semantic reasons remain distinct. A card may carry simultaneous reason-labelled possibilities such as Play, 5 Save, 2 Save, Critical Save, Prompt, Self-Prompt, Finesse, Good Touch, Tempo, or Trash. Unary note masks are projections only; legality must consult retained joint explanations and prerequisite paths.

Every clue has one focus. At the historical pre-clue boundary:

```text
if no previously-unobtained card is touched:
    focus = leftmost re-touched card
elif exactly one previously-unobtained card is touched:
    focus = that card
elif multiple previously-unobtained cards are touched
     and one was chop immediately before the clue:
    focus = that chop card
else:
    focus = leftmost newly touched card
```

“Obtained” is semantic, not merely a positive clue bit: a Finesse can invisibly obtain a card. Focus should therefore normally be derived during replay, not stored as a universally authoritative event field.

When a card retains incompatible meanings, it must wait:

- A surviving protected Save meaning blocks both play and discard.
- A surviving Play explanation with unmet prerequisites blocks play.
- Mixed Save-or-Play ambiguity remains unsafe until actor-visible evidence removes the non-playable or protected alternatives.
- A lucky successful play does not retroactively make that gamble convention-legal.

## Play and connections

There is exactly one Play meaning:

```text
this card is promised to become playable
without requiring another clue
```

Immediate versus waiting is a derived property of a relational explanation, not a separate clue type, family, note label, or identity mask:

```text
PlayExplanation:
    target_card_id
    candidate_identity
    ordered_prerequisites
    connection_reason
    prerequisite_progress
    currently_ready
    provenance
```

A zero-length prerequisite path is ready now. A nonempty path contains already-accounted-for connecting cards or obligations. If any surviving Play interpretation still has an unsatisfied prerequisite, the target is not ready.

A projection such as:

```text
Play: {r4, y4}
```

is insufficient to decide readiness. The mask must inspect each identity’s joint ordered path.

One clue may jointly create a Play explanation and the Prompt/Finesse obligations that account for its connecting path. Those must be concrete dependency links, not a vague claim that the card is probably somewhere. Prompt, Self-Prompt, and Finesse are connection reasons and obligation types, not top-level focused alternatives to Play.

Prompt is checked before Finesse:

- Prompt uses an already-clued connecting card in another player’s hand.
- Self-Prompt uses an already-clued connector in the clue recipient’s own hand.
- If neither exists, Finesse may promise the reacting player’s leftmost untouched Finesse-position card as the blind connector.

Ownership must be uniquely inferable:

```text
1. Enumerate valid Prompt candidates.
2. If exactly one candidate can infer “this must be me,” create that Prompt.
3. If more than one could own it, create no Prompt.
4. If a Prompt was created, do not inspect Finesse candidates.
5. Otherwise enumerate valid Finesse candidates.
6. If exactly one can infer “this must be me,” create that Finesse.
7. If more than one could own it, the Finesse interpretation is invalid.
8. Do not create possible-owner branches or apply a hidden turn-order tie-breaker.
```

An ambiguous connection with no other valid focused meaning makes that clue a focused-family violation. If another Play/Save meaning survives, classification proceeds through that meaning.

Prompt/Self-Prompt takes priority over Finesse on the reacting turn. A current connection obligation compels the required play and vetoes unrelated plays, clues, and discards, except an urgent Save Principle-protected clue.

The semantic baseline specifies that Prompt candidates advance left-to-right: if the current matching candidate reveals as the wrong identity but nevertheless plays successfully, the chain continues to the next candidate.

Finesses do not stack. Giving a second Finesse to a player who already has an unresolved Finesse is a violation or contradiction:

- The original remains active.
- The second is not moved to another card.
- The obligations are not merged or narrowed.
- The original is not overwritten.

A Prompt and a Finesse may coexist in either order when they target different cards. The lifecycle and priority of multiple simultaneous Prompts remain unspecified.

## Chop, Trash, and Early Game

Chop is the oldest/rightmost unclued card. A fully clued hand has no chop and no normal convention discard. Known Trash is discarded before chop, but Trash never becomes or moves chop.

Known Trash may follow from actor-visible grounded evidence:

- Positive or negative clues.
- Fireworks and discards.
- Exhausted copies and copy feasibility.
- Other grounded actor-visible facts.

It may also follow from guarded convention-implied evidence. Convention evidence can establish that a physically possible identity is redundant because the conventionally needed copy is accounted for elsewhere and it would have been illegal to clue the actor’s card as that needed copy.

A card classified as known Trash cannot simultaneously retain a playable meaning in the intended output.

There is no invented ordering among multiple trash cards:

```text
trash_discard_target_set[player] =
    every card in that hand currently known to be Trash

if target set is nonempty:
    discarding any member follows Trash Before Chop
    discarding chop instead violates Trash Before Chop
    a protected chop card is not yet urgent for Save Principle
else if chop exists:
    chop is the convention discard target
else:
    there is no normal convention discard target
```

Early Game lasts until an actual chop/current non-trash chop card is discarded. Discarding known Trash does not end it.

Before the first actual chop discard, a discard violates Early Game if a hierarchy-legal Play/Save clue remains. When no such clue remains, an appropriate Trash Before Chop or chop discard may follow.

Tempo clues do not count as remaining clues for the Early Game discard gate.

## Focused Play, Save, and Tempo meanings

Play, 5 Save, 2 Save, and Critical Save are peer meanings of the focused clue. A clue follows the focused family if at least one supported peer meaning survives. It violates that family only when no supported focused meaning exists. A valid Save is not a failed Play, and failure of one peer branch is suppressed when another peer is valid.

Tempo is descriptive evidence on a supported Play meaning, follows Play by default, and has no separate note or classification mask. It does not become a violation unless enabled MCVP rejects it.

Save Clues are focused chop-card meanings:

- Every 5 uses a rank-5 Save, including a 5 that is intrinsically critical.
- An ordinary eligible 2 uses a rank-2 Save.
- A critical non-5, including a 2 made critical by loss of its other copy, may use a color or rank Critical Save.
- A unique playable card is obtained through Play, not a Save Clue.

The double-chop 2 exception is hard. From the clue giver’s actor-visible state, an identity is 2-Save eligible when:

```text
visible copies of that identity = 1
```

or:

```text
visible copies of that identity = 2
and both visible copies are current chop/discard targets
```

A rank-2 clue to either eligible target follows 2 Save. Once one copy is saved or clued, the other is no longer urgent because a protected copy exists.

In retrospective licensing, this may exclude that 2 identity from historical non-chop cards visible to the clue giver, but it cannot exclude the identity from the clue giver’s own hidden cards without knowledge the giver actually possessed.

## Good Touch, Save Principle, Tempo, and MCVP

Good Touch is a global clue veto applied after a valid focused meaning is found. It prevents useless, unsupported duplicate, or otherwise bad new touches from being treated as valid merely because the focus has a Play/Save explanation.

There is a specific non-violation case: after interpreting the clue, if every newly touched non-focused card is known Trash, the clue does not violate Good Touch. Re-touched non-focused cards need not be known Trash. The rule exists because the receiver can discard the new side touches rather than leaving them stuck as presumed future plays.

Known-Trash side touches pass Good Touch, so the Good Touch follow mask includes the clue when every other newly touched non-focused card has a supported future-play explanation.

Save Clue and Save Principle are different:

- Save Clue is a focused semantic meaning.
- Save Principle is a last-resort legality override.

Apply Trash Before Chop first. Only a protected card that is the target player’s current convention discard target is urgent enough to activate the override. Protected categories are:

- All 5s.
- Eligible unique or double-chop 2s.
- Critical cards.
- Unique actor-visible playable cards.

The override action must still use the correct H-Group mechanism:

```text
5                         -> rank-5 Save
ordinary eligible 2       -> rank-2 Save
critical non-5/critical 2 -> color or rank Critical Save
unique playable           -> Play, with zero or more prerequisites
```

The gate does not say the actor was required to save, and failing to save is not automatically a violation. It allows a correctly formed urgent clue to survive a Good Touch violation and take precedence over an otherwise compelled Prompt/Finesse response.

When Save Principle takes priority over otherwise-bad Good Touch, neither Good Touch mask includes the clue; the Save Principle follow mask does. Save Principle does not suppress enabled MCVP.

Save Principle is observer-relative:

- The clue giver may know that side touches are bad but legally overridden.
- The receiver does not account for the giver’s Save Principle exception and retains the Good Touch meanings they would reasonably infer for those side-touched cards.
- An observer who can already prove the touch bad keeps only override provenance, not an active Good Touch constraint.
- Later replay can stop trusting the side-touch explanation without rewriting what the receiver historically knew.

This deliberate downstream risk lets environment return teach agents to reserve the override for genuinely dire states without inventing a separate strategy penalty.

Tempo clues are legal by default. MCVP is an optional feature and is disabled by default so RL learns clue efficiency from game return rather than hard-coded shaping.

The name and polarity of the Tempo/MCVP configuration flags and the exact rules when the optional profile is enabled remain unresolved. The earlier forced-tempo, Prompt-order-repair, and Finesse whitelist is not the current default and must not silently reappear.

## Classification and precedence

Start with the environment legal-action mask and ignore NOOP for the acting player. For every action, compute local rule evidence and two independent aggregate booleans:

```text
follow_mask[action]
violation_mask[action]
```

There is no `not_followed` label, and the masks are not complements. An action outside both masks receives no classification.

The violation mask is the primary convention-cost/punishment surface. The follow mask primarily supports diagnostics, evaluation, ablations, and possible future positive shaping; the two need not be used symmetrically during training.

Local diagnostics preserve mixed evidence. For example:

```text
red clue focuses a playable r2
and newly bad-touches duplicate/trash r4s

Local:
    Play family: follow
    Good Touch: violation

Aggregate:
    follow = false
    violation = true
```

By contrast, peer suppression gives:

```text
valid Save meaning, invalid Play meaning
    focused family follow = true
    focused family violation = false
```

The precedence structure is:

1. Save Principle computes its urgency-gated override helper; it does not itself make failure to save a violation.
2. Playing a card supported by an established Prompt or Finesse follows that convention; those meanings do not impose action priority or make unrelated actions violations.
3. Good Touch vetoes bad clues unless the known-Trash side-touch rule or Save Principle applies. Optional MCVP is another clue veto when enabled.
4. Play, Tempo evidence, and the three Save meanings resolve at the focused-meaning surface.
5. Early Game controls discard availability before the first actual chop discard.
6. Trash Before Chop, chop, and no-chop rules classify discard targets.

Across exact viable interpretations, aggregation is conservative:

```text
follow_mask[A] = true
only if every viable, fully covered interpretation
positively classifies A as following
```

```text
violation_mask[A] = true
if any viable, fully covered interpretation
hard-forbids A
```

If an action does not follow in every retained interpretation and no retained interpretation establishes a violation, neither mask includes it. Unsupported or incomplete reasoning never invents a violation. An empty model set must not use vacuous truth; it enters explicit trust-relaxation or fallback handling.

The fixed classifier rows are:

```text
FOCUSED_CLUE
PLAY_RESPONSE
PROMPT_RESPONSE
FINESSE_RESPONSE
GOOD_TOUCH
SAVE_PRINCIPLE
MCVP
EARLY_GAME
TRASH_BEFORE_CHOP
```

There is no generic card-safety classifier. Play, 5 Save, 2 Save, Critical Save, Tempo, waiting status, and similar facts are semantic evidence rather than additional classifiers.

The HSM owns precedence and emits both final action masks and diagnostic rule masks:

```text
follow_mask[action]
violation_mask[action]
rule_follow_mask[rule, action]
rule_violation_mask[rule, action]
```

Callers must not reconstruct the final masks from the rule rows. Fixed semantic evidence contains:

```text
focused_meaning_mask[meaning, action]
    meaning = PLAY | FIVE_SAVE | TWO_SAVE | CRITICAL_SAVE

evidence_flags[action]
    TEMPO
    PLAY_READY
    PLAY_WAITING
    SAVE_PRINCIPLE_APPLIED
    KNOWN_TRASH_DISCARD
    CHOP_DISCARD
```

Forward current-turn classification and inverse historical source evaluation use these same declarative rows against the relevant actor's pre-action knowledge. Only a positively supported source meaning may emit convention-implied evidence. A violation may participate in source-trust relaxation. An action in neither mask contributes only its literal physical effects.

## Temporal model and immutable classification

Classification precedes the public transition and reveal:

```text
analysis_t =
    evaluate history through t - 1
    for acting_player_t

classify chosen action_t using analysis_t
apply convention shaping to acting_player_t only
step the environment
record literal event_t
```

The cooperative environment reward may stay shared. H-Group reward or cost is assigned only to the acting agent. Past classification and shaping are immutable.

If Bob plays because his complete pre-action HSM says he is Prompted or Finessed, then:

```text
Bob follow = true
Bob violation = false
```

A later reveal may show that Alice’s source clue was bad. Future replay can distrust Alice’s interpretation and remove its current evidence, but it cannot retroactively blame Bob, reveal Bob’s card to his earlier self, or change Bob’s reward. Literal history is never rewritten.

Replay therefore separates:

1. **Ontic state:** each stable card’s candidate physical identity throughout its lifetime.
2. **Epistemic state:** what each historical player could know immediately before each action.

A later grounded reveal constrains ontic identity from the card’s birth boundary but does not grant that knowledge earlier. Conversely, a historical teammate who could see the current observer’s hidden card may legitimately constrain its candidate identity through their action.

Historical inverse licensing asks:

```text
Under which assignments to the current observer's hidden cards
would the observed action have been conventionally licensed
from the historical actor's complete pre-action knowledge?
```

It does not ask whether the action happened to work in the completed world. Forward current-action classification and inverse historical licensing must use the same declarative rules, including:

```text
POSSIBLE(P):
    at least one assignment consistent with the actor's knowledge satisfies P

KNOWN(P):
    every assignment consistent with the actor's knowledge satisfies P
```

“Knows playable” requires `KNOWN(playable)`. A favorable eventual reveal cannot license a gamble that failed this test at action time.

## Persistent archive and grounded repairs

Per game, persistent HSM state contains only:

- Layout and episode metadata.
- Stable physical-card registry.
- Authoritative fixed-capacity canonical event tape.
- Fixed-capacity grounded repair tape.
- Valid lengths and numeric fault state.
- Optionally the cached exact or fallback result for the current actor.

It does not persist semantic families, exclusions, obligations, interpretation branches, projected notes, convention-derived identities, contradiction trees, completed leaves, or semantic checkpoints.

The event tape must reconstruct every historical pre-action boundary. It records, where necessary:

- Action kind, actor, target, and environment action ID.
- Clue attribute/value and touched stable card IDs.
- Acted stable card ID.
- Revealed identity and play success.
- New stable card ID and owner on draw.
- Historical hand ordering.
- Token, life, fireworks, discard, score, and deck effects where they cannot be derived safely.
- Valid event count and explicit history-overflow fault.

Stable IDs, not slots, anchor every constraint. The tape contains literal physical and observational facts, not hidden epistemic shortcuts. Raw deck order and the current observer’s unrevealed true hand never become knowledge inputs merely because the environment stores them.

Grounded card-local identity repair uses a separate tape, conceptually:

```text
repair_count                 [games, max_turns]
repair_card_id               [games, max_turns, repairs_per_turn]
repair_allowed_identities    [games, max_turns, repairs_per_turn]
repair_excluded_identities   [games, max_turns, repairs_per_turn]
```

For 25 identities, allowed and excluded sets fit packed `uint32` masks. A row means:

```text
new_domain =
    old_domain
    intersect allowed_identities
    minus excluded_identities
```

Neutral values are all identities allowed and none excluded. Rows for the same boundary and card coalesce by intersecting allowances and unioning exclusions. An empty result is a grounded contradiction or fault. A repair cannot apply before its card exists.

Repairs constrain ontic truth; history determines when each player learned the fact. Repair rows are not public events and never:

- Advance the event cursor.
- Consume a clue.
- Touch or focus a card.
- Create an obligation.
- Trigger inverse licensing.
- Count as a teammate action.
- Produce shaping.

They contain grounded facts only. Convention-implied evidence stays transient, time-gated, guarded, and provenance-bearing. Every repair capacity has an explicit overflow fault.

The precise indexing convention for initial deal, pre-action, post-action draw, and first card-existence boundaries—and the producer/admission policy for repairs—remain unresolved.

## Replay compilation and joint constraints

At the beginning of acting player `O`’s turn at cutoff `t`, replay consumes only real events through `t - 1`:

```text
canonical event history + grounded repair tape
                    |
                    v
       one chronological JAX scan
   compile a guarded temporal constraint program
                    |
                    v
       propagation + streamed exact DFS
                    |
                    v
 actor-O notes, local diagnostics, aggregate masks
                    |
                    v
        discard all transient semantics
```

The scan transiently reconstructs symbolic knowledge and obligations for every player, then returns only the current actor’s output. It does not restore checkpoints, rewind semantic snapshots, or run DFS backward through event history. DFS searches the compiled program after the one chronological scan.

Within each event:

```text
freeze historical actor's pre-action knowledge and obligations
→ evaluate observed action licensing
→ create guarded convention evidence
→ apply the literal physical event regardless of trust
→ update every player's available knowledge
```

An action cannot independently justify itself with evidence it emits. The exact atomic encoding that permits a clue to jointly establish its own Play path and Prompt/Finesse dependencies without circular self-licensing remains unresolved. The same boundary issue applies when Good Touch checks whether newly touched side cards are known Trash after the clue.

Independent unary domains are insufficient. The transient program must support:

- Allowed and excluded identities.
- Equality, inequality, and global Hanabi copy limits.
- Existential, `AtLeast`, `AtMost`, and exact-cardinality constraints.
- Guarded disjunctions and ordered stable-card witnesses.
- Obligation state and progress.
- Prerequisites on earlier interpretations.
- Action-license assumptions.
- Source event, actor, rule, availability turn, and provenance.
- Distinct grounded and `CONVENTION_IMPLIED` evidence classes.

For example:

```text
(a = R and b = B)
or
(a = B and b = R)
```

must not be flattened to:

```text
a in {R, B}
b in {R, B}
```

because the latter admits both cards taking the same identity. The same requirement applies to copy limits, existential saved-2 claims, connection witnesses, and branch prerequisites.

Convention-implied evidence prunes assignments only inside a trusted-source branch under the assumption that teammates follow the implemented hard conventions. It remains tagged `CONVENTION_IMPLIED`, never becomes equivalent to grounded evidence, and disappears when the source becomes untrusted. Its downstream dependants must remain guarded by the same provenance chain.

## Trust, contradiction, and fallback

Every source convention action has a guarded trust variable from the beginning:

```text
trusted(source_event)
    -> its interpretation and derived convention evidence are active

not trusted(source_event)
    -> retain only its literal physical effects
```

The solver should prefer explanations with no violated sources. If none exist:

1. Minimize the number of violated or untrusted source events.
2. Retain all equally minimal explanations.
3. Disable convention evidence derived from violated sources.
4. Preserve independent convention evidence.
5. Preserve historical beliefs needed to explain downstream actors.
6. Preserve every literal physical effect.
7. Never modify past rewards or costs.

This prevents Bob’s response to Alice’s bad clue from becoming independent evidence for a false identity when all of Bob’s support came from Alice, while preserving why Bob’s action was licensed at the time.

If selective minimum-violation solving is deferred, the safe fallback is a separate grounded feasibility program. When the fully trusted convention program is unsatisfiable, return grounded-only current state with zero convention shaping. Never label partial search as exact.

Minimum-source relaxation is mandatory before grounded-only fallback. Grounded fallback clears all HSM follow and violation masks.

## Exact search, JAX shape, and failure behavior

After compilation, the initial exact solver should:

1. Remove unary domain values.
2. Resolve forced singleton decisions.
3. Propagate guarded prerequisites.
4. Propagate lower and upper cardinality bounds.
5. Apply exact copy-limit feasibility.
6. Advance or reject obligations.
7. Reject contradictions.
8. Choose the next unresolved decision.
9. Visit interpretations with a fixed-depth DFS stack.
10. Verify every exact constraint at a candidate leaf.
11. Aggregate that leaf’s outputs.
12. Discard the leaf and continue.

There is no stored leaf list and no semantic `max_leaves` cap. The stack depth is statically bounded by the number of decision variables, but the number of completed interpretations is not capped. Exact relevance analysis should aggregate don’t-care subtrees whose assignments cannot affect a constraint or requested output.

The initial deterministic decision key is:

```text
source event
→ rule ID
→ stable card ID
→ identity or witness value
```

The first search optimization is most-constrained-first, breaking ties with that static key. Both orders must yield bit-identical outputs; a difference indicates order-dependent semantics or incomplete aggregation.

Initial branch merging is exact syntactic deduplication only. Two branches may merge only when their remaining domains, active guards, obligations and progress, violation assumptions, future-relevant provenance, and output consequences agree.

A bounded merge cache may stop taking entries when full and continue unmerged. Cache capacity may affect speed but never semantics.

The intended compiled shape is:

```text
jit(vmap(replay_one_game))
    ├── lax.scan over fixed-capacity history
    ├── lax.while_loop for propagation and DFS
    │     └── internal propagation loop
    └── pure result projection
```

Use:

- Packed identity bitsets.
- Integer enums.
- Fixed-shaped arrays.
- Explicit valid masks.
- Guarded sentinel indices.
- Monotone propagation.
- Numeric diagnostics.
- No Python strings or dynamic metadata in compiled state.

The player dimension stays within one game replay; batching is across games. Gradients stop through the discrete reasoning result.

Exact search remains exponential in the worst case, and batched `while_loop` execution runs until the hardest lane finishes. The supplied workload illustrates the risk:

```text
1024 environments × 128 rollout steps × 108 history rows
= 14,155,776 event-lane iterations per PPO update
```

before propagation or DFS. Approximate search work is:

```text
131,072 × average search nodes N × constraint rows C
```

so `N = 100`, `C = 1000` is already roughly 13 billion simple lane-constraint inspections.

The archive must therefore live once per environment rather than be copied into all rollout transitions. Compute one result per game turn and reuse it for policy-side consumption, selected-action classification, shaping, and diagnostics.

Required engineering includes:

- Packed masks.
- Strong copy and cardinality propagation.
- Relevance pruning.
- Exact don’t-care aggregation.
- Node, compile-time, and memory instrumentation.
- Microbatch and `lax.map` straggler benchmarks.

A watchdog may return `SEARCH_EXHAUSTED`; it must never return incomplete work as exact. Any event, repair, constraint, stack, provenance, diagnostic, or search capacity fault must be numeric and explicit and must clear HSM-derived hard masks, rewards, and costs for that lane.

Exact capacities and watchdog budgets remain unresolved.

## Deep module boundary and training timing

The external HSM interface is intentionally small:

```text
record_transition(
    archive,
    canonical_transition
) -> updated_archive
```

```text
evaluate_turn(
    archive,
    acting_player,
    legal_actions,
    cutoff
) -> HSMTurnResult
```

`HSMTurnResult` contains:

```text
current_actor_notes

follow_mask[action]
violation_mask[action]
rule_follow_mask[rule, action]
rule_violation_mask[rule, action]

focused_meaning_mask[meaning, action]
evidence_flags[action]

status
fault_code
fault_boundary
fault_rule
fault_action
fault_card_id

minimum_relaxation_count
relaxed_source_event_mask[max_events]

solver_stats[stat]
    NODES_VISITED
    LEAVES_VISITED
    PROPAGATION_PASSES
    MAX_STACK_DEPTH

capacity_usage[capacity_kind]
```

All fields are numeric, boolean, or fixed-shape note projections. Fault context reports the first fault with sentinel values for unused fields. The capacities decision owns the `capacity_kind` list and limits. There are no strings, free-form diagnostic dictionaries, stored solver branches, complete provenance graphs, chosen-action classification fields, or third action classification.

Downstream metrics are derived from `HSMTurnResult` as counts, sums, and maxima:

```text
chosen_follow_count
chosen_violation_count
chosen_rule_follow_count[rule]
chosen_rule_violation_count[rule]
follow_action_count
violation_action_count
focused_meaning_count[meaning]
evidence_flag_count[flag]
status_count[status]
fault_count[fault_code]
minimum_relaxation_count_sum
minimum_relaxation_count_max
solver_stat_sum[stat]
solver_stat_max[stat]
capacity_usage_max[capacity_kind]
```

Ratios and averages are computed later with explicit denominators. No metric is emitted for actions outside both masks, and no metric ranks actions or strategies.

Callers do not manipulate constraint arrays, transient player knowledge, obligation automata, provenance graphs, DFS stacks, propagation state, or merge caches.

Training, evaluation, and live or proxy play must produce the same canonical event encoding and invoke the same replay rules.

Compute and cache one actor analysis for policy-side use, chosen-action classification, convention reward or cost, and diagnostics. The HSM archive stays once per environment and is separate from IPPO training memory.

IPPO training memory retains the complete pre-transition reconstruction record required by the learner and exact historical replay, including the full wrapped environment state, observations, actions, and every other training or transition input needed to reproduce the recorded step. HSM integration must not replace that record with compact HSM outputs or references. Stored HSM-derived values are detached snapshots for training and diagnostics; the mutable archive and actor-analysis cache are not trajectory-owned and are never dereferenced during gradient updates.

OBL fictitious hidden-state sampling, branch archives, and HSM cache reuse are outside the initial production integration scope. The first integration target is IPPO high-entropy training.

If the environment auto-resets in `step`, record the terminal action and reveal from the pre-state and raw transition before replacing them with the new episode, then reset the HSM archive in lockstep.

The engine must output violation masks, but whether any configuration hard-masks violating actions at training or inference versus using only convention cost remains unresolved.

## Removed prototype inventory

Before its removal, the nested package was a well-tested component prototype,
not a production HSM. The following inventory is retained as design evidence
for the intended replacement; it does not describe files that remain in the
repository.

Its useful foundations are real:

- `config.py` derives two-to-five-player hand geometry and action-space sizes.
- `action_codec.py` dynamically encodes and decodes discards, plays, relative-target color/rank clues, and NOOP without a hard-coded 21-action layout.
- `transition.py` extracts and validates typed public transitions from pre-state, action, and post-state, including clue targets and touches, public removals, and identity-hidden draws.
- `card_registry.py` assigns stable IDs at reset, follows cards through compaction and zones, and allocates draws.
- `public_state.py` has fixed arrays for boards, stable-card locations, positive and negative clue masks, touch bundles, revealed identities, focus/chop-at-touch, and a small diagnostic trace.
- `semantic_memory.py` constructs observer-safe base domains: visible opponent cards are singleton identities; self hands use only public clue and remaining-copy information.
- `types.py` supplies registered-pytree fixed-capacity schemas for families, supports, exclusions, obligations, contradictions, and projected notes.
- `rules/focus.py` and `rules/chop.py` implement the slot orientation and four-case focus/chop helpers.
- `rules/play_clues.py`, `rules/save_clues.py`, the clue reducer, and `notes.py` provide a narrow first pass at direct or waiting Play, 5/2/Critical Save masks, family rows, and note projection.
- The nested tests strongly exercise action geometry, two-to-five-player local transitions, stable IDs, compaction and draws, malformed-input rejection, hidden-information boundaries, fixed shapes, focus/chop, and current play/save mask arithmetic.

These are reusable concepts and scenario tests, but most host implementations need translation into the new archive/replay core rather than incremental extension.

Actual semantic behavior is shallow:

- `FamilyKind.PLAY` and `FamilyKind.DELAYED_PLAY` are separate, directly contradicting the single Play meaning.
- A clue appends independent soft rows for `PLAY`, `DELAYED_PLAY`, `FIVE_SAVE`, `TWO_SAVE`, and `CRITICAL_SAVE`; it does not compile one joint focused interpretation.
- Waiting Play support is a narrow lookup against already-active Play rows. It creates no ordered connection path or dependency obligation and may reuse an ambiguous support card for several ranks.
- `families.py`, `exclusions.py`, `obligations.py`, and `contradictions.py` are allocation or append scaffolds. Good Touch, Trash, Prompt, Self-Prompt, Finesse, exclusions, contradiction detection, provenance repair, and lifecycle transitions are absent.
- Active possible and inferred domains are aliases of base domains; semantic evidence does not constrain them.
- Play and discard transitions leave semantic stores unchanged. Families and supports are never satisfied, broken, invalidated, superseded, or consumed.
- Note projection unions all active rows, including stale rows on cards already in discard or fireworks. It cannot express joint prerequisites.
- The note renderer uses `R,Y,G,B,P` while the package’s environment mapping is `R,Y,G,W,B`, mislabelling indices 3 and 4.
- Standard `[3,2,2,2,1]` copy counts are embedded in semantic logic, so the apparent layout abstraction does not imply variant support.

The removed architecture was explicitly incremental and anti-replay. `update_hgroup_state` consumed one transition and carried semantic stores forward. `public_state.py` declared its trace diagnostic-only. Its tests asserted advancement without replay and explicitly forbade event or replay logs, checkpoints, previous inference, repair epochs, rewind, semantic history, or recomputation fields.

The diagnostic trace is not authoritative:

- It omits action, clue, removal, draw, and board facts required for replay.
- It uses clue bundle counters rather than unique event IDs.
- It silently stops recording after capacity while state continues.

The code is JAX-shaped, not JAX-operational. State containers are pytrees, and tests only JIT an identity function over them. The actual path uses NumPy conversions, host dataclasses and registry objects, Python tuples, dictionaries, sets, loops, `int`, `bool`, data-dependent Python branches, and appenders that concretize counters.

No test JITs, vmaps, or scans transition extraction, registry updates, rule interpretation, store updates, note projection, or `update_hgroup_state`. The package cannot enter the jitted and vmapped training step without redesign.

The nested package had no consumer outside its own source and tests. `conventions/utils.py` routed verifier type `h-group` independently of that prototype.

`train.py`, `BaseConventionRewardWrapper`, adaptive constraints, policy or loss masks, evaluation, and proxy evaluation all use that legacy route or the direct `conventions/resolved.py` classifier. The wrapper state contains only raw environment state, not an HSM archive. Adaptive constraints are two-player-only and reject Prompt. No bridge or parity suite connects the nested Python prototype to the bundled reference H-Group implementation.

The implementation history confirms the separation. The removed nested core was added from April through the May focus, Play/Save, and note work. A nested resolved action classifier was briefly added and immediately reverted in June; subsequent constrained-RL integration developed the direct legacy convention path instead. Later training functionality therefore does not imply that the nested HSM advanced or became integrated.

The removed tests remain useful component evidence but did not prove production behavior:

- Many semantic tests seed fireworks, clues, or family rows directly instead of deriving them from chronological games.
- Waiting and note tests often hand-insert family rows.
- No nested test covers Good Touch, Prompt/Finesse obligations, contradictions, replay, candidate-action classification, production-wrapper/JaxMARL integration, JIT/vmap/scan execution, complete games, or parity scenarios.
- One notes “reordering” test projects the same state twice without reordering.
- Any replacement tests must not restore the anti-replay assumptions that enforced the opposite target architecture.

## Required replacement

The useful boundary is conceptual reuse, not preservation of the incremental core.

1. Retain or translate game geometry, dynamic action encoding, transition validation cases, stable-card identity, observer-safe information boundaries, focus/chop semantics, packed identity ideas, and useful scenario fixtures.
2. Replace the diagnostic trace and carried semantic stores with the authoritative canonical archive, grounded repair tape, explicit lengths and faults, and optional cached turn result.
3. Rebuild transition and registry state as self-contained fixed-shape JAX pytrees. Translate every reducer and rule from host NumPy or Python control flow to `jax.numpy`, `lax.scan`, and `lax.while_loop`, with genuinely static topology and capacities.
4. Replace family-row append logic with the temporal compiler, joint guarded constraints, source trust, obligation automata, exact propagation and DFS, and conservative aggregation. Play is foundational; do not preserve `DELAYED_PLAY` as an outward or internal semantic category.
5. Encode focused Play/Save/Tempo handling, Good Touch and its Trash exception, Save Principle, Trash Before Chop, chop, Early Game, Prompt, Self-Prompt, Finesse, source trust, and actor-relative forward/inverse licensing as shared declarative rules.
6. Make notes, local diagnostics, and aggregate masks pure projections of the exact current replay result. Preserve convention and family evaluation visibility without exposing solver internals.
7. Replace canonical `h-group` routing so reset, raw terminal-transition capture, archive update, turn evaluation, policy-side consumption, shaping, training metrics, evaluation, and proxy/live play share the new module and event encoding.
8. Add end-to-end chronological scenarios covering stale-source rejection, immutable historical classification, observer equivalence, Good Touch/Save override asymmetry, unique connection ownership, non-stacking Finesse, double-chop 2, convention-derived Trash, exact-search order invariance, fault-driven mask clearing, production-environment parity, and real JIT/vmap/scan behavior.
9. Benchmark compile time, memory, node counts, microbatching, and pathological batch stragglers before calling the system production-ready.

Do not route the target through the old flat predicates, preserve persistent semantic trees as a compatibility layer, or let the removed tests dictate the new architecture. The prototype was neither complete nor production-ready, but its codec, stable-card and public-transition concepts, observer-boundary tests, and fixed-shape discipline provide design evidence for the replacement.

## Explicitly rejected alternatives and scope boundaries

- No `not-followed` or missed-opportunity label.
- No assumption that not-following equals violation.
- No strategy ranking among convention-valid actions.
- No use of hidden self-card truth or hindsight to forgive an action.
- No rewriting past rewards or costs after later evidence.
- No persistent semantic families, obligations, notes, convention identities, contradiction trees, leaf arrays, or semantic checkpoints.
- No incremental branch mutation, recursive repair, checkpoint rewind, or backward DFS through history.
- No separate Delayed Play clue, family, note, or mask.
- No deterministic turn-order owner or unresolved possible-owner branches for ambiguous Prompt/Finesse connections.
- No merging, moving, or overwriting a second unresolved Finesse.
- No collapsing joint relations to independent unary domains.
- No fixed cap on the number of completed exact interpretations and no “first explanation wins.”
- No incomplete search presented as exact; faults clear HSM shaping masks.
- No unsupported convention treated as forbidden.
- No global erasure of receiver-side Good Touch inference under Save Principle.
- No rule that any discard ends Early Game; known-trash discard does not.
- No restriction of Trash knowledge to positive clues or grounded evidence only.
- No MCVP or old Tempo whitelist enabled by default.
- No automatic hard masking of violating actions unless a later configuration decision explicitly selects it.

## Open decisions

- Exact repair and event boundary indexing for initial deal, pre-action, post-action draw, and card birth.
- Who may emit a grounded repair and the exact admission and coalescing contract.
- Atomic same-event constraint semantics for a clue that jointly creates its Play explanation and connection obligations without circular self-evidence.
- The analogous post-clue/non-circular boundary for proving every newly touched non-focused card Trash in the Good Touch exception.
- Optional Tempo/MCVP flag names, polarity, and enabled behavior; whether old exceptions have any future role.
- Whether an always-legal Tempo clue counts against an Early Game discard.
- The local diagnostic state for the known-Trash Good Touch exception.
- Multiple simultaneous Prompt lifecycle and priority.
- Whether violation output is ever a policy hard mask or only a cost and diagnostic surface.
- Minimum hard-rule coverage required before exact convention shaping is enabled.
- Whether the first production implementation must support minimum-untrusted-source relaxation or may initially use grounded-only zero-shaping fallback.
- Concrete capacities and watchdog budgets for events, repairs, constraints, obligations, provenance, DFS, diagnostics, and caches.
