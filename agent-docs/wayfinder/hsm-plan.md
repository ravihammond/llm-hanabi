# H-Group intended system and current-state brief

## Purpose and governing chronology

The target is a canonical H-Group Level-1 convention engine under `src/obl/obl_train/conventions/h_group/` for standard two-to-five-player Hanabi. It must reconstruct convention meaning over time, produce observation-sound card notes, compute convention signals for the acting player, and preserve both aggregate training surfaces and per-convention diagnostic detail. It is not an action-selection policy: reinforcement learning remains responsible for choosing among actions that convention rules do not distinguish.

The semantic baseline is the corpus under `docs/h-group/`. The flat modules directly under `src/obl/obl_train/conventions/*.py` are legacy verifier code, not implementation targets. `conventions/semantic.py` and `conventions/resolved.py` are conceptual and integration context only.

The architecture evolved materially:

- `agent-docs/audits/h-group-audit.md` established why flat, stateless, mostly two-player verifiers cannot express persistent public interpretations, waiting connections, observer-relative knowledge, reconciliation, or multiplayer layouts.
- `agent-docs/plans/h-group-semantic-memory-subsystem-replacement-plan.md` and `agent-docs/plans/h-group-convention-injector-implementation-plan.md` then proposed a persistent current-state HSM containing families, exclusions, obligations, supports, contradictions, and derived notes, repaired by local invalidation rather than checkpoint rewind.
- The current nested package implements part of that milestone architecture.
- The decisive later design replaces the persistent semantic tree itself. The intended persistent state is now only a canonical physical event archive, stable card registry, and grounded repair tape. At the beginning of every acting turn, one chronological replay compiles a guarded temporal constraint program; exact interpretations are propagated and streamed through search; actor notes and masks are aggregated; all transient semantic branches, knowledge states, obligations, and provenance structures are then discarded.

This final replay design supersedes both existing plans wherever they require persistent semantic families, exclusions, obligations, contradiction records, derived notes, or local semantic mutation. It is not the rejected checkpoint/rewind design: it never restores an old semantic snapshot and never scans history backward during contradiction repair. It reconstructs from the immutable physical archive once per turn, then searches the compiled constraint program.

## Semantic contract

### Layout, identity, and observation boundary

The target is standard Hanabi:

- Two or three players have five-card hands.
- Four or five players have four-card hands.
- Slot `0` is the oldest/rightmost card.
- The highest live slot is newest/leftmost.
- Draws enter on the left and physical slots shift.

Every physical card therefore needs a stable ID from deal or draw until play or discard. Semantic constraints bind stable IDs, never mutable slots.

Every card note and every follow/violation result is computed from the acting observer’s information boundary. A note is what that observer believes the card’s owner ought currently infer, not omniscient truth and not merely a literal clue record. Different observers may have different semantic views of the same card.

Actor-facing reasoning may use public history, stacks, discards, clue tokens, direct positive and negative clue information, visible teammate cards, and convention-grounded deductions. It may not use the actor’s unrevealed self-card identity, raw deck order, or later outcomes as hindsight.

If two physical states are indistinguishable to the acting player under the same public history, their actor-facing notes, classifications, convention masks, and convention shaping must be identical. Cooperative environment outcomes and rewards may differ, as may explicitly omniscient debugging information. A lucky hidden-card gamble remains a convention violation when the actor’s information made it unsafe, even if it succeeds.

Notes are current projections, not history and not semantic source-of-truth. Only active, surviving explanations affect current notes or legality. Explanations eliminated by later evidence must remain visible in bounded diagnostics with their source and elimination reason, but under the replay architecture this is reconstructed from event and provenance constraints rather than stored as persistent inactive family rows.

### Focus and convention-level touch

Every clue focuses exactly one touched card:

```text
if no previously-unclued card is touched:
    focus = leftmost re-touched card
elif exactly one previously-unclued card is touched:
    focus = that card
elif multiple previously-unclued cards are touched
     and exactly one was chop immediately before the clue:
    focus = that chop card
else:
    focus = leftmost newly touched card
```

“New” is semantic, not merely a literal clue bit. A finessed card counts as invisibly touched or obtained. If a player receives successive finesses, the first finesse obtains the first leftmost untouched finesse-position card; the next finesse advances to the next leftmost untouched card. Two obligations should not be merged onto the same finesse-position card.

### One relational Play meaning

There is no separate Delayed Play clue type, family, note category, or identity mask. There is one Play meaning:

```text
this card is promised to become playable
without requiring another clue
```

Each surviving explanation retains the relation that makes the promise true:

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

A zero-length prerequisite path is immediately ready. A nonempty path contains already-accounted-for connecting cards or Prompt, Self-Prompt, or Finesse obligations in play order. Immediate versus waiting is derived from prerequisite progress.

A unary projection such as:

```text
Play: {r4, y4}
```

is not enough for legality; each identity’s joint path must remain available to the classifier. If any surviving Play explanation for the target still has an unsatisfied prerequisite, the target is not ready. A player must wait when immediate and waiting interpretations coexist.

For example, if red 1 is played and a focused rank-2 card could be immediate red 2 or yellow, green, or blue 2 connected through visible promised 1s, the player does not test red 2 while the connected alternatives remain live. Likewise, a card with live Play and Critical Save meanings cannot be played or discarded until public or convention evidence eliminates the protected meaning.

One clue can jointly create a Play explanation and the Prompt/Finesse obligations that make its connection path valid. Those dependencies must be concrete links, not a vague claim that a connector is probably present. The exact mechanism for validating this joint same-event interpretation without circularly consuming evidence emitted by the action remains unresolved.

### Chop, grounded trash, and discard targets

Chop is the oldest/rightmost unclued card. A player with all cards clued has no chop and convention does not license a normal discard.

Trash Before Chop is evaluated first. `grounded_known_trash` includes cards proved useless from positive clues, negative clue information, stacks, discards, exhausted copies, or other grounded actor-visible facts; it does not require a direct positive touch.

For example, negative white and green information can narrow a card to red, blue, or yellow, and completed red, blue, and yellow stacks can then prove it trash.

The current trash discard target is a set:

```text
trash_discard_target_set[player] =
    all live cards that player groundedly knows are trash
```

If the set is nonempty:

- Discarding any member follows Trash Before Chop.
- There is no rightmost, oldest, or other ordering among them.
- Discarding chop instead violates Trash Before Chop.
- A protected chop card is structurally save-relevant but is not yet the current discard target, so it is not urgent enough to activate a Save Principle override.

For the intended classifier, a card with a grounded `trash` meaning cannot simultaneously have a playable meaning. This narrows the guide’s broader Good Touch use of “trash,” which can label a duplicated touched card trash even while an instance is playable. That duplicate-risk state should not masquerade as `grounded_known_trash`; the vocabulary or semantic documentation needs normalization.

### Save meanings and Save Principle

A Save meaning is structurally attached only to a focused chop card. Whether that Save is urgent enough to activate Save Principle’s override is a separate decision based on the current convention discard target after Trash Before Chop.

The prescribed mechanisms are:

```text
all 5s
    rank-5 Save only

ordinary eligible 2
    rank-2 Save only

critical non-5, including a surviving 2 after its other copy is lost
    color or rank Critical Save

unique playable card at current discard risk
    unified Play explanation, with zero or more prerequisites
```

A 2 is eligible for 2 Save, from the clue giver’s observation, when:

```text
visible copies of that identity = 1
```

or under the explicit double-chop exception:

```text
visible copies of that identity = 2
and both visible copies are current chop/discard targets
```

A rank-2 clue to either eligible target follows 2 Save. Once one copy is saved or clued, the other is no longer urgent because one copy is protected.

In inverse reasoning, this may exclude that 2 identity from relevant visible nonchop cards, but never from the clue giver’s hidden cards without information the clue giver actually possessed.

Save ambiguity is conservative. A focused chop clue may simultaneously support Play, 5 Save, 2 Save, or Critical Save explanations. These are peers: failure to be Play is not a Play violation when a valid Save explanation survives. Any live protected alternative blocks unsafe play or discard until it is ruled out.

Save Principle is a legality override, not an action-ranking heuristic and not a rule that makes failure to save automatically punishable. Its override gate is active only when:

```text
the clue has a valid focused H-Group meaning
and the focused card is the target player's current discard target
    after Trash Before Chop
and the card is a protected 5, eligible 2, critical card,
    or unique playable card
and the clue uses the correct mechanism for that category
```

A valid protected clue may bypass Good Touch. The aggregate action follows and does not violate; the local Good Touch result is `overridden`, neither followed nor violated. Save Principle does not suppress MCVP unless a future explicit rule says so. It may also exempt a protected clue from an otherwise active Prompt/Finesse turn obligation because the protected clue is the higher-priority legality exception.

The override does not erase what the receiver reasonably inferred. If Bob receives an urgent blue Critical Save that bad-touches side cards, Bob’s observer-relative replay retains the receiver-facing Good Touch notes on those cards. An observer who can already prove the side touch bad retains only `overridden` diagnostic provenance, not an active constraint. Later evidence may eliminate Bob’s mistaken side-touch explanations.

### Good Touch and MCVP

Good Touch is a global clue veto after a valid focused meaning is found. A clue bad-touches when it touches already-useless cards or creates unsupported duplicates. A clue can therefore locally follow Play while locally violating Good Touch; absent Save Principle override, the aggregate clue violates and does not follow.

Good Touch reasoning must be reversible and provenance-bearing because later evidence or a valid override can defeat its exclusions.

Minimum Clue Value rejects clues that have no valid Play/Save content and normally requires at least one previously ungotten card to be played or saved. A tempo clue that only re-touches or fills already-obtained cards is an MCVP violation by default. The engine may not infer that a re-clue merely “looks useful enough.”

Tempo is legal only under a named exception:

- **Forced tempo:** the actor cannot conventionally discard—for example, at eight clue tokens or with no legal discard target because all cards are clued/unplayable—and no normal Play/Save clue is available.
- **Prompt-order correction:** without the tempo or Self-Prompt, a later Play clue would trigger a known bad Prompt/Self-Prompt order and immediate known misplay.
- **Fresh finesse:** the tempo-looking clue creates a new valid Finesse obligation on the correct untouched finesse-position card; that invisible card is the newly obtained card.
- **Playable fill-in:** an already-clued playable card is filled in when no legal new-card clue is available.

No fresh Finesse obligation means no Finesse exception. MCVP must be configurable for ablation. Save Principle suppresses Good Touch violations, not MCVP violations.

### Early Game

Early Game lasts until an actual chop/current non-trash chop card is discarded. A grounded-known-trash discard under Trash Before Chop does not end it.

Before the first actual chop discard, a discard violates Early Game when an already hierarchy-legal Play/Save clue is available. If no legal Level-1 clue exists, a valid trash or chop discard can follow. Only an actual chop discard transitions to Mid-Game.

### Prompt, Self-Prompt, and Finesse

Prompt, Self-Prompt, and Finesse are connection reasons and temporal obligations inside unified Play, not top-level focused clue meanings.

Prompt beats Finesse:

- A Prompt uses an already-clued matching connector.
- A Self-Prompt uses an earlier clued connector in the clue recipient’s own hand.
- When no valid Prompt exists, a Finesse may promise the reacting player’s leftmost untouched or unclued finesse-position card.
- Prompt notes expose current versus waiting chain state.

Ownership must be uniquely inferable:

```text
1. Check valid Prompt candidates first.
2. If exactly one candidate can infer “this must be me,” create it.
3. If Prompt ownership is non-unique, create no Prompt.
4. If a Prompt was created, do not check Finesse.
5. Otherwise check Finesse candidates.
6. If exactly one candidate can infer “this must be me,” create it.
7. If Finesse ownership is non-unique, the Finesse is invalid:
   create neither an obligation nor unresolved ownership branches.
```

There is no hidden seat-order tiebreaker and no deferred possible owner. An ambiguous connection clue with no other valid focused meaning violates the focused family; with another valid meaning, it is judged through that meaning.

An active Prompt or Self-Prompt is a compelled current play and takes precedence over Finesse. An active Finesse likewise compels its required blind play. Unrelated plays, ordinary clues, and discards violate the obligation, except for a currently valid Save Principle protected clue. The engine must not rank unrelated convention-legal actions when no obligation applies.

The documented Prompt semantics require the player to use the leftmost matching clued candidate. If it reveals as the wrong identity but plays successfully, the promise advances left-to-right to the next candidate.

If a compelled response later exposes a bad source clue, the reacting player’s original pre-action classification stays:

```text
follow = true
violation = false
```

Future replay may distrust the source clue and disable dependent evidence without rewriting past reward or historical knowledge.

### No strategy engine

General strategic preferences are not convention classifications. If several actions are convention-legal and no explicit priority applies, they remain available without ranking; RL learns which is strategically stronger.

Do not hard-code preferences such as:

- which teammate ought to perform an otherwise valid save;
- generic turn efficiency;
- color-over-rank clue preference;
- clue utility or urgency beyond explicit hard rules;
- whether an unrelated legal clue is strategically better than a legal play.

Explicit convention priorities—Save Principle overrides, active Prompt/Finesse obligations, Trash Before Chop, and Early Game’s discard gate—remain hard rules.

## Classification and diagnostics

### Independent masks, not a three-way label

There is no `not_followed` or missed-opportunity label. The public surface computes two independent masks:

```text
follow_mask[action]
violation_mask[action]
```

A Hanabi-legal action may be neutral:

```text
follow = false
violation = false
```

Not explicitly following is not equivalent to violating. The violation mask is the punishment or cost surface. The follow mask is primarily for diagnostics, evaluation, ablations, and possible future positive shaping.

The engine must preserve local/sub-convention evidence even when the hierarchy changes the aggregate. For example:

```text
red clue focuses a playable r2
and bad-touches duplicate/trash r4s
```

Local diagnostics:

```text
Play             follow=true,  violation=false
Good Touch       follow=false, violation=true
```

Aggregate:

```text
follow=false, violation=true
```

Under an urgent valid Save Principle clue, the Good Touch row becomes `overridden` and the aggregate becomes:

```text
follow=true, violation=false
```

Per-convention diagnostics must remain available for Play explanations, 5 Save, 2 Save, Critical Save, Good Touch, MCVP and tempo, chop, Trash Before Chop, Early Game, Prompt, Self-Prompt, Finesse, overrides, unsupported rules, invalidated sources, and solver/fallback status.

They need stable links to source events, stable card IDs, identities or witnesses, prerequisite paths, and reasons. The precise fixed-shape diagnostic schema is not yet chosen.

### Hierarchy inside one complete interpretation

Start from the environment legal-action mask and ignore acting-player NOOP. Resolve convention logic in this order:

1. Compute the Save Principle override gate.
2. Enforce current Prompt/Self-Prompt, otherwise Finesse, while permitting a valid protected Save Principle clue.
3. Apply card-level Play, Save, and ambiguity gates to specific play and discard actions.
4. For clues, resolve the focused peer meanings: unified Play, 5 Save, 2 Save, and Critical Save.
5. Determine whether a tempo-shaped clue satisfies a whitelisted exception, without assuming Tempo is a separate semantic family.
6. Apply global clue vetoes: Good Touch unless overridden, then MCVP.
7. Apply the Early Game discard gate.
8. Apply Trash Before Chop, then chop, then no convention discard when there is neither trash nor chop.

A valid Save clue is not a failed Play clue. Peer branch failures are suppressed before focused-family output. The focused family follows when at least one supported explanation survives; it violates only when no supported focused meaning exists. Global vetoes can still turn a locally valid focused clue into aggregate violation.

### Aggregation across exact interpretations

For each viable, fully covered exact interpretation, the shared declarative rule classifies an action as:

- positively following or required;
- licensed but not positively following;
- hard forbidden;
- `UNKNOWN` or `OUT_OF_SCOPE`.

Then:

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

If an action follows in one interpretation but is merely licensed in another, it is neutral. If any required rule is unsupported or unknown, hard shaping for the affected action is disabled rather than treating missing implementation as a prohibition.

An empty model set must not trigger vacuous truth; it enters explicit trust-relaxation or safe fallback handling. This universal-safety rule applies both to current classification and to the historical actor-knowledge checks used by inverse reasoning.

## Replay architecture

### Persistent archive, transient semantics

Per game, persistent HSM state contains only:

- game layout and episode metadata;
- stable physical card registry;
- canonical fixed-capacity event tape;
- grounded fixed-capacity repair tape;
- valid lengths and numeric fault state;
- optionally one cached exact result for the current actor, so all consumers use the same analysis.

It does not persist observer families, exclusions, Prompt/Finesse obligations, interpretation branches, projected notes, convention-derived identities, contradiction-repair trees, or completed interpretation leaves.

```text
canonical event history + grounded repair tape
                    │
                    ▼
       chronological fixed-capacity scan
   compile guarded temporal constraints
                    │
                    ▼
      propagation + streamed exact DFS
                    │
                    ▼
 current actor notes, local diagnostics,
 follow/violation/neutral-or-unknown masks
                    │
                    ▼
         discard transient semantics
```

The history scan is chronological once. DFS operates on the compiled constraint program, not by moving backward through events.

### Canonical event tape

The event tape must be sufficient to reconstruct every historical pre-action boundary and include at least:

- action kind, actor, target, and environment action ID;
- clue attribute/value and touched stable card IDs;
- acted stable card ID;
- revealed identity and whether a play succeeded;
- new stable card ID and owner after a draw;
- historical hand ordering;
- token, life, fireworks, discard, and other public effects when they cannot be safely derived;
- valid event count and explicit history-overflow fault.

Literal physical effects are always retained even when the action’s convention explanation is later rejected. Focus is normally derived during replay because whether a card was already obtained may depend on an earlier invisible connection.

### Grounded repair tape

The shared repair tape contains only grounded card-local ontic constraints:

```text
repair_count                 [games, max_turns]
repair_card_id               [games, max_turns, repairs_per_turn]
repair_allowed_identities    [games, max_turns, repairs_per_turn]
repair_excluded_identities   [games, max_turns, repairs_per_turn]
```

For 25 standard identities, allowed and excluded sets can be packed `uint32` bitsets.

```text
new_domain =
    old_domain
    intersect allowed_identities
    minus excluded_identities
```

Neutral rows allow all 25 and exclude none. Rows at the same effective boundary for the same stable card coalesce by intersecting allowances and unioning exclusions. An empty result is a grounded contradiction or implementation fault.

A repair cannot precede the card’s birth. Initial-deal, pre-action, post-draw, and first-existence boundaries need one precise convention.

A repair is not an event. It never:

- advances the event cursor;
- spends a token;
- touches or focuses a card;
- creates an obligation;
- triggers inverse licensing;
- counts as a teammate action;
- produces shaping.

It may constrain latent identity from birth without becoming knowledge available to historical players at birth. Convention-implied evidence remains a separate transient, time-gated, provenance-bearing class. Every capacity overflow is explicit; no row may be silently dropped.

### Ontic truth versus historical knowledge

Replay maintains two planes:

1. **Ontic candidate state:** what each stable card actually is in a retrospective candidate world.
2. **Epistemic historical state:** what each player could know immediately before each historical action.

A later reveal constrains a card’s latent identity throughout its lifetime but never gives its owner that identity before the reveal. Conversely, another historical actor could see the current observer’s hidden card; under candidate assignment `w`, that actor saw exactly that assigned identity, so the actor’s action may legitimately constrain it.

Historical licensing uses:

```text
observed_action is licensed by
historical_actor_pre_action_knowledge(event, w)
```

not whether the action happened to work in `w`.

Under the assumption that historical teammates follow complete hard conventions, assignments incompatible with the observed action’s historical licensing are pruned from convention-consistent branches. The resulting evidence remains `CONVENTION_IMPLIED`; it never becomes literal clue, reveal, or grounded evidence.

The same declarative rule must implement current forward classification and historical inverse licensing. It needs explicit epistemic predicates:

```text
POSSIBLE(P): some assignment in the actor's feasible knowledge satisfies P
KNOWN(P):    every assignment in the actor's feasible knowledge satisfies P
```

An actor knows a card is playable only when playability holds throughout their feasible knowledge set.

### Chronological compilation boundary

At acting observer `O`’s turn `t`, replay reads real events only through `t-1`. The scan must:

1. Initialize latent domains, public physical state, copy counts, and symbolic knowledge for every player.
2. Apply grounded repairs at their effective card boundaries.
3. Reconstruct every player’s knowledge using only information available then.
4. Freeze the historical actor’s complete pre-action knowledge and obligations.
5. Generate every finite supported H-Group interpretation for the event.
6. Emit guarded interpretation, connection, obligation, and provenance constraints.
7. Evaluate the observed action through the shared licensing rule.
8. Emit convention-implied evidence with source, actor, rule, availability turn, stable-card references, and prerequisite literals.
9. Apply the literal physical event regardless of semantic survival.
10. Update player knowledge from the event.
11. Advance obligations.

The critical within-event boundary is:

```text
freeze pre-action knowledge
→ evaluate action licensing
→ create convention evidence
→ apply literal event
→ update player knowledge
```

An action cannot justify itself using independent convention evidence produced by that action.

### Joint temporal constraint program

Independent per-card domains are insufficient. The transient program needs:

- unary allowed and excluded identities;
- equality and inequality;
- global Hanabi copy limits;
- existential, `AtLeast`, `AtMost`, and exact-cardinality constraints;
- guarded disjunctions;
- ordered stable-card witnesses;
- obligation state and progress transitions;
- earlier-interpretation prerequisites;
- action-license assumptions;
- source event, actor, rule, availability, and provenance links;
- grounded versus `CONVENTION_IMPLIED` evidence classes.

For example:

```text
exactly one card in this frozen historical hand is B5
and exactly one other card is P5
```

cannot be reduced safely to two independent unary `{B5,P5}` domains. The same warning applies to saved-2 existentials, Prompt/Finesse witnesses, copy limits, and Play prerequisite paths.

Only complete hard convention rules may prune candidate worlds or emit convention-implied identity evidence. Physical legality, hard licensing, hard obligations, explicit overrides, soft strategy preferences, and unsupported or out-of-scope behavior must be distinct. Missing implementation returns `UNKNOWN` or `OUT_OF_SCOPE`, never `FORBIDDEN`.

### Source trust, contradiction, and immutable past shaping

Every convention source is guarded from the beginning:

```text
trusted(source_event)
    → convention interpretation and derived evidence are active

not trusted(source_event)
    → retain only literal physical effects
```

Prefer interpretations with no violated source. If none exist:

1. Minimize the number of untrusted or violated source events.
2. Retain all equally minimal explanations.
3. Disable evidence derived from those sources.
4. Preserve independent convention evidence.
5. Preserve historical beliefs needed to explain downstream actors.
6. Retain every literal physical effect.
7. Never alter past rewards or costs.

A compelled response cannot become independent proof of a false card identity when all its support came from a source later found invalid; provenance guards downstream inference.

If exact minimum-violation handling is deferred, the permitted safe first fallback is a separate grounded-feasibility program. When the fully trusted convention program is unsatisfiable, return grounded-only current state with zero convention shaping. Never present a partial or exhausted search as exact.

Classification always happens before the public transition and reveal. If Bob’s complete pre-action actor-visible state requires a play, Bob receives:

```text
follow = true
violation = false
```

A later misplay never changes it. Later replay may mark Alice’s source clue untrusted for current reasoning while preserving the beliefs that explained Bob’s historical action.

### Exact streamed search

After compilation:

1. Remove unary-domain values.
2. Resolve forced singleton decisions.
3. Propagate guarded prerequisites.
4. Propagate cardinality bounds.
5. Enforce exact copy feasibility.
6. Advance or reject obligations.
7. Reject contradictions.
8. Choose the next unresolved decision.
9. Visit one interpretation at a time with a fixed-depth DFS stack.
10. Verify exact constraints at each candidate leaf.
11. Aggregate notes and action classifications.
12. Discard the leaf and continue.

There is no fixed `max_leaves` and no stored leaf array. DFS depth is bounded by the statically bounded number of decision variables, but completed interpretations are not capped.

Initial deterministic choice order is:

```text
source event
→ rule ID
→ stable card ID
→ identity or witness value
```

The first search optimization is most-constrained-first with the static key as a tiebreak. Both orders must produce bit-identical results. Exact relevance analysis should collapse don’t-care subtrees rather than enumerate irrelevant own-hand assignments.

Residual branches may merge only when identity domains, active guards, obligation state and progress, violation assumptions, future-relevant provenance, and output consequences are equivalent. Identical unary projections are insufficient:

```text
(a=R and b=B) or (a=B and b=R)
```

is not independent `a,b ∈ {R,B}`.

The first implementation should use exact syntactic deduplication only. A bounded cache may stop accepting entries and continue without merging; capacity may affect performance, never semantics.

### JAX and failure semantics

The intended compiled shape is:

```text
jit(vmap(replay_one_game))
    ├── lax.scan over fixed-capacity history
    ├── lax.while_loop for propagation and DFS
    │     └── internal propagation loop
    └── pure result projection
```

Use packed bitsets, integer rule and fault enums, fixed arrays, valid masks, guarded sentinel indices, monotone propagation, numeric diagnostics, and no Python strings or dynamic metadata in compiled state. Discrete HSM output is stopped from gradient propagation.

Exact search remains exponential. At 1,024 environments, 128 rollout steps, and a 108-row horizon, padded scans alone imply:

```text
1024 × 128 × 108 = 14,155,776
```

event-lane iterations per PPO update before propagation or search. Approximate search work is:

```text
131,072 × N × C
```

lane-constraint inspections.

A batched `while_loop` normally continues until the hardest game finishes. Completed lanes remain masked, so one pathologically ambiguous game can stall the batch. This makes straggler, microbatch, and `lax.map` benchmarks necessary.

A 10–16 KiB archive per game is reasonable once per environment but would cost roughly 1.25–2 GiB if copied into all 128 transitions.

The design therefore requires one replay per game turn, reuse of its result, packed storage, strong propagation, relevance pruning, exact don’t-care aggregation, straggler benchmarks, and compile-time, memory, and node-count instrumentation.

A watchdog may report `SEARCH_EXHAUSTED` but cannot return incomplete work as exact. History, repair, constraint, stack, provenance, or search faults neutralize HSM hard masks, rewards, and costs for the affected lane.

### Deep public interface and timing

The semantic engine should expose only:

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

- current-actor note projections;
- aggregate follow, violation, and neutral-or-unknown masks;
- per-convention diagnostics;
- exact or fallback status;
- semantic violation summary;
- numeric fault;
- bounded solver diagnostics.

Callers do not manipulate constraints, transient player knowledge, obligations, provenance graphs, DFS stacks, merging, or propagation.

Training, evaluation, and live-play adapters must produce the same canonical event encoding and call the same replay module. Current actor analysis is computed once and reused for current-action classification, shaping, diagnostics, and any configured policy use.

Timing is fixed:

```text
analysis_t = evaluate history through t-1 for acting_player_t
classify chosen action_t using analysis_t
apply convention shaping to acting_player_t only
step the environment
record literal event_t
```

The cooperative environment reward may remain shared; H-Group shaping is actor-only. Past shaping is immutable.

Terminal transitions must be recorded from the pre-reset state and raw transition before an auto-reset replaces the episode, and the archive must then reset in lockstep.

The archive lives once per environment. Learner trajectories store compact HSM outputs or references rather than full history copies. OBL fictitious-state handling must preserve observation equivalence: observation-equivalent sampled hidden hands should produce identical actor-safe output, allowing cached online analysis to be reused where valid.

## Current branch: what exists and what does not

At current HEAD `6bf1db0`, the nested package is a substantial but isolated milestone implementation aligned with the now-superseded persistent-store plan.

### Reusable foundations

- `config.py` and `action_codec.py` derive dynamic action layouts for two-to-five players and four/five-card hands instead of assuming 21 actions.
- `card_registry.py` provides stable card IDs, slot compaction, draw assignment, and removed zones.
- `transition.py` performs detailed public pre/action/post validation and deliberately omits a drawn card’s hidden identity.
- `public_state.py` tracks board state, clue-positive and clue-negative domains, touch bundles, chop-at-touch, public reveals, stable locations, Early Game state, and an action trace.
- `rules/focus.py` and `rules/chop.py` implement the documented focus and chop primitives.
- `semantic_memory.py` computes observer-relative base domains: an observer’s own live cards remain clue/copy domains, visible opponent cards are exact, and removed public cards become exact.
- Initial play/save interpretation, fixed-shape schemas, structured note projection, and the scenario/unit test corpus are useful reference material.

These are reusable concepts and test cases, not a guarantee that the eager code can be lifted unchanged into the final compiled replay engine.

### Current semantic behavior

`types.py` still defines separate `PLAY` and `DELAYED_PLAY` family kinds. On each clue, `semantic_memory.py` appends one generic clue support and separate soft family rows for Play, Delayed Play, 5 Save, 2 Save, and Critical Save.

Delayed grounding finds prerequisite family and card IDs, but the reducer discards that dependency provenance; it creates no ordered path or obligation.

The reducer actively uses only family and support stores. Exclusion, obligation, and contradiction schemas and helpers exist but production updates never call them. Non-clue transitions preserve semantic stores byte-for-byte, so:

- played and discarded cards retain active families;
- nothing is satisfied, consumed, invalidated, deduplicated, superseded, reconciled, or repaired;
- re-clues append more rows.

Notes project active family masks, but the active possible and inferred caches are essentially copied from base domains rather than reduced through full semantics. The renderer also hard-codes `R,Y,G,B,P` while the environment order is `R,Y,G,W,B`, so standard color indices render incorrectly.

The public action trace silently stops writing after `max_turns` while the turn counter continues; it does not raise the explicit overflow fault required by the final architecture. Other semantic-store overflow is a sticky root fault that freezes later appends.

The exposed layout permits arbitrary positive color and rank counts, while semantic initialization and save logic assume standard five-rank Hanabi. The final scope should make the standard-topology contract explicit.

### Not production-JAX and not integrated

The fixed-shape state dataclasses are pytrees and can pass through an identity `jax.jit`, but the actual path is eager Python and NumPy:

- `PublicTransition` and `CardRegistry` are Python objects.
- Extraction uses dataclasses, enums, tuples, sets, and Python validation.
- Reducers use `int(...)`, `np.asarray`, NumPy mutation, and Python loops.
- Reset and update are not exercised under `jit`, `vmap`, or `lax.scan`.

There is no composite wrapper that atomically carries environment, archive or registry, and H-Group state. Tests manually coordinate extraction, registry update, and semantic update.

No production consumer outside the nested package and tests imports `HGroupState`, `initialize_hgroup_state`, `update_hgroup_state`, notes, codec, or registry.

`conventions/utils.py` maps every verifier type containing `h-group` to legacy flat Chop, Play, Save, GTP, and Prompt verifiers. `train.py`, `BaseConventionRewardWrapper`, evaluation, and cross-play therefore use the flat path.

The active `conventions/resolved.py` composes legacy masks, hard-codes 21 actions and clue IDs 10–19, and rejects Prompt.

The nested suite has 15 modules and roughly 251 test functions covering codec and layout, transitions, registry, public state, hidden-information boundaries, store shapes and faults, focus and chop, initial play/save ambiguity, and notes. It does not cover:

- production imports or integration;
- replay;
- action masks or rewards;
- family lifecycle;
- Good Touch;
- Prompt or Finesse;
- grounded trash;
- exclusions, obligations, contradiction, or trust repair;
- a complete-game semantic trace;
- reducer execution under compiled JAX control flow.

Several tests preload families or mutate state instead of reaching cases through legal history. One note-invariance test does not actually reorder the claimed card, and some topology scenarios skip unavailable combinations.

Relevant history:

- `a7936f6`: codec, transition, and registry;
- `5fb2c32`: real-environment fixtures and zone/draw corrections;
- `57b53f9`: persistent HSM schema and public layer;
- `5349c50`: focus/chop, play/save interpretation, and notes.

There have been no nested source or test changes since `5349c50`.

A temporary nested `resolved.py` adapter was added in `86462e5` and reverted in `2edef42`. The current flat resolver is deliberately legacy-facing. The `h-group` factory route predates the nested package and was never switched.

## Document and artifact status

Keep `docs/h-group/` as the Level-1 semantic baseline, but align it explicitly with the later decisions:

- Replace separate Delayed Play terminology and projections with one relational Play meaning and readiness/path display.
- Reconcile the guide’s duplicate-based “trash can be playable” wording with the grounded-trash classifier invariant.
- Encode unique Prompt/Finesse ownership, the double-chop 2 exception, actor-relative override notes, and exact tempo whitelist where absent.
- Correct known Good Touch and Early Game example defects and formatting errors.

Both current plans should be treated as superseded architecture documents, not edited as if their persistent current-state HSM were still the target. Their semantic vocabulary, stable-ID work, observation-safety requirements, provenance needs, and scenario corpus remain useful historical input.

`agent-docs/audits/h-group-audit.md` remains useful as historical gap analysis, not current implementation status.

The former milestone-3 audit is deleted at HEAD. Its historical content is available at:

```text
git show 6bf1db0^:agent-docs/audits/milestone-3-implementation-audit-2026-04-24.md
```

It must not be cited as current test or implementation evidence.

Older exported paths under `docs/` resolve to current `agent-docs/plans/` and `agent-docs/audits/`. `third_party/hanabi-bot` is now `third_party/willflame-bot`.

Willflame is a structural and scenario reference only. Do not import its rewind architecture, handcrafted clue ranking, urgency, move-selection policy, or higher-level conventions as Level-1 authority.

## Scope boundaries and rejected alternatives

The intended system excludes:

- the old flat verifier modules as implementation targets;
- a `not-followed` or missed-opportunity label;
- treating every non-follow action as a violation;
- strategy ranking among convention-legal actions, including “wrong teammate saved” or generic turn-efficiency penalties;
- hidden self-card truth or eventual outcome in actor-facing classification;
- deterministic ordering among known-trash cards;
- hidden seat-order or unresolved possible-owner branches for Prompt/Finesse;
- separate Delayed Play families, notes, masks, or clue types;
- a persistent semantic tree of families, exclusions, obligations, and notes;
- incremental branch mutation, recursive contradiction repair, checkpoint restoration, or retroactive reward repair;
- stored leaf arrays or a fixed completed-interpretation cap;
- treating missing rule implementation as proof of violation;
- globally deleting receiver-facing Good Touch inference under Save override;
- ending Early Game on a known-trash discard;
- merging branches merely because unary note projections match;
- allowing caches, overflow, or watchdogs to change exact semantics;
- allowing repair rows to behave like public events;
- letting an action consume independent convention evidence it just emitted;
- arbitrary Willflame levels, variants, or action-choice heuristics.

## Genuine unresolved decisions

- **Same-event connection co-validation:** a clue may jointly create its Play path and Prompt/Finesse dependencies, but it cannot license itself from independent evidence it just emitted. An atomic guarded interpretation whose pieces are co-validated is the apparent representation, but this was not explicitly settled.
- **Local Save meaning versus override urgency:** current discard-target status clearly controls Save Principle’s override. It remains unclear whether a structurally valid, clean Save clue to a chop card before it becomes the current discard target locally follows Save while merely lacking override authority, or whether it is not yet a valid Save action at all.
- **Tempo representation:** tempo legality and its whitelist are settled; whether Tempo is a top-level focused meaning, a unified-Play subtype, or only an MCVP shape and exception flag is not.
- **Policy masking:** violating actions remain selectable at inference and receive training cost, but cached output was also named for policy action masking. Whether hard masking is optional, training-only, or disallowed is unresolved.
- **Grounded repair authority:** the repair tape’s shape and effect are settled, but who emits repairs and the exact admission criterion for grounded rows are not.
- **Trust-relaxation phase:** minimum-violated-source solving is the full target, while grounded-only zero-shaping fallback is explicitly allowed initially if exact selective solving is deferred.
- **Capacities and watchdog budgets:** every overflow and fault must be explicit, but event, repair, constraint, stack, provenance, diagnostic, cache, and search budgets are unset.
- **Per-convention diagnostic schema:** detailed visibility and provenance are required, but row taxonomy, capacity, aggregation, and emitted metric names are unset.
- **Tempo versus Early Game:** it is unclear whether every whitelisted tempo clue counts as an available hierarchy-legal clue that blocks an Early Game discard, or whether only ordinary Play/Save clues do.
- **OBL history ownership:** observation equivalence is mandatory, but the exact archive, reference, and caching design for fictitious hidden-state samples is unsettled.
- **Physical versus convention legality API:** the system must distinguish them, but guide language such as “illegal” and “not allowed” still needs a consistent mapping into statuses and masks.
