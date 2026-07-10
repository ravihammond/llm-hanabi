# H-Group Wayfinder Kickoff Brief

This is a decision-preserving kickoff brief for a fresh Codex session that has already invoked Wayfinder in **chart-the-map** mode. It is not a specification, an implementation plan, or a ticket decomposition. Its job is to give Wayfinder a reliable starting picture: what destination it should confirm, what is already settled, what the repository actually contains, and where genuine fog remains.

## 1. Purpose and candidate destination for Wayfinder to confirm

The effort is a restart of the canonical H-Group convention system under `src/obl/obl_train/conventions/h_group/`. The long-term product is an H-Group Level 1 semantic-memory and action-classification system that can inject convention costs into Hanabi reinforcement learning while retaining per-convention and per-family visibility for evaluation, diagnostics, and ablations.

The candidate Wayfinder destination is:

> Reach a decision-complete description of the canonical, actor-observation-sound H-Group system and its safe integration boundary, sufficient for a later session to write an implementation specification without inventing semantics or architecture.

Wayfinder should confirm or sharpen that destination before charting. In particular, it should decide whether “decision-complete description” ends at the semantic/classifier architecture and integration contract, or also includes a fully chosen static-shape/JAX representation and migration acceptance model. It should not assume that this brief itself is the destination artifact. This brief supplies settled decisions and identifies fog; Wayfinder’s work is to find the remaining route.

The intended system has two simultaneous outputs:

- aggregate, hierarchy-resolved `explicit_follow_mask` and `explicit_violation_mask` values for every legal action, suitable for training cost, evaluation, and optional experimental use; and
- retained local detail—convention/family interpretations, branch status, obligations, override provenance, uncertainty, and repair history—so aggregate results remain explainable and convention-specific metrics remain available.

The convention classifier is not a strategy engine. It says which legal actions explicitly express a known convention, which explicitly break one, and which are neutral. It does not rank convention-valid choices, infer a preferred teammate-turn allocation, or decide which strategically best action RL should learn.

## 2. Source authority and current repository snapshot

Use this authority order whenever sources disagree:

1. Later explicit user decisions from the 22-turn conversation.
2. Earlier explicit user decisions from that conversation.
3. Current semantic documentation under `docs/h-group/`.
4. Current code and tests, but only for implementation-state facts.
5. Historical plans and audits.
6. Assistant proposals, which are undecided unless the user explicitly accepted them.

The conversation contained no unanswered interview question. Some proposed questions were rejected or discarded; they are not requirements. The remaining open items listed later are implementation or architecture fog deliberately left for Wayfinder, not unanswered user choices masquerading as decisions.

The current semantic corpus is all Markdown under `docs/h-group/`. Particularly important anchors include:

- `docs/h-group/overview.md`, especially “Hanabi Rules” and “Game Setup”;
- `docs/h-group/figure-layout.md`, especially “Card Notes”;
- `docs/h-group/single-card-focus.md`, especially “New Cards”;
- `docs/h-group/delayed-play-clues.md`, especially “What ‘Playable’ Means”;
- `docs/h-group/good-touch-principle.md`;
- `docs/h-group/minimum-clue-value-principle.md`, especially “Tempo Clues”;
- `docs/h-group/save-principle.md`, especially “Violating Good Touch Principle”;
- `docs/h-group/2-save.md`, especially “When Multiple Copies are Visible” and “Double Chop 2’s”;
- `docs/h-group/prompt.md`, `docs/h-group/finesse.md`, and `docs/h-group/early-game.md`.

The historical architectural sources are:

- `agent-docs/plans/h-group-convention-injector-implementation-plan.md`;
- `agent-docs/plans/h-group-semantic-memory-subsystem-replacement-plan.md`;
- `agent-docs/audits/h-group-audit.md`;
- `agent-docs/audits/milestone-3-implementation-audit-2026-04-24.md`.

Treat both plans as intent and proposed architecture, not approved current design. Treat both audits as evidence about the states they inspected, not present-tense truth. The April milestone audit’s headings “Verdict,” “Checklist Audit,” “Findings,” “Test Audit,” and “What Counts As Done vs Not Done” are useful historical orientation, but the current repository audit takes precedence for what exists now.

The read-only repository snapshot used for this brief was branch `hgroup-ravi` at HEAD `ebf6fc60c04bd5f335375266c891f2a70c8504ec` (`chore: update agent config and repo guidance`). The only reported working-tree item was unrelated untracked `temp.txt`; it was not read. No tests were run. No web sources, external implementations, unrelated ADRs, GitHub state, or exhaustive Git history were consulted. Therefore “tested” below means tests exist and encode the stated behavior, not that they were executed successfully in this extraction session.

The root `AGENTS.md` deliberately separates two convention areas. Direct modules under `src/obl/obl_train/conventions/*.py` and their non-recursive tests are the legacy/current constrained-RL surface. The nested `src/obl/obl_train/conventions/h_group/**` package and its tests are the newer in-progress implementation. For this effort the nested package is canonical; direct modules are comparison and migration context, not implementation targets or semantic authority.

## 3. Why the work is being restarted

The earlier work produced useful substrate but stopped after a narrow focused-clue slice. It was organized too horizontally: foundations accumulated without an end-to-end semantic behavior reaching classification, memory update, repair, training, and evaluation. It did not produce the system now required by the clarified semantics. When implementation planning eventually occurs after Wayfinder and specification work, it must be organized as vertical semantic slices that prove coherent behavior through the relevant layers. That is a standing planning constraint, not authorization to design those tickets in this brief. The repository currently contains three layers that can be mistaken for one another:

1. Semantic documents describing H-Group Level 1 behavior, with a few ambiguities and inconsistent examples.
2. Historical plans and audits proposing a semantic-memory architecture and evaluating an earlier milestone.
3. Live training/evaluation routing that still selects flat legacy verifiers even when configuration says `VERIFIER_TYPE: "h-group"`.

The nested package is not the runtime H-Group classifier. It has public-event tracking, stable card identities, observer-safe base identity domains, fixed-capacity schemas, and focused play/save interpretation, but it has no action classifier, no live obligations or exclusions, no hierarchy resolver, and no contradiction/repair lifecycle. Meanwhile the live `ResolvedConventionClassifier` encodes the superseded model: fixed 21-action geometry, flat verifier aggregation, and a `not_followed` diagnostic that the user explicitly removed from the desired semantics.

The conversation also settled important questions after the historical plans were written: independent follow and violation masks; neutral legal actions; actor-observation soundness; a precise Save Principle gate; peer focused-clue meanings; unique Prompt/Finesse ownership; pre-reveal classification followed by observer-relative repair; conservative branch combination; and Early Game behavior after grounded-trash discards. Continuing an old milestone plan would silently preserve obsolete assumptions. The restart should retain proven substrate while re-deriving the remaining architecture from the accepted model.

## 4. Current implementation baseline

### Reusable nested-package substrate

The public/event layer is the strongest reusable part:

- `config.py:HanabiGameLayout` carries game topology.
- `action_codec.py:HanabiActionCodec` and `DecodedAction` derive actor-relative play, discard, and clue ranges from player count, hand size, colors, and ranks rather than assuming 21 actions.
- `transition.py:PublicTransition` and `extract_public_transition` convert pre/post environment states into typed public events, validate hand geometry and public deltas, and deliberately omit a draw’s hidden identity.
- `card_registry.py:CardRegistry` and `TrackedCard` assign stable deal-order card IDs through hand compaction, draws, plays, and discards.
- `public_state.py:initialize_public_state` and `apply_public_transition` maintain positive and negative clue information, touch history, chop-at-first-touch, slots/zones, public reveals, board counts, early-game state, and bounded diagnostics by stable card ID.

The observer-identity foundation in `semantic_memory.py` is also useful. `compute_base_identity_domain_for_observer` distinguishes visible opponent cards, hidden own-hand marginal domains, public revealed cards, and undealt cards. Remaining-copy calculations subtract public zones and visible opponents without consulting an observer’s own hidden truth. The hidden-information fixtures compare observation-equivalent worlds and are important regression anchors for the final actor-safe boundary.

`types.py` plus `support.py`, `families.py`, `exclusions.py`, `obligations.py`, and `contradictions.py` provide fixed-capacity, observer-batched schemas and append helpers for semantic provenance. They reserve enums and storage for families, exclusions, obligations, contradictions, resolution, visibility, projected note categories, monotonic IDs, padding, and sticky overflow faults. This is reusable schema experimentation, but not evidence that the corresponding semantics are operational.

The implemented semantic slice is focused-clue interpretation:

- `rules/chop.py:resolve_public_chop` finds the rightmost unclued card using environment slot orientation.
- `rules/focus.py:resolve_clue_focus` implements the present focus order: leftmost retouch when there are no new cards; the sole new card; chop when multiple new cards include chop; otherwise the leftmost new card.
- `rules/play_clues.py` computes immediate playable identities and delayed-play identities whose lower-rank connections already have active play/delayed families.
- `rules/save_clues.py` computes 5 Save, 2 Save including a visible-duplicate/double-chop case, and discard-count-derived Critical Save identity masks.
- `semantic_memory._apply_clue_semantics` applies these interpretations per observer and creates parallel Play, Delayed Play, 5 Save, 2 Save, and Critical Save family rows. `notes.py` projects and renders those five categories, preserving play/save ambiguity.

The existing tests cover configuration, action coding, public transition extraction, stable IDs, public state, hidden-information safety, fixed-shape types, identity domains, initialization/update helpers, focus/chop, focused play/save interpretations, and note projection. Real-env and malformed-transition fixtures are useful. Doc-shaped cases cover first clues and rank-5 chop saves. Some semantic tests seed prerequisite families directly, so they establish local helper behavior rather than end-to-end lifecycle correctness.

### What is absent or conflicting

There is no classifier under `conventions/h_group`. The nested reducer interprets a clue after it occurs; it does not classify all candidate actions from pre-action memory, emit independent follow/violation masks, resolve hierarchy, or identify neutral actions.

No production module outside the nested package/tests imports it. `conventions/utils.py:get_verifier` maps any verifier type containing `"h-group"` to direct flat verifiers. `constraints/adaptive.py:build_resolved_classifier_for_config` constructs `conventions/resolved.py:ResolvedConventionClassifier`, and `train.py`, `ippo_hdr.py`, evaluation helpers, proxy evaluation, and `BaseConventionRewardWrapper` remain on that route. `BaseConventionEnvState` stores only the raw environment state, not `CardRegistry` or `HGroupState`.

Most semantic schemas are inert. The reducer never appends exclusions, obligations, or contradictions. Good Touch, Prompt, Self-Prompt, Finesse, Trash Before Chop, hierarchy/chain progression, and repair exist only as vocabulary or empty projected slots. Plays and discards do not consume or invalidate old families. Derived possible/inferred caches are reset to the base identity domain rather than applying semantic families or exclusions. Delayed-play helpers find support card IDs, but `_apply_clue_semantics` discards that specific provenance and attaches only a generic clue-branch support.

JAX compatibility is currently structural, not operational. Tests can carry an already-built `HGroupState` through a trivial JIT identity, but transition extraction, registry updates, focus/rule reducers, appends, recomputation, and projection use Python control flow, conversions, dynamic objects, or strings that are not demonstrated inside the `jit`/`vmap`/`scan` path used by training. Topology support also diverges: nested geometry covers 2–5 players, while the legacy classifier hard-codes `N_ACTIONS = 21`, `CLUE_START = 10`, and `CLUE_STOP = 20`; standard five-rank copy counts are assumed in parts of the nested rules despite nominally more general layout fields.

## 5. Settled requirements and design decisions

These decisions are closed unless the user explicitly reopens them. Wayfinder should place them in its source of truth as constraints, not turn them back into interview questions.

### Classification contract

For each Hanabi-legal action `A`, compute two independent booleans:

```text
explicit_follow_mask[A]     # A expresses a known convention
explicit_violation_mask[A]  # A explicitly breaks a known convention

neutral A:
  follow = false
  violation = false
```

There is no `not-followed` class and no total allowed/disallowed partition. A failure to take a convention opportunity is not automatically a violation. The same action may locally follow one convention and violate another; only the hierarchy-resolved aggregate must obey the final precedence rules.

Training punishment is driven by explicit violation. Follow is retained primarily for diagnostics, evaluation, ablations, and possible future positive reward. The convention system does not make environment-illegal actions legal and need not hard-block violating legal actions at inference: the policy may still select one, after which the learning algorithm applies the configured convention cost. Reward size, optimizer/controller choices, and positive-follow reward are not settled here.

### Perspective and timing

Every card note, identity exclusion, obligation, and action classification is observer-relative. The classifier for an action uses only what the relevant actor can observe before the action. Hidden self-card truth may appear in debugging but can never forgive or condemn the actor. An unresolved Save-or-Play meaning blocks an unsafe play even when the hidden card would in fact play successfully.

Classification occurs before the public transition and reveal. Memory update and repair occur afterward. A later reveal cannot retroactively change the classification of an action that was compelled or permitted by the actor-observable state at decision time.

### Strategy boundary

All convention-acceptable actions count as acceptable at the relevant local layer. Do not encode heuristics such as “this valid save is worse than that valid play,” teammate turn allocation, or general strategic rankings. Explicit convention priorities—live obligations, Save Principle exceptions, GTP/MCVP vetoes, Early Game, and discard ordering—are constraints because the accepted semantics name them. RL chooses among remaining convention-valid or neutral actions.

### Persistent diagnostic semantics

Branches eliminated by public evidence remain inactive with reason and provenance. They stop contributing notes or licensing actions but are not erased from diagnostic history. The same rule applies to overridden GTP interpretations. Real actions and public evidence are immutable; derived semantics are repairable.

## 6. Exact classifier, semantic-memory, hierarchy, ambiguity, obligation, and repair model

### Observer-relative semantic memory and branch lattice

The conceptual model is one semantic tree over the public table **per observer**. A node/branch represents one coherent interpretation of clue families, identity possibilities, dependencies, obligations, and contradictions from that observer’s information. The JAX target is a bounded static-shape branch lattice with per-game/per-observer arrays such as `branch_active`, family rows, support links, obligations, contradiction state, and uncertainty flags. Each live branch is a complete observer-relative semantic state, not an independent loose note.

Public facts include stable card IDs, all real clue/play/discard actions, positive and negative clue information, stack and discard state, revealed identities, seating/turn state, and physical hand movement. These are never repaired away. Derived facts include family interpretations, inferred labels and exclusions, dependency supports, projected notes, obligations, and contradiction resolutions. These may be invalidated or rebuilt from surviving provenance.

Capacity overflow must not manufacture confidence. If a branch-dependent representation overflows, mark the affected scope uncertain. Neutralize hard violations that depend on the missing branch alternatives, while preserving unrelated grounded actor-observable violations and certain gates/obligations. Exact capacities and uncertainty scoping are still fog, but this conservative semantic behavior is settled.

### Focused-clue peer family and dependency structure

Play, Delayed Play, Tempo Play, 5 Save, 2 Save, and Critical Save are peer interpretations of one focused clue. They must be evaluated together. A failed peer hypothesis is not itself a violation when another peer gives the clue a valid shape. The focused-clue family violates only when no valid peer branch explains the clue, subject to higher-level vetoes.

Prompt and Finesse are not focused-clue peers. They are dependent obligations created to support a Play or Delayed Play connection chain. One clue may simultaneously create a Delayed Play branch and the Prompt/Finesse obligations that make that branch valid. Consequently clue legality is evaluated after applying the clue’s full H-Group interpretation, not merely against pre-clue memory. Every dependent obligation needs a concrete support edge back to its Play/Delayed source; “the connector is probably somewhere” is insufficient.

A finesse conventionally touches the finessed card. If the same player later receives another valid finesse, the target is the next leftmost untouched finesse-position card.

### Accepted hierarchy

Resolve local results in this order:

```text
0. Environment Hanabi legality (ignore acting-player NOOP)
1. Save Principle gate (helper/override, not an ordinary mask)
2. Turn obligations: Prompt / Self-Prompt > Finesse
3. Card-level play/discard gates for unresolved meanings
4. Global clue vetoes: Good Touch Principle (GTP) and
   Minimum Clue Value Principle (MCVP)
5. Focused clue peer family:
   Play / Delayed Play / Tempo Play / 5 Save / 2 Save / Critical Save
6. Early Game discard gate
7. Discard order: Trash Before Chop > Chop > no discard when no chop/all clued
```

This hierarchy is not a general preference ranking. It only resolves explicit convention interactions. At a local layer, an action can still record both a positive family interpretation and a violation elsewhere. For example, a focused Play clue that unnecessarily bad-touches may have local `Play follow=true` and local `GTP violation=true`; absent an override, its aggregate is `follow=false, violation=true`.

Within each certain branch:

```text
aggregate_violation[A] =
    legal[A]
    AND any hierarchy-resolved clue/play/discard violation for A

aggregate_follow[A] =
    legal[A]
    AND any positive hierarchy-resolved clue/play/discard candidate for A
    AND NOT aggregate_violation[A]
```

Combine the branch-level results conservatively:

```text
if grounded actor-observable violation:
    violation = true; follow = false
else if every certain active branch violates:
    violation = true; follow = false
else if at least one certain branch follows
        and no certain branch violates
        and no uncertainty/overflow could hide a violation:
    follow = true; violation = false
else:
    follow = false; violation = false   # neutral
```

Uncertainty in one dependent family does not erase an unrelated grounded violation. Conversely, a missing/overflowed branch cannot be treated as proof that every possible interpretation violates.

### Save Principle and the exact override gate

Save Principle applies only to the receiver’s **current convention discard target after Trash Before Chop**, not merely a structurally chopped card and not a vague prediction that a card may eventually be discarded. The protected classes are all 5s, unique 2s, critical cards, and unique playable cards.

```text
Trash Before Chop
  -> receiver's current convention discard target
  -> if that target is protected, Save Principle may override GTP
```

For candidate action `A`:

```text
save_override_action[A] =
    A is a legal clue
    AND its focus is the receiver's current target after Trash Before Chop
    AND the focus is a protected Save Principle card
    AND A uses the required H-Group mechanism
```

The mechanism is exact:

```text
5                     -> rank-5 Save clue
ordinary unique 2     -> rank-2 Save clue
critical non-5        -> color or rank Critical Save clue
unique playable       -> Play or Delayed Play clue, not a Save clue
```

A remaining second-copy critical 2 also retains a distinct `critical_save_branch`; do not collapse that Critical Save interpretation into the ordinary 2 Save branch. It participates as a peer meaning and preserves its own diagnostic/provenance path even when clue shapes overlap.

A valid override licenses the clue and changes GTP’s local status to diagnostic `overridden`: neither follow nor violation. It does not globally erase GTP history. It suppresses GTP for that action, but it does **not** suppress MCVP unless a separately named Tempo exception applies. It also does not make saving compulsory for aggregate classification and does not punish every failure to save; it is a last-resort legality/priority exception, not a generic “must choose this action” mask.

Observer-relative notes are retained. The receiver still records receiver-facing Good Touch notes on side-touched cards because those are the receiver’s honest inferences. An observer who can already prove those touches bad stores GTP only as overridden provenance, not as an active meaning that licenses later action. Later public evidence repairs the receiver’s wrong derived notes observer-relatively; they are never globally deleted just because another observer knew better.

For 2 Save, the final eligibility rule supersedes looser documentary “unique” and “double chop” wording. An identity is eligible when the actor-visible copy count is one, or when it is two and **both visible copies are current convention discard targets after Trash Before Chop**. A rank-2 clue to either eligible target follows 2 Save. Once one copy is saved/clued, the other is no longer urgent because a copy is protected.

### MCVP and the closed Tempo whitelist

MCVP requires a clue to get a new Play or Save card. A Tempo clue violates MCVP by default; usefulness is not enough. Only named exceptions are permitted:

- forced tempo: the actor cannot discard—examples include eight clue tokens or no legal discard target because all cards are clued/unplayable—and no normal Play/Save clue is available;
- prompt-order or self-prompt-order correction that prevents a later known bad Prompt order or immediate known misplay;
- filling an already-clued playable when no legal new-card clue is available;
- a genuine finesse-purpose clue that creates a **fresh** Finesse obligation on the correct untouched finesse-position card.

For the finesse exception, the invisible finessed card counts as the newly gotten card. If no fresh obligation is created, the clue remains a Tempo/MCVP violation. MCVP must be configurable for ablation, but its configuration API and default experimental behavior remain open.

### Trash Before Chop, chop, and Early Game

“Known trash” means grounded-known trash. It need not have been positively touched. Negative clue information combined with public stacks/discards may prove trash—for example, excluding white and green can leave only colors whose relevant stacks are already complete. Trash and playable meanings are mutually exclusive.

For an actor, the current trash target is a set containing every card the actor can ground as trash. Discarding any member follows Trash Before Chop; no undocumented ordering exists among multiple grounded-trash cards. Discarding chop while this set is nonempty violates Trash Before Chop. A protected chop is not currently urgent, so Save Principle cannot override GTP for it until the grounded-trash set is empty and that protected card becomes the current target.

Early Game is the period before the first actual chop/current non-trash chop discard. Before that transition, a discard violates Early Game if at least one Play or Save clue survives the higher hierarchy and is legally available. Discarding grounded-known trash under Trash Before Chop does **not** end Early Game. This later explicit decision resolves the ambiguity in `docs/h-group/early-game.md`, whose definition says “discarded their chop card” but whose first solution loosely says only “because Bob discarded.”

When there is no grounded trash, normal chop is the rightmost unclued card. When all cards are clued and there is no chop, the hierarchy must represent the no-discard condition rather than inventing a target.

### Ambiguity and play/discard gates

If a card has multiple live meanings, non-playable meanings must be ruled out using public information before the card can safely be played. Live unresolved Save, Delayed Play, mixed Save-or-Play ambiguity, or an unsupported blind play can therefore veto a play/discard. Branches eliminated by evidence become inactive diagnostics and cease constraining action.

Prompt/Finesse connector ownership is intentionally strict and has no turn-order tie-break or deferred “possible owner” branch:

```text
for each needed connector:
    1. Examine Prompt candidates first.
    2. If exactly one can infer "this must be me", create Prompt.
    3. If multiple Prompt owners are plausible, create none.
    4. If Prompt exists, do not examine Finesse.
    5. Otherwise examine Finesse positions.
    6. If exactly one owner is plausible, create Finesse.
    7. If multiple owners are plausible, the finesse is invalid;
       create no obligation and no possible-owner branches.
```

If ambiguous ownership leaves no other valid Play/Save peer meaning, focused-family follow is false and violation is true. If another peer meaning validly explains the clue, judge the family through that meaning.

Live turn obligations compel their required play now. Prompt/Self-Prompt takes precedence over Finesse. A live obligation vetoes unrelated plays, discards, and clues, except that a valid Save-Principle-protected clue may interrupt it. This is an explicit convention priority, not a strategic ranking.

### Post-transition reconciliation and repair

After every actual clue, play, or discard, every observer reruns consistency against public facts. Preserve:

- the actual action sequence;
- positive and negative clue facts;
- stacks, discards, tokens, and stable physical card IDs;
- revealed identities;
- support and diagnostic provenance.

Repair or invalidate only derived families, obligations, dependency supports, inferred identity labels/exclusions, projected notes, and contradiction results. A broken source invalidates only its dependent subtree; unrelated peer meanings from the same clue survive. Dead meanings remain inactive diagnostics, never live violations merely because later evidence disproved them.

Required concrete repair behavior is:

```text
wrong-but-playable Prompt
    -> consume that candidate;
       advance to the next eligible left-to-right candidate
       if the promise can still hold;
       otherwise BROKEN_PROMPT

Finesse reveal outside expected identity mask
    -> BROKEN_FINESSE, even if the played card happened to succeed

required connector discarded
    -> obligation failure, even if its identity matched

misplay or impossible promise
    -> break the source support and invalidate dependents only
```

This repair never changes the earlier action classification. If Bob was compelled by the pre-reveal actor-observable state to perform a Prompt/Finesse play, that action remains `follow=true, violation=false`; the reveal only determines subsequent semantic memory and obligations.

## 7. Scope boundaries, non-goals, legacy exclusions, and workflow constraints

The canonical implementation target is the nested `conventions/h_group` package and the integration seams required to make it the actual training/evaluation system. The direct flat modules, `conventions/semantic.py`, and `conventions/resolved.py` may be studied for outward contracts and migration hazards, but their heuristics and old labels are not the desired semantic implementation. Do not fold the direct legacy and nested H-Group test areas together as though they were one codebase.

Out of scope for semantic classification are general strategy quality, action ranking among convention-valid choices, teammate scheduling, “missed opportunity” punishment, hidden-truth outcome grading, and arbitrary Tempo usefulness. External H-Group implementations are non-authoritative and were intentionally not audited here. The desired system is H-Group Level 1 as clarified by the accepted decisions, not a wholesale implementation of every advanced convention.

This extraction session did not implement code, run tests, write a spec, design tickets, invoke Wayfinder, or touch GitHub. In the fresh Wayfinder session, follow Wayfinder’s own planning boundary: establish the destination, map decisions rather than implementation work, keep genuine fog as fog until a precise question is visible, and do not silently convert this brief into a pre-sliced ticket plan.

Repository-wide execution rules still apply later: use `uv`, start with the narrow nested H-Group test scope for nested-only work, and broaden only when shared integration surfaces justify it. Those are future validation constraints, not authorization to execute tests during charting.

## 8. Truly unresolved system questions and fog

The semantics above are settled. The following are genuine remaining questions that Wayfinder may need to sharpen, sequence, prototype, or leave as fog until dependencies clear:

1. **Static branch representation.** Choose branch-lattice capacities, branch identity and deduplication, enumeration/pruning rules, support graph encoding, and the exact scope of overflow/uncertainty flags. The conservative outcome rule is fixed; its bounded representation is not.

2. **JAX runtime architecture.** Decide which parts execute inside `jit`/`vmap`/`scan`, how `PublicTransition`, stable-card tracking, per-observer memory, diagnostics, and projection cross that boundary, and whether classification/update use one deep module or staged pure reducers. Current Python-heavy helpers cannot simply be assumed production-ready.

3. **Physical sharing of observer memory.** Semantics are unequivocally observer-relative, but storage could be complete per-observer states or common public memory plus observer overlays. The guide’s “everyone notes every card” language and the plans do not choose the physical representation.

4. **Delayed connection mechanics.** “Present and accounted for” is not a full algorithm. Support selection, connection ordering, competing chains, branch impossibility, and whether waiting state is an obligation or only dependency support require precise treatment consistent with the accepted branch model.

5. **Complete obligation lifecycle.** The ownership and named repair rules are fixed, but response windows, passback/self-passback if in Level 1 scope, consumption timing, cancellation, and all non-Prompt/Finesse contradiction cases need a complete state transition model.

6. **Tempo detectors.** The whitelist is closed, but the mechanical tests for forced tempo, prompt/self-prompt order repair, filling an already-clued playable, and fresh finesse purpose are not yet fully defined. They must not expand into a generic usefulness heuristic.

7. **Classifier and diagnostic APIs.** Choose concrete schemas for local convention outcomes, peer-family resolution, override provenance, branch uncertainty, aggregate masks, per-convention evaluation metrics, and the pre-action/post-action boundary. Preserve neutral outcomes and avoid reintroducing `not_followed` through naming.

8. **Canonical integration and migration.** Decide how the nested state enters environment reset/step, how `get_verifier`, `ResolvedConventionClassifier`, and `BaseConventionRewardWrapper` are replaced or adapted, how training and all evaluation routes select the canonical engine, and what compatibility is required for existing logging/configuration.

9. **Topology and deck assumptions.** The target game scope is standard Hanabi for 2–5 players. Decide whether arbitrary color/rank fields remain supported or are explicitly constrained, and eliminate fixed 21-action and implicit five-rank multiplicity assumptions from any route claiming general topology.

10. **Capacity/fault policy and provenance depth.** Decide per-store/per-card capacity semantics, whether one sticky overflow may suppress unrelated writes, trace-overflow behavior, parent support strength, local invalidation/fixpoint behavior, and what failures become metrics versus hard faults.

11. **Learning integration parameters.** MCVP must be ablatable, and explicit violation is the convention cost signal. Default ablation behavior, reward/cost magnitude, positive-follow use, controller compatibility, and experiment configuration remain deliberately unchosen.

12. **Acceptance evidence.** Define the minimum natural-history scenarios that prove focus, peer ambiguity, Trash Before Chop, Save override, Prompt/Finesse creation and ownership, pre-reveal classification, post-reveal repair, branch uncertainty, observer equivalence, and full runtime routing. Existing seeded unit cases are not sufficient by themselves.

## 9. Conflicts, risks, and evidence gaps

### Resolved source conflicts

- `docs/h-group/early-game.md` defines the transition using a chop discard but later says merely “because Bob discarded.” The later user decision controls: a grounded-trash discard does not end Early Game; an actual current non-trash chop discard does.
- `docs/h-group/2-save.md` speaks in terms of uniqueness and simultaneous chop. The later rule is actor-observation-visible count plus both copies being current convention discard targets after Trash Before Chop.
- `docs/h-group/save-principle.md` says Save Principle may “break any other principle or rule.” The accepted operational rule is narrower: a correctly formed urgent-target save overrides GTP; it does not automatically override MCVP, and it does not create a universal punishment for failing to save.
- Historical flat-verifier plans and live `not_followed` diagnostics conflict with the final independent-mask model. The conversation controls: neutral is real and lack of follow is not a violation.
- Any outcome-based or omniscient interpretation conflicts with the final observer boundary. Pre-reveal actor observation controls classification; post-reveal facts control only repair.

### Unresolved documentary defects

- The Level 1 guide does not fully define delayed-support competition, response windows, contradiction fixpoints, or Good Touch recovery after forced bad touches. Do not fill those gaps by treating a historical plan as semantic authority.
- `docs/h-group/good-touch-principle.md` Question 1 reportedly changes a stated Blue 3 chop card to Red 3 in the answer figure while continuing to describe Blue 3. Any extracted fixture must be corrected or quarantined explicitly.
- `docs/h-group/early-game.md` has a formatting corruption splitting “Save Clues” with a horizontal rule. Do not infer a semantic break from it.
- “New” normally means touched and previously unclued, while `docs/h-group/finesse.md` says an unclued finessed card does not count as new. The final gotten/new detector needs an explicit convention-aware definition.
- The guide’s exact note rendering and total note-category order are not fully specified. Historical plan fields such as Finesse Status may be useful proposals, not settled guide vocabulary.

### Implementation risks

- The string `"h-group"` currently routes to legacy flat verifiers, creating a serious false-confidence hazard for experiments.
- The nested state’s semantic stores advertise capabilities that the reducer never activates. Schema presence must not be confused with behavior.
- Append-only family state and absent repair can leave removed cards’ meanings active.
- Derived identity caches ignore semantic exclusions/families, so current projected notes cannot safely drive classification.
- Current operational code is not demonstrated JAX-compatible, while the actual wrapper step is compiled.
- Legacy 21-action constants conflict with 2–5-player topology; nested copy-count logic still assumes a standard deck in places.
- Capacity and sticky-fault behavior may turn one overflow into unrelated semantic loss.
- `config.DEFAULT_COLOR_MAP` and `notes._COLOR_LETTERS` reportedly disagree (`R,Y,G,W,B` versus `R,Y,G,B,P`), risking misleading diagnostics.

No tests were executed, so test presence is not proof of the current branch’s green state. The repository audit used targeted, representative reads rather than an exhaustive source dump. Historical audit findings dated April 2026 must be revalidated against current code before being used as implementation facts.

## 10. Relevant files, symbols, tests, and suggested Wayfinder Notes/skills

### Source and integration map

Use these as orientation points, not as a proposed ticket list:

- Public topology/events: `h_group/config.py:HanabiGameLayout`, `action_codec.py:HanabiActionCodec`, `transition.py:extract_public_transition`.
- Stable identity/public facts: `card_registry.py:CardRegistry`, `public_state.py:initialize_public_state`, `public_state.py:apply_public_transition`.
- Semantic root: `semantic_memory.py:initialize_hgroup_state`, `update_hgroup_state`, `compute_base_identity_domain_for_observer`, and `recompute_derived_caches`.
- Schemas/provenance: `types.py`, `support.py`, `families.py`, `exclusions.py`, `obligations.py`, `contradictions.py`.
- Current rule slice: `rules/chop.py:resolve_public_chop`, `rules/focus.py:resolve_clue_focus`, `rules/play_clues.py`, `rules/save_clues.py`.
- Projection: `notes.py:project_notes`, `project_notes_stub`, and `render_note_string`.
- Public package surface: `h_group/__init__.py`, which currently omits schemas, rule helpers, projection, and any classifier.
- Live legacy route: `conventions/utils.py:get_verifier`, `conventions/semantic.py:ConventionSemanticProviderResult`, `conventions/resolved.py:ResolvedConventionClassifier`, `constraints/adaptive.py:build_resolved_classifier_for_config`, and `conventions/base.py:BaseConventionRewardWrapper` / `BaseConventionEnvState`.
- Callers to account for: `train.py:make_train`, `ippo_hdr.py:make_train`, `utils.py:get_cross_play_scores`, `render_self_play_game`, `evaluate_belief_models`, `eval.py:evaluate`, `eval_folder.py:run_folder_eval`, and `proxy_eval/sample_crossplay.py:maybe_wrap_env_with_conventions`.
- Relevant configuration examples: `config/ippo.yaml`, `config/ippo_maxent.yaml`, `config/ippo_maxent_adaptive_constraint.yaml`, and `proxy_eval/eval_configs/conv.yaml`.

### Test and fixture anchors

Foundation and privacy anchors include:

- `tests/obl/obl_train/conventions/h_group/test_config.py`;
- `test_action_codec.py`, `test_transition.py`, `test_card_registry.py`, and `test_integration_cases.py`;
- `test_hsm_types.py`, `test_public_state.py`, `test_semantic_memory_helpers.py`, `test_semantic_memory_init.py`, `test_identity_domains.py`, and `test_update_hgroup_state.py`;
- `fixtures/integration_cases.py` and `fixtures/hidden_info_cases.py`.

Current semantic/projection anchors include `test_focus_and_chop.py`, `test_play_save_interpretation.py`, `test_note_projection_stub.py`, `test_notes_projection.py`, and `fixtures/doc_cases.py`. Legacy outward-contract and integration comparison tests include direct-path `test_resolved_classifier.py`, `test_adaptive_constraint_wrapper.py`, `test_adaptive_logging.py`, and `tests/obl/obl_train/constraints/test_adaptive_*.py`. Future acceptance needs natural transition histories and runtime integration coverage, not only directly seeded family rows.

### Suggested Wayfinder Notes

The map’s Notes should preserve at least the following standing guidance:

```text
Domain: H-Group Level 1 convention semantics for Hanabi RL.

Authority: later accepted user decisions in this brief, then earlier accepted
decisions, then docs/h-group, then current code/tests for implementation facts,
then historical plans/audits. Assistant proposals are not decisions.

Canonical target: src/obl/obl_train/conventions/h_group. Direct convention
modules and the current resolved classifier are legacy comparison/integration
surfaces, not semantic authority.

Invariant: classification is pre-transition and actor-observation-sound;
repair is post-transition and observer-relative. Preserve independent follow
and violation masks, neutral actions, family diagnostics, provenance, and
conservative uncertainty.

Planning boundary: find and resolve remaining decisions; do not implement the
destination while charting. Keep unspecifiable downstream questions as fog.
Refer to map/tickets by name, not bare issue numbers.

Validation boundary: no test result was established by this brief. When a later
implementation session validates nested-only work, use the repo's uv workflow
and the dedicated nested H-Group test scope first.
```

Suggested skills for future Wayfinder sessions are `domain-modeling` to keep terms such as family, branch, support, obligation, target, override, uncertainty, and repair precise; `grilling` for genuinely undecided semantics or API choices; `prototype` for a cheap static-shape branch-lattice/JAX experiment when behavior cannot be chosen abstractly; and `codebase-design` for the classifier/memory/wrapper seams. Use `research` only if a future map deliberately introduces an external evidence question; external implementations are not currently authoritative. Do not use `to-spec`, `to-tickets`, or `implement` merely because this brief is detailed—the candidate destination and frontier must be confirmed first.
