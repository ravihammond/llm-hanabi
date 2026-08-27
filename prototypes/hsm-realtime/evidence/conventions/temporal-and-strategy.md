# Temporal and Strategy Convention Extraction

## Scope and evidence discipline

This note extracts normative and contract-relevant material from only:

- `docs/h-group/finesse.md`;
- `docs/h-group/delayed-play-clues.md`;
- `docs/h-group/early-game.md`;
- `docs/h-group/minimum-clue-value-principle.md`;
- `docs/h-group/other-general-strategy.md`;
- `docs/h-group/overview.md` where needed for base rules and information boundaries; and
- root `CONTEXT.md` to preserve repository vocabulary and flag disagreements.

It does not select an implementation interpretation. “Required” below is reserved
for source language such as **must**, **only allowed**, or **not allowed**.
“Default” preserves source language such as **normally**, **in general**,
**usually**, **probably**, or **should**. A default must not silently become an
unconditional violation rule.

The five-player base setting has four cards per hand. A player cannot see their
own physical card identities but can see every teammate's identities
(`docs/h-group/overview.md:17-24`). Slot zero is the oldest/rightmost card and
larger slots move toward the newest/leftmost card (`CONTEXT.md:163-165`); in a
four-card hand, a newly drawn card is added at Slot 3
(`docs/h-group/overview.md:51-55`). A public turn is exactly one clue, discard, or
play (`docs/h-group/overview.md:26-34`). These facts are prerequisites to all
observer-relative rules below.

## Compact semantic feature matrix

| Feature | Exact rule or preserved source strength | Prerequisites and observer-visible evidence | Cross-turn state / temporal effect | Key source |
|---|---|---|---|---|
| Potential delayed meaning | Every Play Clue must be treated as a potential Delayed Play Clue. A card is “playable” for clue purposes if, when clued, it will eventually play without another clue because every intervening same-suit card is already accounted for. | Current stacks; literal clue touches; recipient's candidate identities; visible and remembered connecting cards and their clue/connection status. | Retain the target's direct and delayed identity alternatives and their ordered prerequisites until they become ready or lose support. | `docs/h-group/delayed-play-clues.md:3-11` |
| Delayed-action obligation | A recipient must wait when a surviving interpretation needs connectors. An unrelated clue or discard is appropriate while waiting. | At least one evidence-compatible target identity remains delayed. | Connector plays discharge prerequisites in order; the target becomes playable only when every still-supported identity is ready. | `docs/h-group/delayed-play-clues.md:13-17,84-88,225-232` |
| Connection completeness | A higher-rank delayed target is legal only if all missing lower ranks are already present and accounted for at clue time; an unaccounted intermediate card blocks that delayed identity. | Same-suit rank chain from stack+1 through target-1. | No future clue may be required to create a missing link. | `docs/h-group/delayed-play-clues.md:8-11,155-159,225-231` |
| Finesse | A Play Clue on a presently unplayable target can promise an unclued connector in another player's Finesse Position, causing that player to blind-play it. | The clue is interpreted as Play; a missing prerequisite exists; no higher-priority Prompt is possible; clue-giver is assumed not mistaken; connector owner cannot see their own identity. | Create a card-level blind-play obligation and a connection from that connector to the target. The target player observes the blind play and can infer the connection. | `docs/h-group/finesse.md:3-16` |
| Prompt over Finesse | Prompts always take precedence. The existence of an observer-possible clued connector is sufficient to prevent a Finesse interpretation in the given example. | A qualifying already-clued card could have the connecting identity in the observer's unresolved own hand. | Retain unresolved Prompt candidate identity; do not simultaneously require a Finesse under this rule. | `docs/h-group/finesse.md:43-49,202-206` |
| Finesse Position | The Finesse Position is the current leftmost unclued card. Already-clued cards are skipped, so the position can move. | Current hand order and literal touched/clued status. | Position must be evaluated at the relevant clue boundary; a Finesse marks the selected card/obligation thereafter. | `docs/h-group/finesse.md:57-67` |
| Finessed-card focus status | A Finessed card is treated like it has an invisible clue: it is already “gotten” and is not a newly introduced card for focus. If a clue touches it and another genuinely new card, the other card is focus. | Surviving Finesse status plus later clue touch geometry. | Finesse provenance affects focus on later turns until the status is discharged or retracted. | `docs/h-group/finesse.md:97-101` |
| Finesse urgency | A Finessed player should **usually** blind-play immediately, even over an important known play or good clue, to resynchronize team information. | Current Finesse obligation. | Delaying can desynchronize the target player's interpretation. This is a strong default, not stated as exceptionless. | `docs/h-group/finesse.md:51-55` |
| Early Game | Assigned guide text defines Early Game as before a player discards their chop card; the group must extinguish all available Play and Save Clues before initiating Mid-Game. | Historical discards and whether the discarded card was chop; current convention-legal Play/Save clues. | A history-derived phase transition constrains discards until obligations are exhausted. | `docs/h-group/early-game.md:3-8` |
| Early saves | Even with an empty discard pile, chop 5s and chop 2s not present in someone else's hand require Save Clues during Early Game. | Visible teammate hands, chop positions, prior clue state. | Outstanding save obligations persist until extinguished or the Early Game ends. | `docs/h-group/early-game.md:3-8` |
| Forced Early discard | If Level 1 offers no legal action, a player must discard even while labeled Early Game. | No convention-legal clue and no play in the stated position. | This is an explicit fallback/exception to the no-premature-discard rule. | `docs/h-group/early-game.md:216-255` |
| Playable/Save-only clue legality | Players may give Play Clues only to “actual playable” cards and Save Clues only to Save-Principle cards; with no own play and no legal Play/Save Clue, they must discard. “Playable” must be read with the delayed definition above. | Stack and complete connection evidence; Save Principle applicability. | Limits candidate clues at each boundary. | `docs/h-group/minimum-clue-value-principle.md:3-10`; `docs/h-group/delayed-play-clues.md:6-11` |
| Tempo Clue | Assigned guide: a Play Clue that gets no brand-new card, typically a re-clue intended to make an already-touched card play now. | All intended touched cards were already touched; focus still resolves to the intended card. | Adds literal clue information but no newly gotten card. | `docs/h-group/minimum-clue-value-principle.md:11-20` |
| Tempo exception | Tempo is only allowed in special situations such as being forced to clue. If Tempo or discard are both available, discard is required. | A separately established inability to discard is the example exception. | Exception status is boundary-local; “special situation” is not exhaustively defined here. | `docs/h-group/minimum-clue-value-principle.md:13-20,47-50,53-60` |
| MCVP (assigned guide wording) | “All clues must get at least one previously unclued card played or saved.” | At least one newly gotten card with Play/Save meaning. | Clue-value judgment depends on pre-clue touched state and surviving post-clue meaning. | `docs/h-group/minimum-clue-value-principle.md:47-51` |
| Chop triage | First inspect all teammate chops. If no one else can save/play a threatened chop, the actor needs to do so even over their own play. If someone else can, allocation should consider who is otherwise occupied. | Visible chops, turn order/capability, teammates' playable obligations. | Requires short-horizon reasoning about who can act before the chop owner discards. | `docs/h-group/other-general-strategy.md:9-14` |
| Play over Save | Default: when the same player can receive either a Play or Save Clue, give Play, because playing preoccupies them from discarding. | Both clues are convention-legal; the Play will actually occupy the recipient at the relevant turn. | May defer the Save safely by changing the recipient's next action. | `docs/h-group/other-general-strategy.md:16-19` |
| Delayed-Play exception to Play-over-Save | A delayed target that cannot yet act may still discard a critical chop; then the Save must take priority in the worked example. | Recipient's proposed Play is delayed and critical chop remains vulnerable. | Readiness timing, not merely existence of a Play meaning, controls the priority. | `docs/h-group/other-general-strategy.md:196-203` |
| Color over rank | Default: prefer a color clue because it is usually more specific. Override when rank gets additional cards or fills other cards. | Both clue types legal; compare resulting exact candidate information and cards gotten. | The post-clue candidate set and future utility decide whether the default applies. | `docs/h-group/other-general-strategy.md:21-24,262-269,328-334` |
| Discard responsibility | General advice says not to fear discarding; teammates are responsible for saving important cards. | No higher-priority convention obligation prevents discard. | Supports delegation, but is advisory rather than an unconditional license. | `docs/h-group/other-general-strategy.md:26-28` |

## Delayed Play Clues

### Exact rule and prerequisites

1. A Play Clue may identify a card that is not stack-playable now but becomes so
   after other cards of the same suit play. This is permitted, and every Play
   Clue is interpreted as potentially delayed
   (`docs/h-group/delayed-play-clues.md:1-5`).
2. The guide's semantic use of “playable” is prospective, not instantaneous. A
   card is eligible for a direct or delayed Play Clue exactly when every needed
   intervening card is already “present and accounted for,” so no additional
   clue will be needed (`docs/h-group/delayed-play-clues.md:6-11`).
3. Missing one intermediate rank invalidates that delayed identity. In Question
   2, clued red/green 1s do not support a rank-3 target because no connecting 2
   exists (`docs/h-group/delayed-play-clues.md:122-159`).
4. Connections can have more than one prerequisite. Question 3 supports yellow
   4 through both yellow 2 and yellow 3, and blue 4 through blue 3
   (`docs/h-group/delayed-play-clues.md:212-230`).

### Observer information and ambiguity

- The recipient cannot see their own identity, so a rank clue may simultaneously
  support direct and delayed identities. In the introductory rank-2 example,
  Bob's domain is direct red 2 plus delayed yellow/green/blue 2; he sees the
  corresponding clued 1s in Cathy's hand
  (`docs/h-group/delayed-play-clues.md:13-17,19-41`).
- Candidate meanings remain correlated with their connection prerequisites. A
  flat union such as `{r2,y2,g2,b2}` without the mapping
  `identity -> ordered connector chain` loses observable readiness semantics.
- Question 3 explicitly retains `Play: {r4,w4}` separately from
  `Delayed Play: {y4,b4}`. Bob must not play because he cannot distinguish the
  groups (`docs/h-group/delayed-play-clues.md:225-244`).

### Temporal obligations and invariants

- **Universal-readiness invariant:** the target may play only when every
  surviving candidate meaning is ready. Bob waits for all three visible 1s in
  the rank-2 example, not merely until one possible identity becomes ready
  (`docs/h-group/delayed-play-clues.md:13-17`).
- **No-future-clue invariant:** every connector required by an accepted delayed
  interpretation was already accounted for at the clue boundary
  (`docs/h-group/delayed-play-clues.md:8-11`).
- **Ordered-chain invariant:** connectors precede the target in same-suit rank
  order. A target does not become ready merely because some later connector is
  present.
- **Waiting-action behavior:** a recipient unable to play the delayed target
  should give an unrelated clue or discard
  (`docs/h-group/delayed-play-clues.md:84-88,225-232`).
- **Direct-play strength:** when only direct identities remain, the guide says
  the recipient should “probably” play immediately unless they have a good clue;
  this is expressly a default, not a hard must
  (`docs/h-group/delayed-play-clues.md:155-159`).

## Finesse

### Exact rule and observer-relative derivation

The canonical trace is:

1. Alice gives Cathy a red Play Clue on red 4 while red 3 is missing.
2. Bob sees the target and sees no clued red 3 elsewhere. Assuming Alice is not
   mistaken, a red 3 must be promised in Bob's own hidden hand.
3. Bob has no qualifying clued red/3 card, so this is not a Prompt. His leftmost
   unclued card is promised as red 3, and he blind-plays it.
4. Cathy observes the immediate blind play after her clue and infers her own card
   is the connected red 4, then plays it.

This trace, including the source-trust premise, is explicit at
`docs/h-group/finesse.md:7-16`. It requires distinct viewpoints: Bob may use
visible teammate identities but not his actual connector identity; Cathy may use
the public action sequence but not Bob's prior private inference.

### Priority, position, urgency, and focus

- Prompts always precede Finesses. When Bob has a clued rank 3 that could be
  yellow 3 from his viewpoint, the clue is a possible Prompt and therefore is
  not a Finesse (`docs/h-group/finesse.md:43-49,170-206`). The reduction test is
  possibility under observer knowledge, not actual hidden identity.
- Finesse Position is the leftmost **unclued** card. In a four-card hand with two
  leftmost cards already clued, the position moves to Slot 1
  (`docs/h-group/finesse.md:57-67,69-95`).
- Blind-playing is usually immediate because otherwise the target can adopt the
  wrong connector identity and team knowledge desynchronizes. This usually
  outranks another important play or good clue, but “usually” leaves exceptions
  unspecified (`docs/h-group/finesse.md:51-55`).
- A Finessed card is semantically already gotten despite lacking a literal clue.
  Later focus selection must exclude it from newly introduced cards
  (`docs/h-group/finesse.md:97-101`).

### Required persistent facts and retraction sensitivity

At minimum, replay must be able to recover the clue source, target, candidate
identity, missing rank, selected Finesse card, its Stable Card identity rather
than only its mutable slot, obligation order, and later play/discard evidence.
The guide's inference relies on the clue-giver not making a mistake
(`docs/h-group/finesse.md:9-13`), so the Finesse belief cannot be treated as a
literal fact independent of source trust. Root vocabulary likewise defines a
Finesse expectation as a card-level Connection Obligation
(`CONTEXT.md:331-348`).

## Early Game

### Assigned-guide rule

The assigned guide says Early Game lasts before any player discards their chop,
and everyone must extinguish every available Play and Save Clue before causing
that transition. It explicitly includes saving chop 5s and those chop 2s that
are not present in someone else's hand, even with no discard pile
(`docs/h-group/early-game.md:3-8`). “Available” must mean convention-legal, not
merely authority-legal: Question 3 rejects a rank-2 clue that bad-touches red 2
and permits only the color Play Clue on white 2
(`docs/h-group/early-game.md:144-205`).

### Boundary-local action licensing

- With one token left and a supported green-1 prerequisite already clued, Alice
  must use the only legal clue: green on a new green 2 as a Delayed Play Clue.
  She may not discard while that Play Clue remains unextinguished
  (`docs/h-group/early-game.md:76-115`).
- If no Level-1 legal action exists, the Early Game does not deadlock: Alice must
  discard (`docs/h-group/early-game.md:216-266`).
- The guide labels the position Mid-Game after Bob's red-1 discard and says only
  “because Bob discarded” (`docs/h-group/early-game.md:10-46`). This is recorded
  as an ambiguity below because the setup does not expressly establish that the
  discarded red 1 was Bob's chop.

### State and invariants

- Retain enough accepted-action history to determine whether the phase-ending
  discard predicate has ever occurred; the transition is not derivable from the
  current discard pile alone.
- At each Early boundary, enumerate still-available Play and Save obligations
  using current stacks, visible hands, touched/finessed status, chop positions,
  and other clue-legality principles.
- A discard before those obligations are empty conflicts with the stated rule,
  except when no Level-1 legal action exists.
- The phase predicate itself is disputed between the guide and root vocabulary;
  an implementation must not silently pick either version.

## Minimum Clue Value Principle and Tempo Clues

### Assigned-guide rule

The guide permits Play Clues only to actual playable cards and Save Clues only
to Save-Principle targets; absent an own play or legal Play/Save Clue, discard is
required (`docs/h-group/minimum-clue-value-principle.md:3-10`). “Actual
playable” is compatible with Delayed Play only when read using the guide-wide
prospective definition (`docs/h-group/delayed-play-clues.md:6-11`).

A Tempo Clue is a Play re-clue that gets no brand-new card. Tempo is inefficient
and only allowed in special situations such as being forced to clue; when
discard remains possible, discard must win over Tempo. MCVP is summarized as
requiring every clue to get at least one previously unclued card played or saved
(`docs/h-group/minimum-clue-value-principle.md:11-20,47-51`).

### Focus-sensitive edge cases

In the forced-clue example, the legal Tempo actions are rank 4 or blue on Bob's
already-clued blue 4, and red on Cathy's already-clued red 2. Repeating blue is
Tempo even though it does not fill in new identity information: the supported
meaning is still “play this card.” Rank 2 and yellow are not Tempo on the
intended old cards because their touch geometry would focus previously unclued
cards instead (`docs/h-group/minimum-clue-value-principle.md:53-99`). Thus:

- literal re-clue status alone does not establish Tempo;
- pre-clue touched status of **every** touched card matters;
- focus must be recomputed under the new clue; and
- semantic value is based on supported Play/Save/connection consequences, not
  merely information-bit gain.

## Other General Strategy: priority and reduction

The source presents these as layered defaults rather than a single total order.

1. Apply Good Touch, Save, and MCVP as the three main principles
   (`docs/h-group/other-general-strategy.md:3-7`).
2. Inspect all teammate chops first. If only the actor can protect a threatened
   chop, protection overrides the actor's own play. If a teammate can protect it,
   allocate the save based on who is otherwise occupied
   (`docs/h-group/other-general-strategy.md:9-14`).
3. For the same recipient, prefer Play over Save because an immediate play
   prevents a discard (`docs/h-group/other-general-strategy.md:16-19`). Question
   1 delegates a critical save to idle Bob while Alice plays
   (`docs/h-group/other-general-strategy.md:30-68`), and Question 2 gives Cathy a
   direct Play rather than save her chop 5
   (`docs/h-group/other-general-strategy.md:96-135`).
4. A Delayed Play that does not occupy the recipient before their discard fails
   that rationale. Question 3 therefore requires saving Bob's critical blue 5
   rather than giving him a delayed yellow-3 Play
   (`docs/h-group/other-general-strategy.md:164-203`).
5. Prefer color over rank when effects are otherwise comparable because color is
   more specific. Question 4 chooses exact `{b2}` over ambiguous
   `{y2,b2,w2}` (`docs/h-group/other-general-strategy.md:230-269`).
6. Override color preference when rank gets additional useful cards. Question 5
   uses rank 3 to get playable green 3 plus future yellow 3
   (`docs/h-group/other-general-strategy.md:296-334`).

These reductions depend on temporal capability, ambiguity, and clue-generated
state; they cannot be reproduced by a static action-kind ranking.

## Cross-rule interactions

| Interaction | Preserved consequence | Evidence |
|---|---|---|
| Delayed Play x MCVP | A non-immediate target can still be an “actual playable” clue target only when its whole connection is already accounted for. | `docs/h-group/delayed-play-clues.md:6-11`; `docs/h-group/minimum-clue-value-principle.md:5-10` |
| Delayed Play x action urgency | Direct Play is a default; a delayed target waits. A good clue may outrank a direct play, while a current Finesse is usually more urgent than both. | `docs/h-group/delayed-play-clues.md:155-159,225-232`; `docs/h-group/finesse.md:51-55` |
| Prompt x Finesse | Any observer-possible qualifying Prompt takes precedence and eliminates the Finesse interpretation in the worked case. | `docs/h-group/finesse.md:43-49,202-206` |
| Finesse x focus | A Finessed but literally unclued card counts as old/gotten, changing focus for later clues and therefore potentially MCVP/Good-Touch legality. | `docs/h-group/finesse.md:97-101` |
| Early Game x delayed | Outstanding delayed Play Clues count among plays that must be extinguished; the only permitted clue in Early Question 2 is delayed. | `docs/h-group/early-game.md:76-115` |
| Early Game x Good Touch | The obligation to clue does not authorize a bad-touching clue. Early Question 3 rejects rank 2 and accepts color white. | `docs/h-group/early-game.md:144-205` |
| Early Game x no-action fallback | The must-clue-before-discard rule yields when there is no Level-1 legal action. | `docs/h-group/early-game.md:216-255` |
| Play-over-Save x delayed | “Play over Save” assumes the target can act. A delayed target who can still discard a critical chop must instead be saved. | `docs/h-group/other-general-strategy.md:16-19,196-203` |
| Color-over-rank x value | Specificity wins only when outcomes are comparable; additional gotten cards override it. | `docs/h-group/other-general-strategy.md:21-24,262-269,328-334` |
| Tempo x focus | A re-clue is not Tempo when it newly touches a card that becomes focus; touch geometry and old/gotten state must be evaluated jointly. | `docs/h-group/minimum-clue-value-principle.md:89-99` |

## Required observer-relative and cross-turn state

This is a semantic inventory, not a storage prescription.

| State/evidence | Why required |
|---|---|
| Public accepted action order and clue touch geometry | Establishes clue boundaries, immediate-after-clue Finesse plays, Early phase, and focus. |
| Stable card identity plus time-varying hand slot | Finesse Position is selected by slot at clue time, but obligations must remain attached as hands shift. |
| Per-card literal clue/touched history | Distinguishes new card, Tempo, Finessed-as-old, focus, and available clues. |
| Observer-specific candidate identities | Preserves direct/delayed ambiguity and possible-Prompt suppression of Finesse. |
| Identity-indexed ordered connection alternatives | Supports exact universal readiness and no-missing-link checks. |
| Finesse/Prompt obligation provenance | Needed for urgency, later target inference, focus, and source-sensitive retraction. |
| Stack history/current stacks | Determines direct readiness and required ranks for each delayed chain. |
| Visible/remembered teammate identities and clue status at each boundary | Connectors and Early saves are decided from observer-legal evidence, not hidden own truth. |
| Chop state, discard history, and known Trash status | Determines Early phase and outstanding protection priorities; the precise phase predicate is disputed. |
| Clue-token and authority-action availability | Establishes forced-clue Tempo exceptions and forced Early discard scenarios. |
| Rule applicability and preserved normative strength | Required/default/permitted outcomes must not be conflated when producing Follow/Violation. |

Root vocabulary requires these meanings to remain observer-relative and symbolic:
a Convention Application may be true, false, or unresolved across possible worlds
(`CONTEXT.md:195-201`); unresolved alternatives remain until they affect a
required result. A Play Connection retains the complete ordered prerequisite
relationship, while readiness is derived by replay (`CONTEXT.md:331-345`).

## Representative source-derived scenarios for later validation

These are semantic oracle cases, not executable tests in this extraction task.

1. **Multi-identity delayed wait:** rank-2 clue with direct red and delayed
   yellow/green/blue alternatives; recipient waits for all three visible 1s
   (`docs/h-group/delayed-play-clues.md:13-41`).
2. **Single connector:** red 3 through a clued red 2; recipient clues/discards
   until connector plays (`docs/h-group/delayed-play-clues.md:44-116`).
3. **Missing intermediate:** clued red/green 1s do not license rank 3 without
   rank 2 (`docs/h-group/delayed-play-clues.md:118-184`).
4. **Mixed direct/delayed domain:** rank 4 means direct red/white or delayed
   yellow/blue; recipient must wait (`docs/h-group/delayed-play-clues.md:186-260`).
5. **Basic Finesse:** red 4 clue promises Bob's leftmost unclued red 3; blind play
   then target play (`docs/h-group/finesse.md:7-41`).
6. **Shifted Finesse Position:** two leftmost Cathy cards already clued, so blue-1
   Finesse is Slot 1 in the four-card hand (`docs/h-group/finesse.md:57-95`).
7. **Prompt blocks Finesse under uncertainty:** Bob's clued rank 3 could be the
   yellow connector, so classify as Prompt rather than Finesse
   (`docs/h-group/finesse.md:170-231`).
8. **Finessed focus exclusion:** later clue touches Finessed card plus a new card;
   the new card is focus (`docs/h-group/finesse.md:97-101`).
9. **Early outstanding delayed clue:** one token remains; only legal action is
   green delayed Play on green 2, so discard violates the stated Early rule
   (`docs/h-group/early-game.md:76-142`).
10. **Early Good-Touch restriction:** rank 2 bad-touches red 2; white color clue
    is the sole legal Play (`docs/h-group/early-game.md:144-214`).
11. **Early no-action fallback:** no Level-1 action exists, so discard is required
    (`docs/h-group/early-game.md:216-285`).
12. **Forced Tempo focus:** rank4/blue on old blue4 and red on old red2 are Tempo;
    rank2/yellow fail because a new card becomes focus
    (`docs/h-group/minimum-clue-value-principle.md:53-176`).
13. **Delegated critical save:** actor plays yellow2 because idle next teammate
    can save the critical blue5 (`docs/h-group/other-general-strategy.md:30-94`).
14. **Delayed-Play priority reversal:** delayed yellow3 does not occupy Bob, so
    save his critical blue5 instead (`docs/h-group/other-general-strategy.md:164-228`).
15. **Specificity versus reach:** choose blue over rank2 when only specificity
    differs; choose rank3 over green when rank also gets useful yellow3
    (`docs/h-group/other-general-strategy.md:230-359`).

## Discrepancies, ambiguities, and underspecified cases

No interpretation is selected here.

1. **Early Game guide versus root vocabulary.** The guide defines the phase as
   before any player discards their chop (`docs/h-group/early-game.md:3-8`). Root
   `CONTEXT.md` defines it as before any **current non-Trash chop** is discarded
   and expressly says known-Trash discards neither violate nor end it
   (`CONTEXT.md:319-321`). These predicates differ materially.
2. **Early Question 1 weakens its own chop condition.** The question merely says
   Bob discarded red 1 and does not state that it was his chop; the solution says
   Mid-Game “because Bob discarded” (`docs/h-group/early-game.md:10-46`). This
   supports an “any discard” reading that conflicts with the file's own
   chop-discard definition. The post-action hand diagram cannot prove the former
   slot of the discarded card.
3. **Corrupted normative sentence.** The key rule at
   `docs/h-group/early-game.md:5-8` is split as `Save Cl`, a thematic horizontal
   rule, then `ues_`. Its intended reading is readily inferable as “Save Clues,”
   but the protected source is malformed and was not repaired.
4. **MCVP activation differs.** The assigned guide states MCVP categorically as
   “all clues must” get a previously unclued card
   (`docs/h-group/minimum-clue-value-principle.md:47-51`). Root vocabulary defines
   MCVP as optional and default-off (`CONTEXT.md:315-317`). Classification must
   know the configured activation state; the assigned file provides none.
5. **MCVP value predicate differs.** The assigned guide credits a previously
   unclued card “played or saved” (`docs/h-group/minimum-clue-value-principle.md:47-51`).
   Root vocabulary credits a newly touched non-Trash card with surviving Play,
   Save, **or Good Touch**, or creation of a new Prompt/Finesse connection
   (`CONTEXT.md:315-317`). The guide examples do not settle whether those are
   clarifications, extensions, or a semantic change.
6. **Tempo definition differs in precision.** The guide calls Tempo a Play Clue
   that gets no brand-new cards (`docs/h-group/minimum-clue-value-principle.md:11-15`).
   Root vocabulary additionally requires that it touch only previously touched
   cards and cause no Prompt/Finesse connector to play (`CONTEXT.md:311-313`).
   The assigned examples do not cover a re-clue that creates a connection.
7. **“Special situations” are not closed.** Tempo is allowed only in special
   situations “like” being forced to clue
   (`docs/h-group/minimum-clue-value-principle.md:13-20`), but no exhaustive
   applicability predicate or exception priority is supplied.
8. **Finesse urgency is deliberately non-total.** “Usually” immediate
   (`docs/h-group/finesse.md:51-55`) does not define exceptions or whether a
   delayed Finesse is ever following. This must not be converted to an absolute
   rule without another normative source.
9. **Finesse source retraction is not specified here.** The inference explicitly
   assumes Alice is not mistaken (`docs/h-group/finesse.md:9-13`), but this file
   does not say how later evidence retracts that assumption or downstream focus.
10. **Prompt qualification is imported but not defined in the assigned file.**
    The Finesse guide establishes precedence and the “could be connector” example
    (`docs/h-group/finesse.md:43-49,202-206`), but not unique ownership,
    multi-player ambiguity, or candidate traversal. Root glossary supplies some
    of that vocabulary (`CONTEXT.md:335-348`).
11. **Connection capacity and exotic shapes are absent.** These files do not
    define maximum chain length, multi-finesse sequences, self-finesses, symmetric
    duplicate connectors, or end-of-deck behavior. No negative rule should be
    inferred from their absence.
12. **General-strategy classification strength is mixed.** Chop protection uses
    “need to,” while Play-over-Save and color preference are stated as general
    advice with exceptions (`docs/h-group/other-general-strategy.md:9-24`). The
    files do not state which defaults create an HSM Violation versus merely rank
    otherwise-following actions.
13. **Teamwork capability horizon is underspecified.** Chop delegation depends on
    whether “someone else can do it” (`docs/h-group/other-general-strategy.md:11-14`),
    but the source does not formalize turn-order horizon, intervening actions,
    clue-token changes, or uncertainty over that teammate's own obligations.
14. **Universal readiness is demonstrated, not axiomatized in formal language.**
    The rank-2 example requires Bob to wait for all candidate 1s
    (`docs/h-group/delayed-play-clues.md:13-17`), and mixed rank-4 ambiguity also
    requires waiting (`docs/h-group/delayed-play-clues.md:225-232`). The guide
    does not spell out behavior when a candidate interpretation later loses
    support; exact replay must preserve the distinction rather than guess.

## Extraction conclusions

- Delayed Play is an exact temporal relation between each target identity and a
  complete ordered prerequisite chain, not a scalar “playable later” flag.
- Finesse adds observer-relative source trust, a current-position selection rule,
  a blind-play obligation, and later focus effects; possible Prompt meaning has
  explicit priority.
- Early Game and MCVP affect action licensing, but both have material guide-versus-
  glossary discrepancies that must remain explicit in the semantic concordance.
- General-strategy reduction depends on whether a Play is ready soon enough to
  protect chop, on teammate capability, and on ambiguity/value; it is not a
  static ranking over clue types.
- Every later model must preserve exact clue-boundary snapshots, candidate-to-
  connection correlations, source provenance, and lexical rule strength before
  it can claim parity for these convention families.
