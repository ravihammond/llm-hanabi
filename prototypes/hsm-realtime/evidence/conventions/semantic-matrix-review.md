# H-Group semantic matrix: independent source-fidelity review

## Review scope and evidence discipline

This is an independent Phase 1 semantic review, not an algorithm proposal. I read
all 17 files under `docs/h-group/` in full (4,639 physical lines), root
`CONTEXT.md`, and ADR-0024. I then checked the three assigned extractor artifacts
line by line against those authorities: `core.md`, `temporal-and-strategy.md`, and
`save-and-touch.md`.

The authority order for this review is:

1. `docs/h-group/*.md` is normative for intended Level-1 convention behavior.
2. Root `CONTEXT.md` supplies canonical repository vocabulary and the explicit
   observer-relative HSM contract.
3. ADR-0024 supplies the selected-action operation and workflow boundary.
4. The three extractor artifacts are secondary analyses. They cannot resolve a
   disagreement in the three sources above.

The matrix uses these strength labels:

- **DOC RULE**: stated directly in the guide, preserving words such as “must,”
  “allowed,” “usually,” and “prefer.”
- **HSM CONTRACT**: stated in `CONTEXT.md`, ADR-0024, or the classifier-specific
  preamble of a guide page.
- **DERIVED INVARIANT**: necessary to reproduce a DOC RULE, but not itself a
  quoted storage or API requirement.
- **OPEN**: the sources do not uniquely determine an outcome.

Teaching figures may reveal physical identities and add `Info:` annotations that
the card owner does not know. Those fields are never promoted to observer evidence
(`docs/h-group/figure-layout.md:L68-L70`, `L205-L235`, `L519-L525`).

## Reconciled semantic feature matrix

“Persistent” means information whose semantic effect can cross accepted-action
boundaries. “Ephemeral” means information specific to one clue boundary or one
selected-action evaluation. This is a semantic inventory, not a storage design.

| ID / family | Rule and prerequisites | Observer-visible evidence | Persistent / ephemeral semantic state | Interaction, priority, ambiguity, and edge cases | Representative scenario or future test | Exact authorities |
|---|---|---|---|---|---|---|
| F01 Base Hanabi and physical feasibility | **DOC RULE.** Five suits; copies per identity are `3,2,2,2,1` for ranks 1–5; five-player hands have four cards; a turn is exactly one authority-legal clue, play, or discard. A clue names one color/rank and touches every match. | Own identities are hidden; teammate identities, stacks, face-up discards, tokens, and public actions are visible. | Persistent: physical cards, hands, deck progress, stacks, discard pile, tokens, lives, final-round progress. Ephemeral: selected action and complete touch set. | Exact copy limits and next-rank stack legality constrain every possible world. The fifth player is supported although figure names stop at Player 3. | Give owner and external observer the same five-player boundary; only the latter may use the owner’s physical identities; reject an over-copy witness. | `docs/h-group/overview.md:L5-L24`, `L26-L83`; `docs/h-group/figure-layout.md:L12-L17`, `L36-L38` |
| F02 Slots and card continuity | **DOC RULE / HSM CONTRACT.** Slot 0 is oldest/rightmost; larger slots approach newest/leftmost. Draws enter the highest slot. Stable Card ID, not slot, is the persistent card coordinate. | Current hand order is public; hidden owner identity remains hidden. | Persistent: clue/meaning/obligation follows the physical card. Ephemeral: its slot at a boundary. | Leftmost means greatest occupied slot. Removal shifts slots without transferring another card’s meaning. | Remove a card left of an obligated card and verify the obligation follows the Stable Card ID while its slot changes. | `docs/h-group/figure-layout.md:L36-L38`, `L68-L87`; `docs/h-group/prompt.md:L85-L105`; `CONTEXT.md:L163-L173` |
| F03 Literal clue facts versus interpretation | **DOC RULE / HSM CONTRACT.** `Clues[...]`, clue value, giver, recipient, and complete touch geometry are literal; `Note:` and `Clue Type` are interpretations; `Info:` is teaching metadata. | Literal public clue facts are available to every observer. A printed hidden `Card:` is not thereby known to its owner. | Persistent: literal clue history on surviving cards. Ephemeral: `Clue this turn`, focus, and action-local interpretation. | Convention interpretation may narrow or retract but cannot rewrite touch geometry. Omitted `Clue Type` on a side touch is not a separate direct meaning. | Replay the same literal clue under two possible identities; literal touch tensors must agree even if meanings differ. | `docs/h-group/figure-layout.md:L90-L142`, `L205-L287`; `CONTEXT.md:L187-L201` |
| F04 Current notes / beliefs | **DOC RULE.** A note is a current, post-grounding, reason-labelled set of candidate identities, not permanent history. All cards’ notes update after every public change. | It represents what the selected observer believes the owner ought to infer, not omniscient truth. | Persistent effect: clue history and surviving convention sources. Ephemeral/current: reconstructed note, supported domains, connection status. | Preserve reason provenance; Play and Save clauses may overlap. Grounded clue facts, negative information, exhausted copies, stacks, and Trash filter positive clauses first. `Trash` can coexist with another reason. | Advance blue 3 in the documented example: delayed `{g4,b4}` narrows to Play `{b4}` and Prompt `{g3,b3}` narrows to `{g3}`. | `docs/h-group/figure-layout.md:L256-L312`, `L314-L467`; `CONTEXT.md:L179-L217`, `L299-L301` |
| F05 Chop and Trash-before-chop | **DOC RULE.** Chop is the rightmost unclued card (the next ordinary discard). Known clued Trash is discarded before chop but does not become chop. If every card is clued, there is no chop. | Literal clued status is public; whether a card is known Trash is observer-relative semantic knowledge. | Persistent: per-card touched status and supported Trash belief. Ephemeral: current chop/discard option. | Save/focus rules use the pre-clue chop. The all-clued “not allowed to discard” example is underspecified if an all-clued hand contains known Trash (D16). | Cover no clues, interleaved clues, all clued, and a clued known-Trash card to the right of an unclued chop. | `docs/h-group/chop.md:L3-L14`, `L37-L57`, `L143-L169` |
| F06 Single-card focus | **DOC RULE.** Exactly one focus: no new touches -> leftmost retouch; one new -> it; multiple new including pre-clue chop -> chop; otherwise leftmost new. “New” ordinarily means touched now and not literally clued before. | Pre-clue touched status, hand order, and chop are public. Physical identity is not an input to ordinary focus selection. | Persistent: prior touched/finessed-as-gotten status. Ephemeral: new set, pre-clue chop, chosen focus. | Chop-focus beats leftmost-new. Finessed cards extend “already gotten” beyond literal clues (F23). Side cards do not inherit the focus’s direct command. | Exercise all four cases, plus a later clue touching one finessed and one genuinely new card. | `docs/h-group/single-card-focus.md:L3-L22`, `L46-L71`, `L191-L284`; `docs/h-group/finesse.md:L97-L101` |
| F07 Play Clue | **DOC RULE.** Every allowed clue has Play or Save umbrella meaning. A Play clue means play the focus; non-focus touches are held. A color Play identifies the next needed rank; a rank Play may retain every compatible playable suit. | Literal clue, stacks, grounded domains, and observer-legal connection evidence. | Persistent effect: supported Play reason and any connection. Ephemeral: focus and action-local candidates. | “Playable” includes complete Delayed Play (F08), not only immediate stack play. Non-chop focus excludes Save. | Reproduce color blue on stack 1 -> `{b2}` and rank 4 with three playable suits -> `{r4,g4,b4}`. | `docs/h-group/play-clues.md:L3-L34`, `L54-L150`; `docs/h-group/clue-interpretation.md:L9-L20` |
| F08 Delayed Play / Play Connection | **DOC RULE.** Every Play clue is potentially delayed. A delayed target is permitted only when every intervening same-suit rank is already present and accounted for, so no later clue is needed. | Current stacks; visible or remembered connectors; their clue/obligation state; the owner’s candidate target identities. | Persistent: identity-correlated ordered prerequisite relation. Ephemeral/current: readiness derived at replay boundary. | If direct and delayed identities coexist, owner waits until every surviving alternative is ready. The guide demonstrates this but does not fully axiomatize later loss of a candidate (D12). | Rank-4 clue retaining direct `{r4,w4}` and delayed `{y4,b4}`; missing a 2 must reject a would-be rank-3 chain. | `docs/h-group/delayed-play-clues.md:L3-L17`, `L118-L184`, `L186-L260`; `CONTEXT.md:L331-L345` |
| F09 Play/Save coexistence and interpretation | **DOC RULE / HSM CONTRACT.** Determine focus, then retain every supported Play and Save identity with its reason. A chop clue may remain both; meanings are not default one-hot. | Observer-legal grounded facts at the clue boundary; no hidden-own truth. | Persistent effect: each Convention Application and its justification/source. Ephemeral: action-local alternatives and reductions. | Non-chop removes Save. A side re-clue can fill a card without changing which focus gives the direct meaning. Peer meanings may coexist unless a rule supplies a Meaning Constraint. | Blue chop clue retains Delayed Play `{b3}` and Critical Save `{b4}` while filling a side blue 2. | `docs/h-group/clue-interpretation.md:L3-L20`, `L240-L307`; `docs/h-group/figure-layout.md:L398-L420`; `CONTEXT.md:L195-L213` |
| F10 5 Save | **DOC RULE.** A Save clue can focus only pre-clue chop. Every 5 is single-copy and must be saved with rank 5; a color clue is not a 5 Save. | Chop, literal clue, stacks/discards, and candidate identities available to the observer. | Persistent effect: 5-Save reason/source. Ephemeral: focus and candidate 5 suits. | A non-chop 5 cannot be saved yet. A chop clue may still have Play alternatives where supported. Critical-Save clue forms never subsume a 5. | Save a chop white 5 with rank 5; reject white color even when it would touch two urgent white cards. | `docs/h-group/5-save.md:L3-L14`, `L33-L102`; `docs/h-group/critical-save.md:L109-L200` |
| F11 2 Save | **DOC RULE.** Save a qualifying chop 2 with rank 2. Do not 2-Save one visible copy when the other same identity is visible elsewhere, except two copies simultaneously on chops; in Early Game one double-chop copy must be saved before an initiating discard. | Teammate visible identities, chop positions, clued state, stacks/discards; own physical identity remains symbolic. | Persistent effect: 2-Save reason and later narrowing. Ephemeral: visible-copy and double-chop applicability at clue boundary. | Play and 2-Save may coexist. After one copy is discarded, the survivor may instead be Critical-Saved by color or rank. “Unique” is visibility-relative and not identical to physical single-copy criticality. | Differential cases: other copy off chop -> reject; both copies on chops -> permit; one discarded -> permit Critical Save by color. | `docs/h-group/2-save.md:L3-L15`, `L35-L71`, `L136-L204`; `docs/h-group/critical-save.md:L274-L340` |
| F12 Critical Save | **DOC RULE.** A critical card is the final not-yet-discarded copy of an identity. A non-5 critical chop card may be saved by matching color or rank. | Public discard counts, exact deck multiplicity, chop, clue, and observer’s candidate domain. | Persistent effect: Critical-Save reason. Ephemeral: criticality and compatibility evaluated at boundary. | Can coexist with Play. A 5 still requires rank 5. A 2 becomes eligible for ordinary Critical Save after the other copy is discarded. | Color yellow chop clue with one y4 discarded retains Play `{y1}` plus Critical Save `{y4}`, excluding visible exhausted y3 and mandatory-rank y5. | `docs/h-group/critical-save.md:L3-L19`, `L203-L272`, `L274-L340` |
| F13 Good Touch | **HSM CONTRACT preamble + DOC RULE body.** Focus must have non-redundant supported Play/Save. Every newly touched side must have a supported future-play explanation or be known Trash. Body calls already stacked or already-clued duplicates Bad Touch. | New-touch geometry, focus meanings, stack/copy state, clued cards, and observer-relative known Trash. | Persistent effect: side future-play/Trash justification. Ephemeral: focus/side Bad Touch contribution. | Focus and side Bad Touch are separate. Save Principle can coexist with unavoidable side Bad Touch but never cures focus Bad Touch. Body’s “only cards eventually played” conflicts with the HSM preamble/glossary’s known-Trash side exception (D04). | Duplicate red 4 side touches violate; a rank clue avoiding them follows. Separately test a known-Trash side touch under both conflicting readings. | `docs/h-group/good-touch-principle.md:L3-L18`, `L20-L65`, `L117-L178`; `CONTEXT.md:L323-L329` |
| F14 Save Principle | **HSM CONTRACT preamble.** A clue follows Save Principle only when it newly touches/focuses the recipient’s meaningful pre-clue chop; no earlier known-Trash discard exists; focus is not known Trash, already clued, or already gotten by Prompt/Finesse; and a supported direct/connected Play or Save meaning protects it. | Pre-clue hand/touched/chop, known Trash, existing obligations, and exact supported focus meanings. | Persistent: sources/obligations establishing “gotten.” Ephemeral: urgency, prior discard option, Save follow evidence. | A finessed focus has an invisible clue. Save follow evidence and side Good-Touch violation coexist; the final hierarchy is violation-wins. Traditional body prose says “break any rule”/“okay,” but classifier preamble says that does not erase violation (D05). | Urgent critical blue 3 saved by a clue that also bad-touches duplicate blue 4s: Save evidence true, Good-Touch violation survives, final action violates. | `docs/h-group/save-principle.md:L3-L29`, `L31-L95`, `L161-L225`; `CONTEXT.md:L327-L329` |
| F15 Minimum Clue Value / Tempo | **OPEN across sources.** Guide categorically requires every clue to get a previously unclued card played/saved and normally rejects Tempo (a Play clue getting no new card), except special forced-clue/order-repair situations. Glossary makes MCVP optional/default-off and also credits Good Touch or a new Prompt/Finesse connection. | Configuration, pre-clue gotten status, focus, supported post-clue meanings/connections, and whether discard is authority-available. | Persistent: touched/finessed status. Ephemeral: MCVP enabled flag, new semantic consequences, forced-clue exception. | Re-clue alone does not establish Tempo if another new card becomes focus. “Special situations” is not closed. Prompt’s out-of-order repair adds another explicit Tempo exception. | Forced clue: rank4/blue on old blue4 and red on old red2 are Tempo; rank2/yellow fail because new cards take focus. | `docs/h-group/minimum-clue-value-principle.md:L3-L20`, `L47-L176`; `docs/h-group/prompt.md:L282-L348`; `CONTEXT.md:L311-L317` |
| F16 Early Game | **OPEN across sources.** Guide: before any player discards chop; extinguish all available Level-1 Play/Save clues before initiating Mid-Game. Glossary: before any current non-Trash chop is discarded; known-Trash discards do not end it. Guide Question 1 says any discard ended it without establishing chop. | Accepted discard history, historical chop/known-Trash status, current legal convention actions, token availability. | Persistent: phase-ending historical predicate. Ephemeral: outstanding current clues and discard classification. | If no Level-1 action exists, guide requires discard even in Early Game. The central sentence is textually corrupted. Predicate is blocking ambiguity D01. | Replay a known-Trash discard, a non-Trash non-chop discard, and a non-Trash chop discard; current sources predict different phase results. | `docs/h-group/early-game.md:L3-L8`, `L10-L46`, `L76-L285`; `CONTEXT.md:L319-L321` |
| F17 Team chop triage / delegation | **DOC DEFAULT with some “need to” wording.** Inspect threatened chops first. If nobody else can protect one, actor must do it even over own play; otherwise allocate to the teammate who is not occupied. | Visible chops, action order, clue tokens, current plays/obligations, and teammate capability. | Persistent: obligations/notes informing capability. Ephemeral: short-horizon protection responsibility. | Horizon and uncertainty of “someone else can do it” are not formalized. This page mixes hard and advisory language and does not say which preferences yield HSM Violation (D11). | Alice plays y2 while idle Bob can save Cathy’s b5; invert Bob’s availability and verify protection responsibility changes. | `docs/h-group/other-general-strategy.md:L9-L28`, `L30-L94`; `docs/h-group/save-principle.md:L97-L159` |
| F18 Play-over-Save and clue-form preferences | **DOC DEFAULT.** Prefer Play over Save for same recipient when Play actually occupies them; prefer color over rank when otherwise comparable, but rank may win by getting more useful cards or filling information. | Supported clue outcomes, readiness timing, ambiguity, touched side cards, and vulnerable chop. | Ephemeral: action comparison at one boundary. | A Delayed Play that leaves recipient free to discard reverses Play-over-Save. These are conditional preferences, not a total action-kind order. Classification strength remains OPEN (D11). | Compare direct Play vs Save, delayed yellow3 vs critical b5 Save, exact blue clue vs ambiguous rank2, and rank3 getting two cards vs color getting one. | `docs/h-group/other-general-strategy.md:L16-L24`, `L96-L359` |
| F19 Prompt / Play Connection | **DOC RULE + HSM CONTRACT.** An unready Play target can assign a missing prerequisite to the unique owner of qualifying already-clued candidates, including the recipient. No Prompt when multiple players visibly hold candidates. | Stacks, target clue/focus, every player’s visible literal clues, and owner-relative candidate identities; actual hidden connector is not evidence to its owner. | Persistent: target, ordered prerequisites, owner, card candidates, obligation/source. Ephemeral: current qualifying-owner reduction and readiness. | Save meaning suppresses the would-be Prompt in the documented Critical-Save case. Glossary’s unique-owner rule is absent from guide examples and must not be dropped. | Basic r4 target with Bob’s clued red -> Prompt r3; repeat with qualifying candidates in two players -> no Prompt under glossary. | `docs/h-group/prompt.md:L3-L37`, `L146-L210`; `CONTEXT.md:L331-L349` |
| F20 Prompt candidate sequence | **DOC RULE.** Within the Prompt owner’s qualifying clued cards, play left-to-right until the promised connector is found; every preceding card must play successfully. Exactly one is current and later candidates wait. | Owner sees literal clues and public reveals, not own identities. | Persistent: Stable Card IDs, candidate order, current/waiting status, target dependency. Ephemeral: outcome of latest candidate play and next-current reduction. | Do not skip; stop on connector. Failure/misplay behavior and full qualification predicate are omitted (D08). | Blue3 then green3 then promised red3: promote in order, keep target waiting, stop after red3. | `docs/h-group/prompt.md:L38-L67`, `L109-L144`; `docs/h-group/figure-layout.md:L423-L443`; `CONTEXT.md:L339-L349` |
| F21 Self-Prompt terminology | **DOC RULE, vocabulary conflict.** Guide calls a recipient-owned connector “Self-Prompt”; glossary folds it into Prompt and explicitly avoids `Self-Prompt`. Correlation between connector and target suits must survive reveal. | Recipient’s own clued candidate domain plus public target clue/stacks. | Persistent: correlated connector/target alternatives and obligation. Ephemeral: reveal-based narrowing. | Whether the label is observable or display-only is OPEN. The guide’s repair example also labels the focus Play/Tempo and the connector Prompt. | Correlated `{g3,b3}` / `{g4,b4}`, reveal b3, narrow target to b4. | `docs/h-group/prompt.md:L69-L105`, `L282-L348`; `docs/h-group/figure-layout.md:L268-L280`; `CONTEXT.md:L335-L349` |
| F22 Finesse | **DOC RULE.** If a Play target lacks a prerequisite, no qualifying Prompt is possible, and clue source is trusted, a player may infer their Finesse Position is the connector and blind-play it. | Public clue/target/stacks; absence of observer-possible Prompt; connector owner’s hidden identity remains unavailable. | Persistent: clue source, selected card, candidate connector identity, target dependency, obligation. Ephemeral: Finesse Position at clue boundary. | Source trust makes this convention-derived and retractable, not literal. Multi-finesse/self-finesse shapes are unspecified by these pages. | r4 target at stack2, no clued r3, Bob’s leftmost unclued card becomes r3 Finesse; blind play then target. | `docs/h-group/finesse.md:L3-L16`, `L57-L95`; `CONTEXT.md:L195-L217`, `L343-L349` |
| F23 Prompt over Finesse; finessed-as-gotten | **DOC RULE.** Any observer-possible Prompt takes precedence over Finesse. A finessed card counts as invisibly clued/already gotten for later focus. | Candidate domains, literal clued cards, current Finesse source, later touch geometry. | Persistent: surviving Finesse status/source. Ephemeral: Prompt/Finesse reduction and later focus. | The guide example uses possibility, not actual hidden identity. Multiple possible owners require glossary unique-owner logic (D07). | Bob’s clued rank3 could be y3, so y4 clue is Prompt, not Finesse; later clue touching finessed+new focuses new. | `docs/h-group/finesse.md:L43-L49`, `L97-L101`, `L170-L231`; `CONTEXT.md:L335-L349` |
| F24 Finesse urgency | **DOC DEFAULT.** A finessed player should usually blind-play immediately, even over an important play/good clue, to resynchronize interpretations. | Current surviving Finesse obligation and public turn order. | Persistent: obligation. Ephemeral: current action priority. | “Usually” leaves exceptions and violation strength unspecified; do not compile it as exceptionless (D10). | Put a direct known play and a Finesse obligation in the same hand; preserve the unresolved exception policy rather than inventing one. | `docs/h-group/finesse.md:L51-L55` |
| F25 Mistaken Action and source retraction | **HSM CONTRACT.** An action is Mistaken only if every complete evidence-compatible explanation violates after applicability, priority, and exceptions. Literal facts survive; all Convention Applications/Derived Beliefs sourced from it are disabled. | Exact complete explanations using Observer-Legal Evidence; never assumed compliance as evidence. | Persistent: stable source identities and justification formulas. Ephemeral: complete explanation quantification and fixed-point status. | One following explanation prevents Mistaken status. Downstream Prompt/Finesse/notes must retract transitively without rewriting history. | Construct two explanations, one following and one violating -> not Mistaken; remove following witness -> source-derived obligations retract. | `CONTEXT.md:L183-L217`, `L219-L225` |
| F26 Meaning constraints and symbolic applications | **HSM CONTRACT.** Each valid application is TRUE in all represented worlds, FALSE in none, or UNRESOLVED in some. Meanings are independent/coexistent unless a named rule supplies min/max cardinality. | Observer-legal evidence and exact feasible physical worlds. | Persistent: stable application identity/source. Ephemeral/current: three-valued state and supported domains. | Do not impose one-hot interpretation, probability, heuristic preference, or flatten correlated worlds. | Two compatible Play/Save meanings with no Meaning Constraint may both survive; a supplied min/max constraint must be enforced exactly. | `CONTEXT.md:L195-L213`, `L299-L309` |
| F27 Selected-action operation and result | **HSM CONTRACT.** `evaluate_selected_action` classifies one already authority-legal action at its unchanged pre-transition Replay Boundary and returns only hierarchy-resolved `FollowViolation`. Training and Selected Rollout Timing share it. | Observer Replay Projection and selected action; no Physical Truth Overlay. | Persistent input: archive through boundary. Ephemeral: action-local plan/solve/result. | Classification happens before transition. It returns no beliefs, explanations, search detail, failure payload, or telemetry. No generic evaluator/third operation exists. | Assert selected-action result is identical in training and timing for same archive/observer/action, and archive transition occurs only afterward. | `docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md:L19-L54`, `L56-L83`; `CONTEXT.md:L227-L229`, `L247-L249` |
| F28 Counterfactual clue boundary | **HSM CONTRACT.** Candidate clue classification may form a Counterfactual Post-Clue Projection containing literal clue information plus jointly supported interpretation, but no reveal, draw, turn advance, or future-event consequences. | Pre-transition observer projection and hypothetical authority-legal clue geometry. | Ephemeral only: counterfactual projection and solve. | Do not leak actual post-transition draw/reveal or use future action response to classify the current clue. Connections may be represented symbolically, not executed. | Classify a clue whose target would later draw a card; changing that hidden future draw must not affect current classification. | `CONTEXT.md:L303-L309`; ADR-0024 `L39-L51` |
| F29 Hierarchy-resolved Follow / Violation | **HSM CONTRACT.** A classification row stores two resolved Booleans. Both false has no named third state. Save and Good Touch evidence are independent before hierarchy; a surviving violation wins the final action. | Complete exact rule contributions for the selected action. | Ephemeral: rule rows, evidence, hierarchy reduction; only pair is returned/recorded. | Do not treat peer semantic meanings as independent violations. Sources do not explicitly enumerate every total hierarchy tie, and they do not explicitly state whether both returned bits can ever be true (D15). | Urgent Save with side Bad Touch must not be reported as following merely because Save evidence exists. | `CONTEXT.md:L135-L141`; `docs/h-group/save-principle.md:L11-L20`; ADR-0024 `L39-L43` |

## Exact selected-action invariants

These invariants separate the external result from the exact internal semantics
needed to produce it.

1. **Pre-transition boundary.** Classify an already authority-legal selected action
   against the unchanged pre-transition Replay Boundary; advance archive/game only
   afterward (ADR-0024 `L39-L43`, `L58-L64`, `L73-L80`).
2. **Narrow output.** Return only hierarchy-resolved Follow and Violation. Notes,
   supported domains, applications, explanations, and search evidence remain
   internal for this operation (`CONTEXT.md:L227-L229`, `L247-L249`).
3. **Observer boundary.** Semantic rules consume only Observer Replay Projection;
   still-hidden own identities and Physical Truth Overlay never influence the
   solve (`CONTEXT.md:L219-L237`).
4. **Historical actor boundary.** Later evidence available to the selected outer
   observer never becomes retroactive knowledge of a historical actor
   (`CONTEXT.md:L219-L225`, `L239-L245`).
5. **Literal immutability.** Accepted action facts and complete clue touch geometry
   are observer-independent and cannot be retracted by convention interpretation
   (`CONTEXT.md:L187-L197`; figure layout `L90-L142`).
6. **Exact physical witness.** Every explanation obeys exact deck multiplicities,
   public reveals, negative clues, stacks, and card locations; independent per-card
   domains are insufficient when they lack a joint physical witness (overview
   `L5-L13`; `CONTEXT.md:L175-L181`, `L299-L301`).
7. **Stable card continuity.** Literal clues, meanings, sources, and obligations
   follow Stable Card ID across slot shifts (`CONTEXT.md:L163-L173`).
8. **Deterministic focus.** Compute exactly one focus from pre-clue gotten/touched
   status and pre-clue chop, including the finessed-as-gotten extension (single
   focus `L10-L22`; finesse `L97-L101`).
9. **Reason-preserving ambiguity.** Retain simultaneous Play, Delayed Play, Save,
   Good Touch, Prompt, and Finesse support with exact provenance; never flatten
   them into an unlabelled union (figure layout `L256-L287`, `L398-L443`).
10. **No implicit one-hot.** Peer Convention Applications coexist unless a named
    Meaning Constraint supplies an exact min/max (`CONTEXT.md:L195-L213`).
11. **Three-valued exactness.** TRUE means all represented feasible worlds, FALSE
    means none, and UNRESOLVED means some; no probability or heuristic threshold
    may replace this state (`CONTEXT.md:L195-L201`).
12. **Complete connection correlation.** A Play target remains correlated with its
    complete ordered connector chain; readiness is derived by replay, and no
    missing link may require a future clue (`CONTEXT.md:L331-L345`; delayed play
    `L6-L17`).
13. **Prompt determinism.** Prompt requires one qualifying owner, selects the
    left-to-right card sequence, advances one successful reveal at a time, and
    stops at the connector (`CONTEXT.md:L335-L349`; prompt `L38-L42`, `L109-L119`).
14. **Prompt-before-Finesse.** Any qualifying observer-possible Prompt eliminates
    Finesse under the documented reduction (finesse `L43-L49`, `L202-L206`).
15. **Source-sensitive Finesse.** A Finesse is a convention-derived obligation
    justified by a trusted clue source, never a literal own-card fact (finesse
    `L7-L16`; `CONTEXT.md:L195-L217`).
16. **Mistaken universal quantifier.** Disable an action source only when every
    complete evidence-compatible explanation violates; preserve literal facts and
    retract every transitive derived dependency (`CONTEXT.md:L203-L217`).
17. **Configured rule applicability.** MCVP cannot be assumed enabled: the glossary
    says optional/default-off even though the guide speaks categorically
    (`CONTEXT.md:L315-L317`; MCVP `L47-L51`).
18. **Independent principle evidence, hierarchy once.** Evaluate focus Bad Touch,
    side Bad Touch, Save Principle, and other applicable rules without erasing a
    conflicting contribution; then apply the documented violation-wins hierarchy
    (Good Touch `L3-L7`; Save Principle `L11-L20`).
19. **Counterfactual containment.** A selected clue’s transient projection includes
    its clue facts/meaning but excludes reveal, draw, turn advance, and future
    consequences (`CONTEXT.md:L303-L309`).
20. **No invented priority.** Words such as “usually,” “prefer,” “probably,” and
    “in general” do not become hard violations without another authority that
    specifies applicability and hierarchy (delayed play `L155-L159`; finesse
    `L51-L55`; other strategy `L16-L28`).

## Document-by-document coverage audit

Every normative file has a row below. “Scenario coverage” means a source-derived
future oracle case, not an assertion that an existing executable test covers it.

| Normative document | Matrix / invariant coverage | Scenario coverage and review result |
|---|---|---|
| `docs/h-group/2-save.md` | F11; invariants 9, 17 | Fresh chop 2, non-chop Play, dual Play/Save, visible twin, double chop, discarded-twin Critical Save. Fully represented; Early-Game clause remains subject to D01. |
| `docs/h-group/5-save.md` | F10, F14 | Fresh chop 5, non-chop 5, re-touch plus new chop 5, known-Trash delegation. Fully represented; guide’s “Trash” example participates in D04. |
| `docs/h-group/chop.md` | F05; invariants 7–8 | Four chop layouts, Trash-before-chop, all-clued hand. Fully represented; all-clued known-Trash interaction is D16. |
| `docs/h-group/clue-interpretation.md` | F07–F09 | Play-only green, rank-2 Play, delayed red3, dual delayed/critical blue. Fully represented; dual wording/taxonomy is D06. |
| `docs/h-group/critical-save.md` | F10–F12 | Direct/delayed/critical union, sequential white saves, visible-twin exclusion, final-copy 2. Fully represented; critical/Trash boundary is D17. |
| `docs/h-group/delayed-play-clues.md` | F08; invariant 12 | Single link, missing intermediate, mixed direct/delayed, multi-link chain. Fully represented; generalized later retraction/readiness is D12. |
| `docs/h-group/early-game.md` | F16; invariant 17 | Any-discard example, mandatory delayed clue, Good-Touch restriction, no-action fallback. Fully represented; source is malformed and conflicts with glossary (D01–D02). |
| `docs/h-group/figure-layout.md` | F01–F06, F09, F20 | Coordinates, literal vs teaching fields, current notes, grounding, reason coexistence, ordered Prompt status. Fully represented; figure vocabulary is not selected-action output. |
| `docs/h-group/finesse.md` | F22–F24; invariants 14–15 | Basic/shifted Finesse, Prompt suppression, finessed-as-gotten focus. Fully represented; urgency and unsupported shapes are D09–D10. |
| `docs/h-group/good-touch-principle.md` | F13; invariant 18 | Useful side touch, duplicate side, own-hidden duplicate, both clue forms duplicate. Fully represented; Trash wording and Blue/Red typo are D04 and D14. |
| `docs/h-group/minimum-clue-value-principle.md` | F15; invariants 17, 20 | No-nonsense clue, forced Tempo, focus-sensitive rejected Tempo. Fully represented; activation/value/exception conflict is D03. |
| `docs/h-group/other-general-strategy.md` | F17–F18; invariant 20 | Delegated save, Play-over-Save, delayed reversal, color specificity, rank reach. Fully represented at source strength; classification status is D11. |
| `docs/h-group/overview.md` | F01, F07; invariants 3, 5–6 | Five-player physical rules, visibility, literal clue legality, action transitions/final round. Fully represented; figure naming omits Player 4 (D13). |
| `docs/h-group/play-clues.md` | F07, F09 | Color and rank Play domains; direct message only to focus. Fully represented; subtype lattice remains D06. |
| `docs/h-group/prompt.md` | F19–F21; invariants 12–14 | Ordinary/Self Prompt, ordered candidates, Save suppression, order-repair Tempo. Fully represented; unique-owner, label, and failure gaps are D06–D08. |
| `docs/h-group/save-principle.md` | F13–F14, F17, F29; invariant 18 | Urgent bad-side Save, save-before-play, wrong-form 2. Fully represented; strategic “override” versus classifier result and uniqueness are D05/D18. |
| `docs/h-group/single-card-focus.md` | F05–F06; invariant 8 | All four focus cases and re-touch examples. Fully represented; Finesse supplies an extension to literal “new” (D06). |

Coverage count: **17/17 normative documents**, **29 reconciled feature rows**, and
**20 selected-action invariants**. All worked-question families appear in at least
one matrix scenario; this review does not claim executable corpus coverage.

## Extractor fidelity review

I checked every substantive claim in the three extraction artifacts. Claims not
listed as a correction below are supported at the lexical strength stated in their
own cited source. The principal risk is not wrong examples; it is promoting a
necessary semantic inference into an explicit source fact or into selected-action
output.

### `core.md`

| Extractor area | Verdict | Required qualification or correction |
|---|---|---|
| §§1–3 physical layer, literals, coordinates, focus | Supported | “Deck order/current physical state persist” and “meaning follows physical card” are DERIVED/HSM-contract requirements, not storage rules stated by the six assigned guides. Finessed-as-gotten extends the literal focus definition. |
| §4 Play and clue reduction | Supported | “Every legal convention clue” must mean convention-permitted after authority legality. Play/Delayed/Prompt/Tempo are informal refinements of Play, not a formally complete subtype lattice (D06). |
| §5 note/observer contract | Supported with boundary correction | Reason-labelled current notes are semantically required internal evidence, but selected-action returns only `FollowViolation`; notes are not externally observable selected-action payload (F27). |
| §§6.1–6.3 Prompt/Self-Prompt | Supported examples; incomplete generalization | The guide does not fully define qualifying candidates, multi-owner reduction, or failure. `CONTEXT.md:L335-L349` adds unique owner and rejects multi-player ownership. “Self-Prompt” conflicts with canonical glossary vocabulary (D06–D08). |
| §6.4 “Save priority” | Too broad as a heading | The source proves Critical Save suppresses Prompt in one worked case. It does not state that every surviving Save alternative globally suppresses every Prompt; retain the exact applicability gap (D07). |
| §7 synthesized order | DERIVED, not normative | It is a useful concordance, not a complete hierarchy or implementation order; it must not resolve Good Touch/Save/MCVP or strategy-default conflicts. |
| §8 “required observable invariants” | Mostly internal invariants | Literal/focus/result effects can influence output, but reason provenance, note state, and connection details are internal semantics, not returned fields. Rename mentally to “required semantic invariants.” |
| §9 gap list | Supported | Add glossary unique-owner Prompt, Early/MCVP/Good-Touch conflicts, and selected-action narrow-result boundary, which lay outside that extractor’s assigned subset. |

### `temporal-and-strategy.md`

| Extractor area | Verdict | Required qualification or correction |
|---|---|---|
| Delayed Play matrix and dossier | Supported with derived label | Complete-link/no-future-clue is explicit. Universal readiness is strongly demonstrated by two examples but not stated as a formal general axiom; the extractor correctly flags this later. |
| Finesse matrix and dossier | Supported | Persistence/retraction fields are DERIVED from source-sensitive semantics plus `CONTEXT`, not guide-specified storage. “No simultaneous Finesse” is proved only where Prompt precedence applies. |
| Early Game | Correctly flags conflict | Do not use either guide or glossary predicate until D01 is resolved. The extractor properly records the malformed sentence and weak Question-1 premise. |
| MCVP / Tempo | Correctly flags conflict | The categorical guide cannot override optional/default-off configuration or the broader glossary value predicate. “Special situations” remains open (D03). |
| General strategy | Correctly preserves defaults | These conditional preferences cannot be promoted to Follow/Violation rows absent an applicability/hierarchy authority (D11). |
| Required state inventory | DERIVED semantic inventory | Stable IDs, provenance, histories, and connection maps are necessary information, not a prescribed persistent representation. |
| Conclusions | Supported at stated strength | “Exact temporal relation” means semantic exactness, not that the guides specify a complete implementation, cache, or invalidation protocol. |

### `save-and-touch.md`

| Extractor area | Verdict | Required qualification or correction |
|---|---|---|
| Observer and selected-action boundary | Supported | Its note/candidate discussions are internal semantics; only Follow/Violation is returned. |
| Chop, Good Touch, Save, 5/2/Critical dossiers | Source-faithful | It correctly preserves focus/side separation, exact clue forms, coexistence, and violation-wins. Retained-fact lists are DERIVED semantic requirements rather than specified data structures. |
| Trash / duplicate analysis | Correctly finds inconsistency | The “two or more copies clued” sentence conflicts with single-other-copy duplicate examples and a 5-Save example calling the unclued twin Trash (D04). |
| Early-Game uses at lines 381–382, 421–422, 526, 548–549, 665–666 | Must not be treated as resolved | Those lines import the glossary’s “non-Trash chop” predicate into the 2-Save guide. Because the full corpus conflicts, these are conditional on the glossary interpretation, not source-set conclusions (D01). |
| Criticality and visible copies | Supported with world-relative reading | A visible live twin disproves final-copy criticality in that possible world. The guide does not fully define already-played/unreachable interaction (D17). |
| Discrepancy ledger | Supported | D1 is explicitly reconciled by the same page’s classifier preamble; its other gaps remain open. Its concrete Good-Touch identity typo is confirmed (D14). |
| “Five-player is an inference” | Over-cautious, not harmful | Overview explicitly supports five-player Hanabi and four-card hands; applying unqualified “players/other hands” rules to Player 4 is the ordinary normative reading, while figure naming/test coverage remains incomplete (D13). |

### Cross-extractor omissions and disagreements

- No extractor may treat current notes, semantic domains, or explanations as the
  selected-action result; ADR-0024 and `CONTEXT.md` restrict it to
  `FollowViolation` (F27).
- ADR-0024's `ActionLocalPlan` is an engine-owned compiled plan, not a synonym for
  the guide's player-facing card note. Its mention of private feasible-world
  enumeration does not authorize exposing `HSM Diagnosis` objects; the glossary
  expressly keeps such materialization private (`CONTEXT.md:L255-L261`). No
  operation-boundary contradiction was found between ADR-0024 and `CONTEXT.md`.
- `core.md` uses guide `Self-Prompt`; `temporal-and-strategy.md` and the glossary
  use Prompt/Finesse obligations. Canonical vocabulary folds recipient ownership
  into Prompt, but guide display labels remain a source discrepancy (D06).
- `save-and-touch.md` conditionally selects the glossary Early-Game predicate in
  several otherwise-source-faithful invariants; `temporal-and-strategy.md`
  correctly leaves the guide/glossary conflict unresolved. This review adopts the
  latter handling: no selection (D01).
- All three inventories describe facts that must be recoverable. None proves that
  each fact must be retained incrementally; persistence versus replay is an
  algorithm-design question outside Phase 1.

## Disagreement and blocking-ambiguity ledger

No interpretation is silently selected here.

| ID | Disagreement / missing rule | Exact conflicting or incomplete authorities | Status and affected semantics |
|---|---|---|---|
| D01 | Early Game phase predicate | Guide says before any player discards chop (`early-game.md:L3-L8`); Question 1 says Mid-Game merely “because Bob discarded” without proving chop (`L10-L46`); glossary excludes known-Trash chop discards (`CONTEXT.md:L319-L321`). | **BLOCKING** for Early action licensing, double-chop 2, history state, Follow/Violation. |
| D02 | Corrupted normative Early sentence | `early-game.md:L5-L8` splits “Save Clues” around a Markdown thematic rule. | **BLOCKING textual defect** for verbatim authority, though intended phrase is evident. Preserve defect; do not edit protected source. |
| D03 | MCVP activation, value, Tempo, and exceptions | Guide makes MCVP categorical and credits newly gotten Play/Save (`minimum-clue-value-principle.md:L11-L20`, `L47-L51`); glossary makes it optional/default-off and also credits Good Touch/new Prompt/Finesse, with a narrower Tempo definition (`CONTEXT.md:L311-L317`); Prompt adds order-repair exception (`prompt.md:L282-L348`). | **BLOCKING unless runtime configuration and authoritative applicability are supplied.** |
| D04 | Good-Touch known-Trash side exception and duplicate/Trash threshold | HSM preamble/glossary permit known-Trash sides (`good-touch-principle.md:L3-L7`; `CONTEXT.md:L323-L325`); body says only eventually played and intentionally avoids Trash (`L9-L18`). Body says “two or more copies ... Clued,” while examples treat one other clued twin as duplicate/Trash (`L20-L65`; `5-save.md:L133-L145`). | **BLOCKING** for exact Good-Touch/Trash classification in these cases. |
| D05 | Save “override” versus final violation | Traditional language permits breaking any rule (`save-principle.md:L22-L40`), while classifier preamble retains Good-Touch violation and says violation wins (`L11-L20`). | Resolved for HSM classification by the page-specific preamble; still a terminology conflict in teaching prose. |
| D06 | Informal subtype and label lattice | Guide allows only Play/Save (`play-clues.md:L3-L8`) but separately labels Delayed Play, Prompt, Self-Prompt, Finesse, Tempo, and saves (`figure-layout.md:L124-L142`, `L268-L280`). Self-Prompt examples label connector Prompt; glossary says Prompt includes recipient and avoids Self-Prompt (`CONTEXT.md:L335-L349`). | **BLOCKING** only if byte-level labels are observable; semantic relation can be specified without choosing display names. |
| D07 | Prompt qualification and unique-owner reduction | Guide examples do not exhaustively define candidate eligibility/multiple owners (`prompt.md:L3-L42`); glossary requires one unique player and rejects multiple visible owners (`CONTEXT.md:L335-L349`); Critical-Save example suppresses one would-be Prompt (`prompt.md:L146-L210`) without a global Save/Prompt rule. | **BLOCKING** for exact Prompt creation beyond covered examples. |
| D08 | Prompt failure, cancellation, and simultaneous connections | Giver must make all prefix candidates play (`prompt.md:L109-L119`), but actual misplay, target cancellation, duplicate connectors, re-clues, and concurrent connection ordering are absent. | **BLOCKING** for adversarial histories containing these shapes. |
| D09 | Finesse scope and source retraction | Basic clue assumes giver is not mistaken (`finesse.md:L7-L16`); guide omits multi-finesse/self-finesse/cancellation. Glossary Mistaken Action requires source retraction (`CONTEXT.md:L203-L217`). | **BLOCKING** beyond documented basic Finesse unless current HSM/source contract supplies the missing cases. |
| D10 | Finesse urgency is non-total | “Usually” blind-play immediately (`finesse.md:L51-L55`) supplies no exception predicate or violation strength. | **BLOCKING** for classifying an action that defers a valid Finesse in an unspecified exception case. |
| D11 | General-strategy preferences versus HSM classification | “Need to,” “should,” “in general,” and “prefer” coexist (`other-general-strategy.md:L9-L28`) without rule rows/hierarchy or a formal teammate-capability horizon. | **BLOCKING** if these preferences are intended to produce Follow/Violation; otherwise keep them advisory. |
| D12 | Universal readiness after alternatives retract | Examples require waiting across all surviving direct/delayed alternatives (`delayed-play-clues.md:L13-L17`, `L225-L232`), but no formal later-support-loss transition is stated. | Derived invariant is strong; exact invalidation behavior remains **OPEN**. |
| D13 | Five-player figure/test coverage | Overview supports five players/four-card hands (`overview.md:L5-L24`); figure vocabulary names only Alice–Donald (`figure-layout.md:L12-L17`); examples rarely exercise five players. | Not a semantic contradiction, but **coverage gap** for Player 4 quantifiers and adversarial tests. |
| D14 | Concrete Good-Touch figure typo | Question has Bob Slot 0 Blue 3 and prose/note `{b3}` (`good-touch-principle.md:L133-L153`), but result figure prints `Card: Red 3` (`L165-L170`). | **BLOCKING only as a literal fixture**; prose/note intent is clear, source must remain unchanged. |
| D15 | Complete hierarchy and pair codomain | Glossary says two hierarchy-resolved Booleans and both false is unnamed (`CONTEXT.md:L135-L141`); Save page supplies violation-wins for one interaction (`save-principle.md:L11-L20`) but sources here do not enumerate all ties or state whether both final bits may be true. | **BLOCKING** for deriving the complete reducer solely from Phase-1 docs. |
| D16 | All-clued hand with known Trash | Chop guide says all-clued means no chop/no discard (`chop.md:L143-L169`) but also commands clued known Trash before chop (`L9-L13`); intersection is not shown. Authority may permit discard regardless. | **BLOCKING** for convention classification of that intersection; never confuse with authority legality. |
| D17 | Criticality versus played/completed/unreachable Trash | Critical is final not-discarded copy (`critical-save.md:L3-L9`); Trash includes never playable (`good-touch-principle.md:L13-L18`); precedence for already-played identity or lost prerequisite is unstated. | **BLOCKING** in these boundary cases. |
| D18 | “Unique playable” and “earlier discard option” | Save body lists unique playable (`save-principle.md:L22-L29`); preamble requires supported Play but does not define uniqueness and does not define order in “earlier discard option” (`L3-L9`; `CONTEXT.md:L327-L329`). | **BLOCKING** for exact Save applicability without source/current-code concordance. |
| D19 | Viewpoint and memory for visible-duplicate 2 | “Visible in someone else’s hand” (`2-save.md:L35-L42`) does not name viewpoint or remembered-visibility lifetime; HSM observer contract allows observer-legal remembered evidence (`CONTEXT.md:L219-L225`). | **BLOCKING** for retrospective observer replay unless current source/tests resolve it. |
| D20 | Guide “illegal/should” language versus operation contract | Worked solutions often call convention actions illegal or prescribe one move; selected-action receives an already authority-legal action and returns hierarchy-resolved pair only (ADR-0024 `L39-L43`; `CONTEXT.md:L227-L229`). | **BLOCKING** wherever no explicit rule row/hierarchy maps the advice to Follow/Violation. |

## Final source-fidelity assessment

The extractors collectively cover every convention document and preserve nearly
all worked examples accurately. The reconciled contract is not yet closed.
Unconditional semantic blockers are D01, D03–D04, D07–D10, and D15–D20.
Conditional/text-or-fixture blockers are D02, D06, D11, and D14. D12 is an open
invalidation rule and D13 is a five-player coverage gap. In particular, no
candidate may silently choose an Early-Game predicate, enable MCVP, turn strategy
advice into a hard violation, infer Prompt/Finesse behavior for undocumented
shapes, or expose current notes as selected-action output.

This review selects no algorithm and prescribes no state representation. It fixes
the semantic questions that later algorithm work must either preserve exactly or
carry explicitly as unresolved contract risks.
