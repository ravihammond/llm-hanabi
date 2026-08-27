# Core H-Group convention extraction

## Scope and reading discipline

This is a source extraction, not an algorithm proposal. It covers only the six
assigned normative/interpretive documents:

- `docs/h-group/overview.md`
- `docs/h-group/clue-interpretation.md`
- `docs/h-group/play-clues.md`
- `docs/h-group/single-card-focus.md`
- `docs/h-group/figure-layout.md`
- `docs/h-group/prompt.md`

Repository-relative citations use inclusive line ranges. “Must preserve” below
means that a semantic replacement must reproduce the observable rule described
by this source set; it does not resolve omissions by importing rules from other
H-Group pages. Figures sometimes expose physical identities for teaching, so a
printed `Card:` field is not automatically observer-visible evidence
(`docs/h-group/figure-layout.md:L68-L70`,
`docs/h-group/figure-layout.md:L519-L525`).

## 1. Physical game and public-action substrate

### 1.1 Deck, hands, stacks, and visibility

- **Exact rule.** The deck has 50 cards in five suits; each suit has three 1s,
  two each of ranks 2, 3, and 4, and one 5. A firework is one suit built exactly
  in rank order 1 through 5
  (`docs/h-group/overview.md:L5-L13`, `docs/h-group/overview.md:L66-L69`).
- **Prerequisites/input.** Player count determines initial hand size: five cards
  for two or three players, four for four or five players
  (`docs/h-group/overview.md:L15-L22`).
- **Information boundary.** A player never directly sees the color/rank of cards
  in their own hand; every other player can see those identities
  (`docs/h-group/overview.md:L24-L24`). Public stacks, face-up discards, tokens,
  and declared actions are table-visible by the ordinary rules
  (`docs/h-group/overview.md:L17-L17`, `docs/h-group/overview.md:L34-L34`,
  `docs/h-group/overview.md:L51-L53`).
- **Cross-turn state.** Physical cards, deck order, hands, discard pile,
  fireworks, clue tokens, life tokens, and final-round progress persist. Exact
  deck multiplicity is therefore a hard feasibility constraint, not an
  independent-card approximation.
- **Ambiguity.** An owner may have several identities consistent with clues and
  public facts; visible physical truth in another hand does not imply that its
  owner knows it.
- **Interaction/priority.** Grounded copy, stack, trash, and clue information
  filters convention-level card notes before positive convention reasons are
  represented (`docs/h-group/figure-layout.md:L350-L358`).
- **Edge cases.** A five-player hand has four slots; the fifth player is supported
  by the game rules even though the figure-name vocabulary lists only Alice
  through Donald (`docs/h-group/overview.md:L5-L5`,
  `docs/h-group/figure-layout.md:L12-L17`,
  `docs/h-group/figure-layout.md:L36-L38`).
- **Correctness invariants.** Never expose a still-hidden own-card identity to
  that owner; never admit more physical copies of an identity than the deck
  contains; never call a rank playable unless it is the next rank of its suit.

### 1.2 Turn and action rules

- **Exact rule.** A random player starts, turns then proceed in ascending seat
  order cyclically, and the acting player must take exactly one clue, discard,
  or play action; skipping and free communication are forbidden
  (`docs/h-group/overview.md:L26-L34`).
- **Clue prerequisites and effects.** A clue targets another player, consumes one
  clue token, names exactly one color or one rank, touches at least one card, and
  must touch every matching card. It is unavailable with zero clue tokens
  (`docs/h-group/overview.md:L36-L49`).
- **Discard prerequisites and effects.** A discard is unavailable at eight clue
  tokens; otherwise it makes the card public, restores a clue token, and draws
  a new card on the left when a draw is available
  (`docs/h-group/overview.md:L51-L55`).
- **Play effects.** A correct next card enters its stack; any other identity goes
  face-up to trash and consumes a life. A replacement is drawn on the left when
  available (`docs/h-group/overview.md:L57-L64`). Successfully playing a 5
  restores a clue token unless already at eight
  (`docs/h-group/overview.md:L71-L73`).
- **Cross-turn state.** Draws and removals change slot positions while clue and
  convention information remains associated with the surviving physical card.
  The documents illustrate this when a focused rank-4 card moves from Slot 3 to
  Slot 2 after another card plays
  (`docs/h-group/prompt.md:L85-L105`).
- **End conditions.** The game ends immediately on the third strike or all five
  completed fireworks. Drawing the last deck card starts a final round in which
  each player, including that drawer, acts once more and no further draw occurs
  (`docs/h-group/overview.md:L75-L83`). Score is the sum of stack heights
  (`docs/h-group/overview.md:L85-L87`).
- **Correctness invariants.** Touch geometry is literal and complete; semantic
  interpretation may not alter which cards the clue physically touched. One
  accepted turn has exactly one action and its public consequences.

### Representative physical-layer tests

1. Construct each supported player count and assert hand size and newest-slot
   convention (`docs/h-group/overview.md:L19-L24`).
2. Reject zero-match, partial-match, zero-token clues; reject a discard at eight
   tokens (`docs/h-group/overview.md:L38-L55`).
3. Exercise a successful next-rank play, a strike, a rank-5 clue restoration at
   seven and eight tokens, and the no-draw final round
   (`docs/h-group/overview.md:L57-L83`).
4. Give an owner and an external observer the same state and assert that only
   the external observer receives that owner’s physical identities
   (`docs/h-group/overview.md:L24-L24`).

## 2. Coordinate, literal clue, and figure semantics

### 2.1 Slots and left-to-right order

- **Exact rule.** Cards enter on the left. In a five-card hand Slot 4 is newest
  and leftmost and Slot 0 is oldest and rightmost; four-card hands list Slots 3
  through 0 under the same convention
  (`docs/h-group/figure-layout.md:L36-L38`,
  `docs/h-group/figure-layout.md:L68-L87`).
- **Cross-turn state.** Slot is a current position, not an immutable card
  identity. After removal, remaining cards may shift, while their clue/note
  history survives (illustrated at `docs/h-group/prompt.md:L85-L105`).
- **Correctness invariant.** Every use of “leftmost” in focus or Prompt ordering
  means the greatest currently occupied slot index.

### 2.2 Literal clue snapshot

- **Exact rule.** `Clues[...]` is explicit clue information already “on” a card,
  distinct from the full interpretation. Every card touched by the shown clue
  gets `Clue this turn`; exactly one gets `Focus Card`; a previously clued card
  is marked re-clued (`docs/h-group/figure-layout.md:L90-L124`).
- **Interpretive metadata.** `Clue Type` is written only where a figure explicitly
  supplies an interpretation, usually on the focus. An omitted type on another
  touched card does not give it an independent direct clue meaning
  (`docs/h-group/figure-layout.md:L124-L142`).
- **Non-semantic metadata.** `Info:` is flexible teaching annotation rather than
  one formal game concept. In particular, `Info: Prompt card` does not mean that
  card received the current clue
  (`docs/h-group/figure-layout.md:L205-L235`). Banners and revealed identities can
  describe correct, illegal, hypothetical, or teaching positions rather than a
  literal client snapshot (`docs/h-group/figure-layout.md:L470-L483`,
  `docs/h-group/figure-layout.md:L519-L525`).
- **Information boundary.** A `Card:` identity printed in a teaching figure must
  not be promoted to knowledge of the card’s owner. `Clues[...]` and the public
  touch set are literal; `Note:` is observer-relative interpretation.
- **Correctness invariant.** A replacement must distinguish literal clue facts,
  convention interpretation, and explanatory figure annotations.

## 3. Single-card focus

### 3.1 Focus selection

- **Exact rule.** Every clue conveys its direct message about exactly one focused
  card. Non-focused touched cards are not playable from that direct message;
  they are merely expected to be useful later
  (`docs/h-group/single-card-focus.md:L3-L8`).
- **Prerequisite definition.** A card is “new” for the current clue exactly when
  it is touched now and had no clue on it beforehand
  (`docs/h-group/single-card-focus.md:L10-L14`).
- **Ordered reduction.** Apply these mutually covering cases:
  1. no new touched card -> leftmost re-touched card;
  2. exactly one new touched card -> that card;
  3. at least two new touched cards and one was on chop -> that chop card;
  4. at least two new touched cards and none was on chop -> leftmost new card.
  (`docs/h-group/single-card-focus.md:L15-L22`).
- **Information visible.** New/re-touched status is derived from public clue
  history. The current chop position must be known at the pre-clue boundary.
  Physical identities are not inputs to focus selection.
- **Cross-turn state.** For each surviving card, retain whether it was previously
  touched. Determine chop before applying the current clue; re-cluing does not
  make a card new (`docs/h-group/single-card-focus.md:L195-L225`).
- **Ambiguity.** Focus itself is deterministic once pre-clue touched status and
  chop are fixed. Identity and meaning may remain ambiguous after focus.
- **Interactions/priority.** Chop-focus has precedence over the general leftmost-
  new rule when two or more cards are new
  (`docs/h-group/single-card-focus.md:L46-L50`). Non-focus touched cards may gain
  Good Touch support but still do not receive the focus’s immediate-play command
  (`docs/h-group/figure-layout.md:L162-L170`).
- **Edge cases.** A clue touching only old cards still has one focus. A clue may
  re-touch old cards and introduce one or several new cards. A fully unclued
  hand with chop touched focuses chop; without chop touched it focuses the
  leftmost touched card (`docs/h-group/single-card-focus.md:L73-L107`,
  `docs/h-group/single-card-focus.md:L132-L166`).
- **Correctness invariants.** Exactly one focus; focus depends on pre-clue status;
  no identity-dependent focus choice; at most the focus receives the clue’s
  direct Play/Save instruction.

### Representative focus tests

1. All touched cards old: focus the leftmost re-touch (directly from case 1).
2. One new plus one old: focus the sole new card, as Slot 2 in the blue example
   (`docs/h-group/single-card-focus.md:L191-L225`).
3. Several new, none chop: focus highest-index new, as Slot 4 in the four-white
   example (`docs/h-group/single-card-focus.md:L73-L107`).
4. Several new including chop: focus chop, as Slot 0 in the five-green example
   (`docs/h-group/single-card-focus.md:L132-L166`).
5. Several new plus old clued cards to the right: compute the pre-clue chop and
   reproduce Slot 2 in Question 4
   (`docs/h-group/single-card-focus.md:L250-L284`).

## 4. Play clues and top-level clue meaning

### 4.1 Two umbrella meanings

- **Exact rule.** Every legal convention clue has a specific meaning and is an
  umbrella Play Clue (“play the focused card”) or Save Clue (“save the focused
  card for later”) (`docs/h-group/play-clues.md:L3-L8`).
- **Prerequisites.** The clue must first be authority-legal and its focus must be
  selected. A simple immediate Play meaning requires a currently playable
  identity compatible with the literal color/rank clue.
- **Information visible.** The owner derives candidate identity from the public
  clue, focus, fireworks, and their observer-legal knowledge—not from their
  hidden physical identity. Other players track what the owner ought to infer
  (`docs/h-group/figure-layout.md:L284-L287`).
- **Cross-turn state.** The direct meaning and its reason-labeled identity set
  survive as a current note and may narrow as grounded facts or connection
  progress changes.
- **Ambiguity.** A rank Play clue can denote any suit whose card of that rank is
  currently playable; a color Play clue denotes the next needed rank of that
  color. The examples yield `{y1,b1}`, `{b2}`, and `{r4,g4,b4}`
  (`docs/h-group/play-clues.md:L31-L49`,
  `docs/h-group/play-clues.md:L54-L98`,
  `docs/h-group/play-clues.md:L103-L148`).
- **Interactions.** Prompt/Finesse connections can make a focused, not-yet-
  playable card a delayed Play target. Save subtypes and Delayed Play are refined
  meanings inside the umbrella taxonomy, although the assigned text does not
  give a formal subtype lattice.
- **Edge cases.** The direct Play command applies only to the focus when multiple
  cards were touched (`docs/h-group/single-card-focus.md:L6-L8`).
- **Correctness invariants.** A simple Play candidate must satisfy literal clue
  information and next-rank playability. Never flatten a non-focused touch into
  an immediate Play command.

### 4.2 Clue-interpretation reduction

- **Exact rule.** Interpret in this order: determine focus; determine Play, Save,
  or retained dual possibility; then record every playable identity and every
  saved identity that remains possible
  (`docs/h-group/clue-interpretation.md:L9-L21`).
- **Priority.** A non-chop focus is always Play. A chop focus may be Play, Save,
  or both until identity-specific rules resolve it
  (`docs/h-group/clue-interpretation.md:L13-L20`). There is no default one-hot
  reduction when both reasons survive: one clue can preserve Play and Save
  simultaneously (`docs/h-group/clue-interpretation.md:L3-L7`).
- **Reason-preserving ambiguity.** Do not store only the union of identities.
  Keep each identity under the convention reason that supports it
  (`docs/h-group/figure-layout.md:L398-L420`).
- **Identity filtering examples.** A green chop clue with green 2 stacked reduces
  to Play `{g3}` because g4 is neither playable nor critical and g5 requires a
  rank-5 Save clue (`docs/h-group/clue-interpretation.md:L63-L71`). A rank-2 chop
  clue is only Play when every compatible 2 is playable, producing `{y2,g2}`
  (`docs/h-group/clue-interpretation.md:L138-L143`).
- **Delayed interaction.** An already clued prerequisite can support a delayed
  focused identity, as red 2 supports red 3
  (`docs/h-group/clue-interpretation.md:L206-L213`).
- **Dual interpretation edge case.** The blue example retains Delayed Play `{b3}`
  and Critical Save `{b4}` together; `{b5}` is rejected because a 5 Save must use
  rank 5 (`docs/h-group/clue-interpretation.md:L277-L285`).
- **Side-effect edge case.** A clue can “fill in” a re-touched card and make it
  playable without making that side card the clue focus or changing the focus-
  based clue classification (`docs/h-group/clue-interpretation.md:L287-L289`).
- **Correctness invariants.** Preserve simultaneous meanings; retain provenance;
  distinguish focus meaning from re-clue side effects; reject identities whose
  only proposed reason violates that reason’s clue form or prerequisites.

### Representative Play/Save tests

1. Color Play with one focus and empty color stack -> exact rank 1 note
   (`docs/h-group/play-clues.md:L9-L29`).
2. Rank Play with three playable suits -> three reason-equivalent candidates
   (`docs/h-group/play-clues.md:L103-L148`).
3. Chop color clue where only next rank has a legal reason -> Play-only `{g3}`
   (`docs/h-group/clue-interpretation.md:L23-L71`).
4. Rank-2 chop clue with only playable compatible 2s -> no 2-Save branch
   (`docs/h-group/clue-interpretation.md:L102-L143`).
5. Re-touched prerequisite plus new chop focus -> Delayed Play through the
   prerequisite (`docs/h-group/clue-interpretation.md:L170-L213`).
6. Dual Delayed Play/Critical Save case -> preserve both clauses exactly while
   separately narrowing the re-touched 2
   (`docs/h-group/clue-interpretation.md:L240-L307`).

## 5. Current card-note and observer contract

- **Exact representation rule.** `Clues[...]` is explicit information; `Note:` is
  the current convention interpretation. A note contains reason-labelled sets
  of still-considered identities. An identity absent from every clause is not
  currently considered (`docs/h-group/figure-layout.md:L256-L283`).
- **Observer relativity.** Everyone tracks notes on everyone’s cards, but the
  precise intended reading is what the selected observer believes the card’s
  owner currently ought to infer (`docs/h-group/figure-layout.md:L284-L287`).
- **Cross-turn state/update.** Notes are current summaries, not permanent
  historical records. Recompute/update every card’s note after every clue, play,
  discard, draw, stack change, or trash change. The clue facts can remain fixed
  while the interpretation narrows
  (`docs/h-group/figure-layout.md:L307-L312`).
- **Grounding priority.** Apply explicit and negative clue information, exhausted
  copies, played/useless identities, and other public grounded facts before
  writing identities in a positive clause
  (`docs/h-group/figure-layout.md:L350-L358`).
- **Ambiguity/provenance.** Preserve different reasons as separate clauses, in
  particular Play versus Save and convention-specific support
  (`docs/h-group/figure-layout.md:L398-L420`). Ordered connection state is also
  semantic: Prompt notes can be `Current` or `Waiting`
  (`docs/h-group/figure-layout.md:L423-L443`).
- **Trash edge case.** `Trash` is another reason label. It need not erase other
  clauses because a card can be playable and trash in different overlapping
  senses (`docs/h-group/figure-layout.md:L446-L467`).
- **Interaction example.** After blue 3 plays, a delayed `{g4,b4}` target narrows
  to Play `{b4}`, while a prompt `{g3,b3}` connector narrows to `{g3}`
  (`docs/h-group/figure-layout.md:L314-L348`).
- **Correctness invariants.** Notes are observer-relative and post-grounding;
  reason provenance and ordering status are observable semantic content; update
  all affected notes at each public boundary; never treat explanatory `Info:` as
  a belief source.

### Representative note tests

1. Advance one stack and verify both target and connector clauses narrow as in
   the blue-3 example (`docs/h-group/figure-layout.md:L314-L348`).
2. Make a formerly playable identity obsolete and remove only its Play support,
   retaining a Critical Save reason when supported
   (`docs/h-group/figure-layout.md:L360-L396`).
3. Represent one card with simultaneous Play and Save reasons without flattening
   them (`docs/h-group/figure-layout.md:L404-L420`).
4. Remove a candidate card and verify `Current` advances to the next surviving
   `Waiting` Prompt candidate (`docs/h-group/figure-layout.md:L423-L443`).

## 6. Prompt and Self-Prompt

### 6.1 Ordinary Prompt creation

- **Exact rule.** A Play clue on a focused card that is not yet playable can
  promise a missing connecting identity in an already-clued card. The owner of
  that connector is thereby instructed to play it even though they would
  otherwise retain it (`docs/h-group/prompt.md:L3-L10`,
  `docs/h-group/prompt.md:L36-L37`).
- **Prerequisites.** There is a focused Play target, at least one unmet lower-rank
  prerequisite, and a qualifying already-clued unknown card whose owner can
  interpret the promise. In the introductory example red 4 is focused, red 3 is
  missing, and Bob’s previously clued red card becomes Prompt `{r3}`
  (`docs/h-group/prompt.md:L5-L30`).
- **Information visible.** The focus clue and stacks are public. The prompted
  owner sees clue history but not connector identities. Other observers may see
  the physical connector and must still model what its owner ought to infer.
  A clue can therefore communicate to someone other than its recipient
  (`docs/h-group/prompt.md:L36-L37`,
  `docs/h-group/figure-layout.md:L284-L287`).
- **Cross-turn state.** Retain the target, required connector identity, prompted
  owner, ordered candidate cards, current/waiting position, and unresolved/
  satisfied connection. The obligation can span intervening unrelated turns
  (`docs/h-group/prompt.md:L109-L119`).
- **Ambiguity.** The owner may not know which one of several compatible clued
  cards is the promised connector. This is ordered uncertainty, not permission
  to select an arbitrary candidate.
- **Interaction.** The target is held as Delayed Play until the connection is
  discharged; Good Touch can let another observer narrow the target from visible
  connector information (`docs/h-group/prompt.md:L109-L119`).
- **Correctness invariant.** Do not mark the target ready before all promised
  prerequisites relevant to it have resolved; do mark the prompted connector as
  an action obligation for the prompted owner.

### 6.2 Candidate sequence and promise

- **Exact rule.** If several clued cards could be the connector, the prompted
  player plays them left-to-right. If the current card is not the connector but
  plays successfully, continue on later turns until the promised identity is
  found. The clue giver is responsible for ensuring every preceding candidate
  plays successfully (`docs/h-group/prompt.md:L38-L42`,
  `docs/h-group/prompt.md:L109-L119`).
- **Reduction/priority.** Exactly the leftmost unresolved candidate is `Current`;
  later candidates are `Waiting`
  (`docs/h-group/prompt.md:L54-L59`,
  `docs/h-group/figure-layout.md:L280-L282`). Once the expected identity is found,
  stop the sequence and release/narrow the delayed target.
- **Cross-turn state.** Candidate order must survive card-slot shifts and other
  players’ turns. Each public reveal removes the played candidate and either
  completes the obligation or promotes the next candidate.
- **Edge cases.** A wrong candidate is convention-safe only if it plays
  successfully; a giver who cannot ensure that is not entitled to make the
  promise. The example traverses blue 3, then green 3, then red 3 across Bob’s
  turns (`docs/h-group/prompt.md:L109-L135`).
- **Strategy interaction.** Between two legal Prompts, a line that intentionally
  causes a safe preceding candidate and then the connector yields more plays
  than a line whose first candidate is the connector
  (`docs/h-group/prompt.md:L246-L279`). This is a preference example, not a new
  definition of Prompt legality.
- **Correctness invariants.** Deterministic left-to-right action order; no skipping
  a candidate; no continuing after connector discovery; every traversed prefix
  must be guaranteed successful under the clue giver’s knowledge.

### 6.3 Self-Prompt

- **Exact rule.** The clue recipient can also own the connecting already-clued
  card. If no focused identity can currently play and the recipient has a
  qualifying lower-rank clued card, the clue can Self-Prompt that connector
  (`docs/h-group/prompt.md:L69-L89`).
- **Cross-turn update.** Revealing the connector determines/narrows the focused
  delayed target: blue 3 makes the rank-4 target blue 4
  (`docs/h-group/prompt.md:L92-L105`).
- **Ambiguity.** Before reveal, the connector and target can each carry correlated
  suit alternatives (`{g3,b3}` with `{g4,b4}`); they must not be treated as
  independent Cartesian choices.
- **Correctness invariant.** Preserve connector-target identity correlation and
  keep the focused target waiting until the self-connector plays.

### 6.4 Save priority and exceptional Tempo cleanup

- **Save-versus-Prompt priority.** A clue that is actually a Critical Save does
  not trigger a would-be Prompt. With one red 3 already discarded, the red clue
  saves the remaining red 3 and Bob must not react; without that discard the
  example says Bob’s leftmost 2 would be Prompted
  (`docs/h-group/prompt.md:L146-L185`).
- **Out-of-order edge case.** A later white-4 Play clue would Prompt a hand whose
  white 3 sits left of white 2, forcing white 3 to misplay under left-to-right
  order. The giver must first clue rank 3 to produce a Self-Prompt that repairs
  the order (`docs/h-group/prompt.md:L282-L322`).
- **Priority exception.** The cleanup clue is described as a normally disallowed
  Tempo clue under MCVP, but the out-of-order safety reason authorizes breaking
  that rule (`docs/h-group/prompt.md:L317-L323`).
- **Correctness invariants.** Do not infer a Prompt from a surviving Save meaning;
  reject/avoid a Prompt whose required candidate prefix can misplay; retain the
  documented out-of-order Tempo exception.

### Representative Prompt tests

1. Ordinary cross-player Prompt: red-4 focus with red stack at 2 and Bob’s one
   unknown clued red -> Bob’s card is current Prompt `{r3}`, target delayed
   (`docs/h-group/prompt.md:L5-L34`).
2. Two compatible connectors: assert Slot 1 (leftmost) is current and Slot 0 is
   waiting (`docs/h-group/prompt.md:L38-L67`).
3. Self-Prompt: correlated `{g3,b3}` / `{g4,b4}`, then reveal blue 3 and narrow
   target to `{b4}` (`docs/h-group/prompt.md:L69-L105`).
4. Three-card sequence: safe wrong blue 3, safe wrong green 3, promised red 3;
   promote one candidate per reveal and preserve target delay across unrelated
   turns (`docs/h-group/prompt.md:L109-L144`).
5. Save suppression: repeat the same apparent connection with and without a red
   3 discarded; only the no-discard branch Prompts Bob
   (`docs/h-group/prompt.md:L146-L210`).
6. Early connector discovery versus one safe predecessor: stop after discovery
   in the yellow line, traverse two cards in the blue line
   (`docs/h-group/prompt.md:L213-L279`).
7. Out-of-order white 3/white 2: reject direct white-4 Prompt behavior, then apply
   rank-3 cleanup Self-Prompt before the later clue
   (`docs/h-group/prompt.md:L282-L348`).

## 7. Cross-family priority and state summary

The assigned documents imply this semantic order, without specifying an
implementation order:

1. Apply literal game legality and complete clue touch geometry.
2. Use pre-clue touched/chop state to select exactly one focus.
3. Apply grounded identity constraints visible to the selected observer.
4. For the focus, retain every supported Play and/or Save reason; non-chop
   removes Save, while chop may retain both.
5. Use existing clued cards and stack prerequisites to form delayed connections,
   including Prompt/Self-Prompt, without converting non-focused touches into
   direct Play commands.
6. Reduce an active Prompt candidate set to one deterministic `Current` card and
   an ordered `Waiting` suffix.
7. After every public action, update grounded domains, reason-labelled notes,
   connection status, and candidate position while preserving observer
   information boundaries.

This ordering is a concordance of the explicit focus, clue-interpretation,
grounding, and Prompt rules
(`docs/h-group/single-card-focus.md:L15-L22`,
`docs/h-group/clue-interpretation.md:L9-L20`,
`docs/h-group/figure-layout.md:L307-L358`,
`docs/h-group/prompt.md:L109-L119`). It must not be read as resolving convention
priority that the assigned pages do not define.

## 8. Required observable invariants

1. **Observer legality:** hidden own-card identities never enter that owner’s
   semantic evidence.
2. **Literal immutability:** action, clue value, recipient, and complete touched
   set remain independent of convention interpretation.
3. **Physical feasibility:** exact deck copies, public reveals, stack order, and
   negative clue facts constrain every positive identity.
4. **One focus:** every clue has one deterministic focus selected from pre-clue
   touched/chop state.
5. **No focus leakage:** non-focused touches do not inherit the direct play/save
   command.
6. **Meaning coexistence:** supported Play and Save reasons may coexist; reason
   provenance is not reducible to a flat identity union.
7. **Current-not-historical notes:** every boundary reflects all later public
   narrowing while keeping literal clue information on surviving cards.
8. **Connection correlation:** connector identities and delayed target identities
   remain correlated.
9. **Prompt order:** exactly one candidate is current; candidates advance
   left-to-right and stop at the promised identity.
10. **Prompt safety:** every non-connector prefix card is guaranteed to play.
11. **Save suppression:** a retained Save interpretation does not create the
    would-be Prompt action in the documented Critical Save case.
12. **Card continuity:** clue meaning and obligations follow a physical card as
    removals shift its slot.

## 9. Unresolved wording, omissions, and apparent tensions

These are recorded without choosing an interpretation.

1. **Five-player figure name missing.** Hanabi explicitly supports five players,
   but the figure conventions name only Players 0–3
   (`docs/h-group/overview.md:L5-L5`,
   `docs/h-group/figure-layout.md:L12-L17`).
2. **Chop is used but not defined in this source subset.** Focus case 3 requires
   knowing which card “was on chop,” and Question 4 resolves Slot 2 as the card
   “closer to chop,” but these pages do not define how current chop is computed
   when older cards are already clued
   (`docs/h-group/single-card-focus.md:L19-L22`,
   `docs/h-group/single-card-focus.md:L250-L284`).
3. **Subtype lattice is informal.** The top-level rule permits only Play or Save,
   while figure vocabulary separately names Delayed Play, Prompt, Tempo, and
   multiple Save types. The natural reading is refinement, but no formal mapping
   or reduction order is provided for every label
   (`docs/h-group/play-clues.md:L3-L8`,
   `docs/h-group/figure-layout.md:L124-L142`).
4. **Play versus Delayed Play labels vary.** Prompt prose calls the red-4 clue a
   Play Clue while its note says Delayed Play; the source does not state the exact
   boundary between the umbrella Play label, `Clue Type: Play`, and `Delayed
   Play` (`docs/h-group/prompt.md:L5-L10`,
   `docs/h-group/prompt.md:L28-L31`).
5. **Self-Prompt reason label varies.** `Self-Prompt` is listed as a possible note
   reason, but Self-Prompt examples label the connector `Prompt`; the assigned
   pages do not say whether this distinction is observable or display-only
   (`docs/h-group/figure-layout.md:L268-L280`,
   `docs/h-group/prompt.md:L85-L89`).
6. **Question 3 representation is mixed.** The prose calls rank 3 a Self-Prompt
   and an exceptional Tempo clue, while the answer figure marks focused white 3
   as `Clue Type: Play` / `Play: {w3}` and marks white 2 as Prompt. The semantic
   nesting and exact classification label are not explicitly reconciled
   (`docs/h-group/prompt.md:L315-L323`,
   `docs/h-group/prompt.md:L342-L348`).
7. **Dual clue wording can be misread.** The blue example first retains Delayed
   Play `{b3}` and Critical Save `{b4}`, then says the clue “does not” become a
   Play Clue from filling in the side 2 and is “first and foremost” a potential
   Save. The text clearly rejects the side effect as the reason for Play, but does
   not formalize how that wording coexists with the retained Delayed Play branch
   (`docs/h-group/clue-interpretation.md:L277-L289`).
8. **Qualifying Prompt candidate is not fully formalized.** Examples use cards
   clued by compatible color or rank, but the pages do not exhaustively define
   candidate eligibility, multiple possible owners, negative-information
   pruning, or how several simultaneous connections interact
   (`docs/h-group/prompt.md:L5-L10`,
   `docs/h-group/prompt.md:L38-L42`,
   `docs/h-group/prompt.md:L109-L119`).
9. **Failed promise behavior is omitted.** The giver is responsible for making
   preceding candidates successful, but the semantic state transition after an
   actual failed candidate/misplay is not defined here
   (`docs/h-group/prompt.md:L109-L109`).
10. **Connection completion details are implicit.** Examples show the target
    narrowing and becoming playable after the connector, but the pages do not
    formally define multi-rank connection objects, cancellation, duplication,
    or interaction with later re-clues
    (`docs/h-group/prompt.md:L69-L105`,
    `docs/h-group/prompt.md:L109-L119`).
11. **Teaching truth is not observer evidence.** Figures may mix hidden and
    revealed identities and add explanatory labels. Any oracle built from them
    must distinguish expected inference from author-supplied physical truth
    (`docs/h-group/figure-layout.md:L68-L70`,
    `docs/h-group/figure-layout.md:L519-L525`).
12. **Final-round timing is prose-level.** “Each player plays one more time,
    including the player who picked up the last card” is clear at the game-rule
    level, but this subset provides no boundary/index convention for representing
    those turns (`docs/h-group/overview.md:L75-L83`).

