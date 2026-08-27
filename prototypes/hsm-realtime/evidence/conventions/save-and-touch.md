# Save, Touch, and Chop: Normative Semantic Extraction

## Scope and method

This artifact extracts only the normative semantics in the six assigned H-Group
documents, with root CONTEXT.md used to make the repository-wide observer and HSM
vocabulary explicit. It does not inspect or endorse an algorithm. Statements marked
**SOURCE FACT** are stated by the sources; **INFERENCE** is a necessary consequence
of examples but is not stated as a general rule; **SOURCE GAP** records an ambiguity,
discrepancy, or missing definition that a replacement must not silently resolve.

Assigned sources, all read in full:

- docs/h-group/good-touch-principle.md
- docs/h-group/save-principle.md
- docs/h-group/2-save.md
- docs/h-group/5-save.md
- docs/h-group/critical-save.md
- docs/h-group/chop.md

Line citations are repository-relative and inclusive.

## Cross-cutting semantic boundary

- **SOURCE FACT — observer boundary.** Semantic rules consume an observer-specific
  replay projection. Still-hidden physical identities remain symbolic. Evidence may
  include remembered visible identities and later public reveals, but not actual
  still-hidden identities, physical-truth overlays, convention assumptions, or
  assumed compliance (CONTEXT.md:219-225).
- **SOURCE FACT — selected-action boundary.** Training and selected-rollout HSM
  classify an already authority-legal selected action; convention follow/violation
  must therefore not be conflated with authority action legality
  (CONTEXT.md:227-229).
- **SOURCE FACT — correlated uncertainty.** HSM card beliefs are exact candidate
  masks with cross-card uncertainty and no independent probability claim
  (CONTEXT.md:299-301). The notes in the examples are semantic alternatives, not
  probabilities.
- **SOURCE FACT — time of evaluation.** Good Touch examines newly touched cards
  (CONTEXT.md:323-325), and Save Principle examines the recipient's meaningful
  pre-clue chop (CONTEXT.md:327-329). The pre-clue snapshot matters because the clue
  itself changes which cards are clued.
- **SOURCE FACT — Early Game.** The repository glossary defines Early Game as the
  period before any current non-Trash chop card has been discarded; a known-Trash
  discard neither violates nor ends it (CONTEXT.md:319-321). This supplies a needed
  term used but not defined in the assigned 2 Save document.

## Semantic feature matrix

| Family | Exact required meaning | Principal prerequisites | Required retained facts | Ambiguity and reduction | Primary anchors |
|---|---|---|---|---|---|
| Chop | Rightmost unclued card; the predictable default discard | At least one unclued card | Ordered live hand and literal clued flags | A known-trash clued card is discarded before, but never becomes, chop; all-clued hand has no chop | docs/h-group/chop.md:3-13,158-160 |
| Good Touch focus | Newly touched focus needs a valid, non-redundant supported Play or Save meaning | New touch and focused status | Pre/post touch state and supported meanings | Save Principle never excuses focus Bad Touch | docs/h-group/good-touch-principle.md:3-7; CONTEXT.md:323-329 |
| Good Touch side | Each newly touched non-focus needs supported future-play meaning or must be known Trash | New side touch | Observer knowledge, stacks, copies, existing clues, future-play support | Urgent Save may coexist with side Bad Touch, but classifier still records the Good-Touch violation | docs/h-group/good-touch-principle.md:3-7; docs/h-group/save-principle.md:11-20 |
| Save Principle | Newly protect an urgent meaningful pre-clue chop using a supported direct/connected Play or supported Save | Authority-valid clue; focus newly touches pre-clue chop; focus not literally clued/obligated/known Trash; no earlier known-Trash discard; supported meaning | Pre-clue chop, clue history, known Trash, Prompt/Finesse obligations, candidate meanings | Save follow evidence and Good-Touch violation can coexist; violation wins final classification | docs/h-group/save-principle.md:3-20 |
| 5 Save | Save a chop 5 with rank 5 | Focus is chop and is a 5 candidate needing protection | Chop, rank clue, clued state, 5 candidates | Non-chop rank-5 focus is Play, not Save; color cannot substitute, including when 5 is critical | docs/h-group/5-save.md:3-13; docs/h-group/critical-save.md:143-153 |
| 2 Save | Save a unique 2 on chop with rank 2 | Focus is chop; rank-2 clue; same identity not safely visible elsewhere | Visible identities, current chops, Early Game, clue/card-note state | Play and Save alternatives coexist; visible duplicate forbids save except double-chop case | docs/h-group/2-save.md:3-15,35-71 |
| Critical Save | Save a chop card treated as the final non-discarded copy of its suit/rank; non-5 may use color or rank | Focus is chop; matching discarded copies establish criticality; correct form for 2/5 special cases | Discard multiset, stacks, visible cards, copy counts, chop | Play/Critical meanings coexist and receiver holds; a 5 remains rank-5-only; final-copy 2 may use ordinary Critical Save | docs/h-group/critical-save.md:3-19,237-246,308-314 |
| Trash before chop | Discard a clued card known useless before default chop | A clued known-trash card exists | Observer-relative known-trash state | The trash card is not redefined as chop | docs/h-group/chop.md:9-13 |

## Rule dossier: Chop and trash-before-chop

### Exact rule and prerequisites

- **SOURCE FACT.** Chop is the rightmost unclued card, equivalently the next
  unclued card the player would discard if there were nothing else to do. A player
  who needs to discard normally discards chop
  (docs/h-group/chop.md:3-7).
- **SOURCE FACT.** Literal clues move chop leftward over clued slots; the examples
  show Slot 1 as chop when Slot 0 is clued and Slot 3 as chop when Slots 2 through 0
  are clued (docs/h-group/chop.md:37-57).
- **SOURCE FACT.** If every card is clued, there is no chop and the player is not
  allowed by the convention guide to discard (docs/h-group/chop.md:143-169).
- **SOURCE FACT.** A clued card known useless is discarded before chop, but it does
  not become chop; chop remains the rightmost unclued card
  (docs/h-group/chop.md:9-13).

### Player-visible information boundary

The actor can use literal clue status and their own canonical hand ordering without
knowing their hidden identities. Whether a clued card is *known* Trash must be
decided from observer-legal evidence, not its hidden physical identity
(CONTEXT.md:219-225). The assigned chop document does not define how that knowledge
was acquired.

### Persistent state

- Ordered live card/slot identity across draws and shifts.
- Literal ever/current-clued status per live card.
- Observer-relative known-Trash belief for trash-before-chop.
- Pre-action chop, because Save rules refer to pre-clue chop.

These are semantic requirements, not a prescribed storage layout.

### Ambiguity, interactions, priority, and exceptions

- Trash-before-chop has priority over default chop discard
  (docs/h-group/chop.md:9-13).
- Clued cards are excluded from chop even if not playable and even if another
  clued card lies farther right (docs/h-group/chop.md:37-57).
- There is no authorized default-discard exception for an all-clued hand in the
  assigned document (docs/h-group/chop.md:158-160).
- Save families depend on this exact pre-clue chop, and may not save a non-chop
  focus (docs/h-group/2-save.md:3-4; docs/h-group/5-save.md:5-6;
  docs/h-group/critical-save.md:7-8).

### Correctness invariants

1. Chop(card) implies the card is live and literally unclued.
2. At most one chop exists per hand.
3. If an unclued card exists, chop is the rightmost such card; if none exists, chop
   is absent.
4. Selecting a known-trash clued discard does not change which card was chop before
   the action.
5. A Save decision uses the chop before applying the candidate clue.

### Representative test scenarios

- All cards unclued: Slot 0 is chop (docs/h-group/chop.md:59-85).
- Several rightmost cards clued: first unclued card to their left is chop
  (docs/h-group/chop.md:87-113).
- Interleaved clue statuses: rightmost unclued, not rightmost card overall, is chop
  (docs/h-group/chop.md:115-141).
- Every card clued: no chop and no convention-authorized discard
  (docs/h-group/chop.md:143-169).
- Construct a clued known-trash card plus an unclued chop: expected discard target
  is the trash card while the chop calculation is unchanged
  (docs/h-group/chop.md:9-13).

## Rule dossier: Good Touch Principle

### Exact rules and prerequisites

- **SOURCE FACT — focus.** For HSM classification, focus Bad Touch and side Bad
  Touch are distinct. The focused card itself must have a valid, non-redundant Play
  or Save meaning (docs/h-group/good-touch-principle.md:3-7).
- **SOURCE FACT — side.** A newly touched side card must have a supported
  future-play explanation or be known Trash
  (docs/h-group/good-touch-principle.md:3-7; CONTEXT.md:323-325).
- **SOURCE FACT — traditional summary.** The guide summarizes GTP as touching only
  cards that will eventually be played and calls it Bad Touch to touch a card
  already played or duplicated by an already-clued copy elsewhere
  (docs/h-group/good-touch-principle.md:9-11).
- **SOURCE FACT — Trash.** Trash is a card property. The document calls a card
  Trash when it can never play or when enough copies are already clued, and notes
  that a card can rarely be both playable and Trash
  (docs/h-group/good-touch-principle.md:13-18). The exact copy wording is flagged
  below.
- **SOURCE FACT — information gain.** Supported Good Touch can narrow a clued
  card's candidates: when all other useful white identities are eliminated, an
  unknown clued white is inferred to be white 5
  (docs/h-group/good-touch-principle.md:67-90). A side card of a yellow clue is
  narrowed to future yellow 4 or yellow 5
  (docs/h-group/good-touch-principle.md:93-115).

### Player-visible information boundary

The clue giver can see other players' physical cards; the recipient cannot see the
focused physical identity and keeps all supported meanings. Public stacks, discards,
literal clue/touch geometry, visible other hands, and remembered visible copies may
support Good Touch. The recipient's still-hidden identity cannot
(CONTEXT.md:219-225). The examples explicitly reason from public stacks and visible
cards (docs/h-group/good-touch-principle.md:67-71,214-221).

### Persistent state

- Which stable card was newly touched versus previously clued.
- Focus versus side status for the clue.
- Public stack/discard state and exact remaining copy constraints.
- Observer-relative candidate identities, known Trash, and surviving Play/Save or
  future-play justifications.
- Existing clues in every visible hand, because a previously protected duplicate
  changes Good Touch.

### Ambiguity, interactions, priority, and authorized exceptions

- A single clue may support peer Play and 2 Save meanings; the focused note must
  retain both rather than choose one prematurely
  (docs/h-group/good-touch-principle.md:212-246).
- A player whose own saved 2 might duplicate a visible yellow 2 must not assume it
  is their responsibility to clue that visible copy; the example chooses discard
  because either clue could waste a clue under GTP
  (docs/h-group/good-touch-principle.md:248-310).
- When both available clue attributes duplicate the target identity, the guide
  waits for one duplicate to be discarded rather than permit Bad Touch
  (docs/h-group/good-touch-principle.md:312-374).
- Save Principle can justify urgent protection despite side Bad Touch, but never
  focus Bad Touch (docs/h-group/good-touch-principle.md:3-7). For HSM reduction,
  this does not erase the side violation; see the Save Principle dossier.
- Known-Trash side touches are explicitly permitted by the repository definition
  (CONTEXT.md:323-325), although the traditional prose says the group intentionally
  avoids touching Trash (docs/h-group/good-touch-principle.md:13-17).

### Correctness invariants

1. Focus and every newly touched side card are checked independently.
2. Focus follows GTP only with a supported, valid, non-redundant Play or Save
   explanation.
3. Each new side touch follows GTP only with supported future-play meaning or known
   Trash.
4. Existing clue coverage and deck-copy multiplicity constrain whether another
   touch is duplicative.
5. A hidden identity cannot establish its own Good Touch justification.
6. A Save explanation may excuse urgency strategically but cannot transform focus
   Bad Touch into follow evidence.

### Representative test scenarios

- Rank clue touches playable focus plus useful future side card: both pass
  (docs/h-group/good-touch-principle.md:148-178).
- Color clue touches playable focus plus two duplicate copies: side Bad Touch
  (docs/h-group/good-touch-principle.md:20-65).
- Rank-2 focus has simultaneous Play and 2 Save candidate sets; preserve both
  (docs/h-group/good-touch-principle.md:180-246).
- Candidate clue may duplicate the actor's own unresolved 2: do not treat the
  physical unseen identity as available evidence (docs/h-group/good-touch-principle.md:248-310).
- Both color and rank duplicate two copies of focus identity: neither clue follows
  GTP (docs/h-group/good-touch-principle.md:312-374).
- Adversarial: urgent valid chop Save plus bad side touch should produce Save follow
  evidence and Good-Touch violation; urgent Save plus bad focus should not receive
  the exception (docs/h-group/save-principle.md:3-20).

## Rule dossier: Save Principle

### Exact rule and prerequisites

For HSM action classification, all of the following are required:

1. The clue newly protects an urgent discard target.
2. The focus newly touches the recipient's pre-clue chop.
3. The focus was not already literally clued.
4. The focus was not already gotten through a surviving Prompt or Finesse
   obligation.
5. Neither the focus nor an earlier discard option is known Trash.
6. The focus has a supported direct, Prompt-connected, or Finesse-connected Play
   meaning, or a supported 5 Save, 2 Save, or Critical Save meaning.

These conditions are stated together at docs/h-group/save-principle.md:3-9. The
glossary additionally calls the clue authority-valid and the target a meaningful
pre-clue chop (CONTEXT.md:327-329).

The traditional guide's protected list is all 5s, unique 2s, critical cards, and
unique playable cards (docs/h-group/save-principle.md:22-29). The no-history design
must still check the same conditions on Turn 0; none depends on historical replay
being nonempty.

### Player-visible information boundary

Urgency, known Trash, candidate Play/Save meanings, and visible uniqueness are
observer-relative. The acting observer may use visible teammates' identities and
public discard/stack facts, but not their own hidden physical identities or assumed
convention compliance (CONTEXT.md:219-225). A finessed card is treated as having an
invisible clue for this decision, even while physically unclued
(docs/h-group/save-principle.md:11-12).

### Persistent state

- The exact recipient pre-clue chop and whether the focus is newly touched.
- Literal clue history for the focus.
- Surviving Prompt and Finesse obligations, including their support/retraction.
- Observer-relative known-Trash state for the focus and any earlier discard option.
- Supported direct and connected Play meanings and supported Save family meanings.
- Enough public/remembered evidence to decide visible uniqueness and criticality.

### Ambiguity, interactions, priority, and authorized exceptions

- **Classifier reduction.** Save Principle follow evidence and Good-Touch side
  violation are reported independently. The Save does not erase the Good-Touch
  violation, and the HSM violation-wins hierarchy makes the final action violating
  (docs/h-group/save-principle.md:11-20).
- **Strategic priority.** Traditional prose calls Save Principle the most important
  principle and says players may break other rules to prevent an important discard
  (docs/h-group/save-principle.md:22-40). The same file explicitly limits this
  language for compiler output to simultaneous Save follow and separate Good-Touch
  violation (docs/h-group/save-principle.md:17-20).
- **Focus is never excused.** Save may address unavoidable side Bad Touch, never
  focus Bad Touch, already clued/obligated focus, non-chop focus, or known-Trash
  focus (docs/h-group/good-touch-principle.md:3-7; CONTEXT.md:327-329).
- **Play may wait for Save.** A player holding a playable clue must save the next
  player's critical chop before playing while that player may still discard
  (docs/h-group/save-principle.md:97-159).
- **Form restrictions survive priority.** A unique 2 still uses rank 2 and a 5
  still uses rank 5; urgency does not authorize a misleading color clue
  (docs/h-group/save-principle.md:193-217;
  docs/h-group/critical-save.md:143-153).
- **Known Trash can remove urgency.** The glossary requires no known-Trash discard
  option (CONTEXT.md:327-329), and the 5 Save example prefers saving now so the next
  player can discard known Trash rather than the actor discarding unknown
  (docs/h-group/5-save.md:133-165).

### Correctness invariants

1. Save Principle is false if the focus is not the meaningful pre-clue chop.
2. It is false if the focus is already literally clued or has a surviving Prompt or
   Finesse obligation.
3. It is false if focus or qualifying earlier discard alternative is known Trash.
4. It requires at least one supported direct/connected Play or named Save meaning.
5. Finesse obligation and literal clue are distinct facts but both block redundant
   saving.
6. Save follow does not clear a separately established Good-Touch violation.

### Representative test scenarios

- Critical chop plus unavoidable bad side cards: Save follows, Good Touch violates,
  final classification violates (docs/h-group/save-principle.md:31-95 together
  with classifier clarification at lines 11-20).
- Playable action in hand but next player may discard final green 4: save first
  (docs/h-group/save-principle.md:97-159).
- Unique yellow 2 needs rank-2 Save even though it duplicates a played red 2; retain
  Good-Touch violation separately (docs/h-group/save-principle.md:161-225).
- Negative variants: same focus already clued; same focus under Prompt; same focus
  under Finesse; non-chop focus; known-Trash focus; earlier known-Trash discard.
  Each is directly ruled out by docs/h-group/save-principle.md:3-12.
- Positive connected variants: supported direct Play, Prompt-connected Play,
  Finesse-connected Play, and each of 5/2/Critical Save should independently satisfy
  the supported-meaning prerequisite (docs/h-group/save-principle.md:3-9).

## Rule dossier: 5 Save

### Exact rule and prerequisites

- Only Play and Save meanings are permitted in this guide; Save focuses can only be
  on chop, so a non-chop focus must be Play
  (docs/h-group/5-save.md:3-6).
- Every rank 5 has one physical copy and must be protected. A 5 Save is specifically
  a rank-5 clue focused on chop (docs/h-group/5-save.md:7-13).
- The receiver of an otherwise unconstrained rank-5 chop clue keeps all five color
  identities as 5 Save candidates (docs/h-group/5-save.md:15-31).

### Player-visible information boundary and persistent state

The clue giver sees the physical 5; the receiver sees only a rank-5 touch and the
pre-clue chop relation. Preserve stable card, hand order, literal clue state, rank
touch, focus, and candidate identity set. A re-clued side 5 may also be touched by a
rank-5 clue while the new chop focus receives the Save meaning
(docs/h-group/5-save.md:147-166).

### Ambiguity, interactions, priority, and exceptions

- A non-chop 5 cannot receive a Save even though it is unique; the player waits
  until it reaches chop (docs/h-group/5-save.md:33-102).
- A 5 is also critical, but the rank-5 form has priority over generic Critical Save;
  a color clue may not save it (docs/h-group/critical-save.md:3-10,143-153).
- If a chop 2 is duplicate Trash and non-chop 5s exist, they do not create an early
  Save; a different player's chop 5 can be saved instead
  (docs/h-group/5-save.md:104-145).
- The assigned document states no exception to rank-5 form or chop focus.

### Correctness invariants

1. 5 Save implies rank clue equals 5.
2. 5 Save implies focus was recipient's pre-clue chop.
3. A non-chop 5 candidate cannot justify 5 Save.
4. Generic Critical Save must not bypass the rank-5 rule.

### Representative test scenarios

- Fresh rank-5 clue on chop: note contains all five 5 identities
  (docs/h-group/5-save.md:10-31).
- Visible 5s not on chop: no 5 Save is available
  (docs/h-group/5-save.md:33-102).
- Recipient has already-clued right slots, making an older un-clued 5 the chop;
  rank 5 focuses it while re-touching an already saved 5
  (docs/h-group/5-save.md:104-166).
- Attempt color Critical Save on a chop 5: reject as 5 Save; rank 5 is required
  (docs/h-group/critical-save.md:143-177).

## Rule dossier: 2 Save

### Exact rule and prerequisites

- A unique 2 is protected using a rank-2 clue; this is a 2 Save. Save focuses occur
  only on chop (docs/h-group/2-save.md:3-10).
- If a rank-2 chop clue can be either Play or 2 Save, the receiver must retain both
  sets of possibilities and hold the card until resolved
  (docs/h-group/2-save.md:9-15).
- A 2 Save is a last resort: it is forbidden when the same physical identity is
  visible in another hand because the other copy can be saved later
  (docs/h-group/2-save.md:35-42).
- Double chop is the explicit exception: if both copies are simultaneously on two
  players' chops, either may be 2 Saved. During Early Game, one must be saved before
  a non-Trash chop discard initiates Mid-Game
  (docs/h-group/2-save.md:67-71; CONTEXT.md:319-321).

### Player-visible information boundary

Visible-copy disqualification is evaluated from the clue giver's/selected
observer's legal view. A receiver keeps all rank-2 identities supported by stacks,
visible cards, prior notes, and connected Play meanings. They may not select the
actual hidden identity. Question 2 explicitly unions direct Play, Delayed Play, and
2 Save candidates (docs/h-group/2-save.md:170-179).

### Persistent state

- Pre-clue chop for every player, not just the recipient, for double chop.
- Visible identities and remembered evidence sufficient to locate the other copy.
- Early Game status and whether the triggering discard was known Trash.
- Public stacks/discards and exact two-copy accounting.
- Literal rank-2 clue plus all surviving Play, Delayed Play, and Save candidate
  reasons until resolved.

### Ambiguity, interactions, priority, and authorized exceptions

- Non-chop focus cannot be Save; a rank-2 non-chop clue is Play, possibly with a
  Delayed Play connection (docs/h-group/2-save.md:73-134).
- Chop focus can simultaneously be direct Play, Delayed Play, and 2 Save; the
  receiver behaves conservatively as saved until more information resolves it
  (docs/h-group/2-save.md:136-204).
- Visible duplicate normally prevents 2 Save even when the target is chop; double
  chop is the sole stated exception (docs/h-group/2-save.md:35-71,206-266).
- Normal 2 protection requires rank 2, but after one copy is discarded the last
  copy is critical and may use color or rank Critical Save like a 3 or 4
  (docs/h-group/critical-save.md:308-314).
- Save Principle may require rank 2 even when the clue produces a Good-Touch side
  violation (docs/h-group/save-principle.md:193-217).

### Correctness invariants

1. 2 Save implies rank clue equals 2 and focus was pre-clue chop.
2. A safely visible same-identity copy disables 2 Save unless both copies occupy
   chops simultaneously.
3. In Early Game double-chop state, at least one copy must be protected before the
   first non-Trash chop discard.
4. Supported Play and Save meanings are not one-hot by default; both remain live.
5. A final-copy 2 is routed through Critical Save semantics, not constrained to
   ordinary 2 Save form.

### Representative test scenarios

- Fresh rank-2 chop clue: all five color 2s are possible 2 Saves
  (docs/h-group/2-save.md:12-33).
- Same red 2 visible elsewhere off chop: 2 Save violates the visible-copy rule
  (docs/h-group/2-save.md:35-65).
- Same identity on two chops: either save allowed; in Early Game, require one before
  non-Trash chop discard (docs/h-group/2-save.md:67-71).
- Rank-2 clue focuses Slot 1 while Slot 0 is unclued: Play/Delayed Play only, never
  Save (docs/h-group/2-save.md:73-134).
- Rank-2 chop clue with pre-existing unknown Play-1: preserve direct Play, connected
  Delayed Play, and 2 Save domains (docs/h-group/2-save.md:136-204).
- Both proposed 2 Saves have their twins visible off chop: discard rather than save
  (docs/h-group/2-save.md:206-266).
- One copy already discarded: color clue can be Critical Save for remaining 2
  (docs/h-group/critical-save.md:274-340).

## Rule dossier: Critical Save

### Exact rule and prerequisites

- Critical means the final remaining copy of a suit/rank identity has not already
  been discarded; examples distinguish another copy still in deck from another copy
  already discarded. Every 5 is intrinsically single-copy and therefore critical
  (docs/h-group/critical-save.md:3-6).
- A Critical Save protects a critical chop. For non-5 identities, either matching
  color or matching rank is permitted
  (docs/h-group/critical-save.md:7-13).
- If the clue can mean Play or Critical Save, both candidate sets are retained and
  the receiver holds the card until resolved
  (docs/h-group/critical-save.md:11-19).

### Player-visible information boundary

Criticality is reasoned from public discards and exact visible copy accounting, not
from the receiver's hidden identity. A receiver can exclude an identity if the only
other un-discarded copy is visibly in another hand, as the yellow-3 example does
(docs/h-group/critical-save.md:237-246). Stacks and known connected Plays also
generate Play alternatives (docs/h-group/critical-save.md:74-81).

### Persistent state

- Exact discard multiset, stack progress, and deck-copy cardinalities.
- Visible/remembered locations of other copies within observer-legal evidence.
- Pre-clue chop, literal clue attribute, focus, and already-clued status.
- Surviving direct and connected Play candidates plus Critical Save candidates.
- Special-form status for 2s and 5s.

### Ambiguity, interactions, priority, and authorized exceptions

- Play and Critical Save coexist on chop; receiver treats it as Save until resolved
  (docs/h-group/critical-save.md:11-19,74-81).
- A 5 cannot be rescued using generic color/rank freedom: it must use rank-5 5 Save
  (docs/h-group/critical-save.md:143-153).
- A normal unique 2 uses 2 Save, but once its twin is discarded, the last copy may
  be Critical Saved by color or rank
  (docs/h-group/critical-save.md:237-246,308-314).
- Sequential critical cards can require sequential clues; a single color clue that
  also touches a 5 is forbidden because the 5 form has priority
  (docs/h-group/critical-save.md:109-201).
- A matching discard is insufficient if another live copy is visibly elsewhere;
  exact copy accounting removes that Critical candidate
  (docs/h-group/critical-save.md:237-246).

### Correctness invariants

1. Critical Save implies focus was pre-clue chop.
2. Candidate criticality follows exact physical copy counts under observer-legal
   evidence; a visible surviving twin disproves final-copy status in that world.
3. Non-5 critical candidates accept matching rank or color.
4. A 5 candidate accepts only rank-5 5 Save.
5. A final-copy 2 may use ordinary Critical Save rather than normal 2 Save.
6. Play and Save candidate meanings remain jointly represented until evidence
   resolves them.

### Representative test scenarios

- One blue 4 discarded and clue blue focuses chop: union Play blue 2 and Critical
  blue 4 (docs/h-group/critical-save.md:14-38).
- Rank 3 focuses chop with yellow-3 direct Play, red-3 Delayed Play, and green-3
  Critical Save candidates (docs/h-group/critical-save.md:40-107).
- Two consecutive critical white cards including white 5: first rank-5 Save, then
  color Critical Save (docs/h-group/critical-save.md:109-201).
- Yellow clue with discarded yellow 3 and 4 but visible other yellow 3: exclude 3,
  retain Critical yellow 4; exclude normal 2 and 5 special forms
  (docs/h-group/critical-save.md:203-272).
- Red clue with one red 2 discarded: union Play red 1 and Critical red 2
  (docs/h-group/critical-save.md:274-340).

## Cross-rule priority and reduction table

| Situation | Required treatment | Evidence |
|---|---|---|
| Known-trash clued discard versus ordinary chop | Discard known Trash first; chop identity remains unchanged | docs/h-group/chop.md:9-13 |
| Save focus versus non-chop | Non-chop cannot be Save; interpret supported clue as Play or reject Save meaning | docs/h-group/2-save.md:3-4; docs/h-group/5-save.md:5-6; docs/h-group/critical-save.md:7-8 |
| Play and Save both supported on chop | Retain both; receiver holds card until resolved | docs/h-group/2-save.md:9-15; docs/h-group/critical-save.md:11-19 |
| Normal 5 versus generic critical form | Rank-5 5 Save is mandatory | docs/h-group/5-save.md:7-13; docs/h-group/critical-save.md:143-153 |
| Normal unique 2 versus generic critical form | Rank-2 2 Save, unless twin already discarded makes final copy Critical | docs/h-group/2-save.md:5-10; docs/h-group/critical-save.md:308-314 |
| Visible duplicate 2 | No 2 Save unless both copies are simultaneously on chop | docs/h-group/2-save.md:35-71 |
| Early Game double-chop 2 | Protect either copy before first non-Trash chop discard | docs/h-group/2-save.md:67-71; CONTEXT.md:319-321 |
| Urgent valid Save plus side Bad Touch | Preserve both Save follow and Good-Touch violation; final violation wins | docs/h-group/save-principle.md:11-20 |
| Urgent Save plus focus Bad Touch | No Save-Principle exception for focus Bad Touch | docs/h-group/good-touch-principle.md:3-7; CONTEXT.md:327-329 |
| Play now versus next player's urgent critical chop | Save first while discard remains possible | docs/h-group/save-principle.md:97-159 |

## Minimum semantic state implied by these rules

This is a contract inventory, not an implementation proposal.

1. **Stable live cards and ordered hands:** enough to calculate rightmost unclued and
   preserve which card was focus/chop across hand shifts.
2. **Literal clue/touch facts:** clue attribute, all touched cards, newly touched
   mask, focus, and per-card existing clue state.
3. **Pre-action snapshots:** at least pre-clue chops and known-trash discard options.
4. **Public physical ledger:** stacks, exact discard multiplicity, dealt/visible
   identities, and deck-copy capacities.
5. **Observer knowledge:** candidate identities and remembered visible evidence,
   never actual still-hidden identities (CONTEXT.md:219-225).
6. **Meaning alternatives:** simultaneous direct Play, Delayed/connected Play,
   Good Touch, 2 Save, 5 Save, and Critical Save justifications.
7. **Obligations:** surviving Prompt/Finesse state sufficient to treat an obligated
   focus as already gotten (docs/h-group/save-principle.md:3-12).
8. **Temporal phase:** Early Game under the repository definition
   (CONTEXT.md:319-321).
9. **Known Trash:** observer-relative and justification-backed, including the rare
   playable-but-Trash case (docs/h-group/good-touch-principle.md:13-18).

## Discrepancies and underspecification ledger

### D1 — “override” is overloaded

- good-touch-principle.md says Save Principle can “override” unavoidable side Bad
  Touch (lines 3-7), and the glossary similarly says it may override side Bad Touch
  (CONTEXT.md:327-329).
- save-principle.md says the HSM reports Save and Good Touch independently, the side
  violation remains, and violation wins final classification (lines 11-20).
- **Required handling:** for HSM observable classification, use the explicit
  independent-evidence/violation-wins statement. Preserve “override” only as
  traditional strategic permission, not violation erasure. This is source-provided
  reconciliation, not a new semantic choice.

### D2 — blanket strategic permission is wider than compiler semantics

save-principle.md:22-40 says players may break any other principle to protect the
listed cards, while lines 3-20 enumerate strict HSM eligibility and explicitly keep
Good-Touch violations. The assigned sources also forbid wrong-form 2 and 5 saves
(docs/h-group/save-principle.md:193-200;
docs/h-group/critical-save.md:143-153). The blanket phrase cannot be compiled as an
unbounded exception.

### D3 — Trash copy wording does not fully align with examples

good-touch-principle.md:15-18 says a card is Trash if “two or more copies” are
currently clued, while lines 9-11 call touching a duplicate Bad Touch when a copy is
already clued elsewhere. In 5-save.md:133-138, Bob's unclued yellow 2 is called Trash
because Cathy's other copy is clued—only one other clued copy is described. The
intended exact threshold/formula over total multiplicity and protected copies is not
stated consistently in these six files. A candidate must defer to the wider
normative corpus/existing semantic contract rather than guess.

### D4 — criticality omits a formal stack/completion clause

critical-save.md:3-9 defines critical via final non-discarded copy and motivates it
by loss of maximum score, but does not explicitly say how already-played identities
or unreachable cards after a lost prerequisite affect the predicate. Good Touch's
Trash definition says a card that can never play is Trash
(good-touch-principle.md:13-18). The exact precedence between completed/unreachable
Trash and literal “final not discarded” wording is not formalized here.

### D5 — “unique playable” urgency is not formalized in HSM preamble

save-principle.md:22-29 lists unique playable cards, while its HSM-specific preamble
at lines 3-9 requires a supported direct/connected Play meaning but does not define
the uniqueness test. Whether uniqueness is physical, visible, observer-provable, or
world-relative must be sourced elsewhere; these files are insufficient.

### D6 — scope of “earlier discard option” is undefined here

save-principle.md:3-9 excludes a Save when an earlier discard option is known Trash;
CONTEXT.md:327-329 phrases this as no known-Trash discard available. The six assigned
documents do not define whether “earlier” is by slot, turn order, or another
priority. Do not invent the ordering.

### D7 — visibility quantifier for the 2 duplicate rule is informal

2-save.md:35-42 says “visible in someone else's hand,” but does not formally name
whose viewpoint or how remembered visibility after a hand changes is treated. The
repo-wide observer contract requires observer-legal evidence
(CONTEXT.md:219-225); exact temporal handling must be sourced from replay semantics.

### D8 — all-clued “not allowed to discard” is convention language

chop.md:158-160 calls discard disallowed, while HSM selected-action classification
receives an already authority-legal action (CONTEXT.md:227-229). The document does
not specify whether this maps to a particular convention violation row or merely no
licensed conventional discard. Do not conflate it with engine legality.

### D9 — educational action choice versus classification

Several solutions say an action is “illegal” or say what a player “should” do, for
example 2-save.md:237-241 and 5-save.md:133-145. They do not specify the exact HSM
Follow/Violation row or hierarchy for every alternative. They are strong semantic
scenarios, but not by themselves a complete reduction table.

### D10 — concrete example identity typo

In Good Touch Question 1, the question gives Bob's Slot 0 as Blue 3
(good-touch-principle.md:133-138), and the solution says it is a Play clue on blue 3
(lines 150-153), but the rendered result labels Slot 0 “Card: Red 3” while retaining
note “Play: {b3}” (lines 165-170). This is internally inconsistent; the prose and
note support Blue 3, but the artifact records the discrepancy rather than silently
editing the normative source.

### D11 — no explicit five-player special case

The assigned examples use mostly three- and four-player hands, but the rules quantify
over players/other hands and provide no five-player semantic exception. Applying the
rules to five players is an **INFERENCE** that all visible-hand and chop quantifiers
range over the additional players; the broader convention corpus must confirm it.

### D12 — persistence and invalidation are semantic obligations, not specified data structures

The documents require notes to retain ambiguity “until” more information arrives
(2-save.md:9-15; critical-save.md:11-19) and Save depends on surviving obligations
(save-principle.md:3-12), but they do not define incremental invalidation, retraction,
or cache keys. Any persistent algorithm must prove these from the full HSM replay and
Source semantics rather than infer them here.

## Adversarial invariant checklist for later candidates

- Evaluate every newly touched card, not only focus.
- Never use a still-hidden physical identity to prove Good Touch, Trash, uniqueness,
  or criticality.
- Snapshot chop before applying the clue.
- Keep literal clue and invisible Finesse/Prompt obligation distinct while treating
  both as “already gotten” for Save Principle.
- Preserve simultaneous Play and Save meanings; do not force one-hot semantics.
- Enforce exact copy cardinality when judging duplicate 2s, Trash, and Critical
  candidates.
- Apply the double-chop exception only when both same-identity copies are on chop;
  apply the Early Game obligation only under its non-Trash-discard definition.
- Do not let generic Critical Save bypass rank-2/rank-5 form rules.
- Do not let urgent protection erase Good-Touch violation in HSM reduction.
- Do not let side urgency excuse focus Bad Touch.
- Represent absence of chop for all-clued hands explicitly.
- Retain ambiguity until its supporting evidence is resolved or retracted; never
  resolve it from physical truth unavailable to the observer.
