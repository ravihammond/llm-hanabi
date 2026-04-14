# Figure Layout

In this h-group guide, there will be figures to visually describe the concepts introduced. This page explains how the figures throughout the H-Group documents are currently written.

## Figure Basics

- All figures are written inside a fenced code block (```).
- Many figures begin by listing the current firework stacks.
- That line is written as `Firework Stacks: ...`.
- If the discard pile matters to the example, then the next line is `Discard pile: ...`.
- Some simple figures omit these lines when they are not needed for the point being made.
- After any board-state lines, each player's hand is listed in order.
- Alice is always Player 0.
- Bob is always Player 1.
- Cathy is always Player 2.
- Donald is always Player 3.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- In a 2-player or 3-player game, a hand has 5 cards.
- In a 4-player or 5-player game, a hand has 4 cards.
- The figures reflect this directly by listing Slots 4 through 0 in a 5-card hand, or Slots 3 through 0 in a 4-card hand.

```
[4 Players]

Alice (Player 0):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Donald (Player 3):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- Cards are drawn and added to the left side of the hand.
- Thus, in a 5-card hand, Slot 4 is the newest card and Slot 0 is the oldest card.
- A single hand may also mix hidden and revealed cards when the example wants to show only part of the true position.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):
  Slot 4: Card: Blue 1, Clued: No, Info: Newest / Leftmost
  Slot 3: Card: Blue 2, Clued: No
  Slot 2: Card: Blue 3, Clued: No
  Slot 1: Card: Blue 4, Clued: No
  Slot 0: Card: Blue 5, Clued: No, Info: Oldest / Rightmost

Bob (Player 1):
  Slot 4: Card: Red 2, Clued: No, Info: Newest / Leftmost
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Red 5, Clued: No
  Slot 0: Card: Red 1, Clued: No, Info: Oldest / Rightmost
```

## Clue Snapshot

- Every card line records whether the card is currently clued.
- Unclued cards are written as `Clued: No`.
- Clued cards are written as `Clued: Yes`.
- If the figure wants to show the explicit clue information on a card, it uses `Clues[...]`.
- This records the clue information that is "on" the card.
- This is explicit information, not the full note interpretation.
- If a card has only received one clue, then only that clue is shown inside `Clues[...]`.
- So, a card with only a rank clue is written like `Clues[Rank: 1]`.
- Likewise, a card with only a color clue is written like `Clues[Color: Blue]`.

```
Alice (Player 0):
  Slot 4: Clued: Yes, Clues[Color: Red, Rank: 4]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: Green]
  Slot 0: Clued: Yes, Clues[Rank: 5]

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Color: Red]
  Slot 3: Clued: Yes, Clues[Rank: 2]
  Slot 2: Clued: Yes, Clues[Color: Blue, Rank: 1]
  Slot 1: Clued: Yes, Clues[Color: White, Rank: 5]
  Slot 0: Clued: No
```

- Cards touched by the current clue are shown with `Clue this turn: ...`.
- This field is used on every card that the clue touched in that moment, not only on the focused card.
- The value records the clue that was just given, such as `Color Red` or `Rank 2`.
- When a clue is shown in the current turn of a figure, the focused card is marked with the bare field `Focus Card`.
- This is placed immediately after the `Clued: Yes` text on the focused card's line.
- If a card that already had a clue on it is touched again, the figures show that with `Clued: Yes (re-clued)`.
- Figures can explicitly state what kind of clue the focused card is receiving by using `Clue Type: ...`.
- Common `Clue Type: ...` values include:
  - `Play`
  - `Delayed Play`
  - `Chop-Focused Play`
  - `Chop-Focused Delayed Play`
  - `5 Save`
  - `2 Save`
  - `Critical Save`
  - `Prompt`
  - `Tempo`
  - `Save or Play`
  - `2 Save or Play`
- `Save or Play` and `2 Save or Play` are used when the figure is preserving both clue interpretations until later information resolves them.
- `Tempo` is used when the figure is explicitly showing a tempo clue.
- `Clue Type: ...` is only written on cards that the figure is explicitly interpreting.
- In most figures, this means it appears only on the focused card, even if the clue touched other cards as well.
- If other touched cards are shown without `Clue Type: ...`, that means the figure is not assigning them their own direct clue meaning.
- Not every `Clue Type` value needs its own dedicated figure. Many of them are documented here as legal figure vocabulary even when they only appear in downstream topic pages.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Delayed Play, Note: "Delayed Play: {b2}"
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, y1, g1, w1}"
  Slot 1: Clued: Yes (re-clued), Clues[Color: Blue, Rank: 1], Clue this turn: Color Blue, Note: "Good Touch: {b1}"
  Slot 0: Clued: No
```

## Focus Rules

- If a clue touches multiple cards, the figure shows each touched card separately.
- Every touched card gets `Clue this turn: ...`.
- Only one of those cards is the focus.
- The other touched cards are still meaningful because of _Good Touch Principle_, but they are not the one that should be played immediately.
- The figures often use layout itself to teach focus rules.
- If a clue touches two or more new cards and none are on chop, the leftmost new card is focused.
- If a clue touches chop, then chop-focus can apply.
- The examples below show the two standard display patterns used in the current documents.

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red
  Slot 3: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 0: Clued: No
```

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 3: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red
```

## Annotations

- The `Info:` field is used for many different kinds of explanatory annotations.
- It is not a single formal game concept.
- Instead, it is a flexible label used to help the reader understand what role a card or action is playing in the example.
- A figure may therefore use `Info:` for different teaching purposes, including spatial labels like `Newest / Leftmost` and `Oldest / Rightmost`.

```
Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No, Info: Discard action

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No, Info: Chop position
  Slot 1: Clued: Yes, Clues[Color: Blue]
  Slot 0: Clued: Yes, Clues[Color: Blue]
```

- `Info: Chop position` marks the current chop card.
- `Info: Discard action` is used on the card that a player is discarding in an answer figure.
- This marks the recommended move when the point of the example is "do nothing special and discard".
- `Info: Duplicate card` is used when the figure wants to point out that a touched card is a duplicate.
- `Info: Prompt card` is an explanatory annotation showing which already-clued card the prompt is talking about. It does not mean the card itself received the new clue this turn.
- `Info: Finesse position` identifies the leftmost unclued card that would be blind-played in a finesse.
- `Info: Tempo clue` can be used when the figure wants to explicitly point out that a clue is a tempo clue rather than a new-getting clue.
- `Finessed Card` marks a card that the figure intends the reader to understand as the card being blind-played in a finesse.
- `Finessed Card` is mainly used in teaching or inference figures rather than literal recent-action snapshots.

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play
  Slot 3: Card: Red 4, Clued: Yes, Clues[Color: Red], Clue this turn: Color Red, Info: Duplicate card
  Slot 2: Card: Red 4, Clued: Yes, Clues[Color: Red], Clue this turn: Color Red, Info: Duplicate card
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Card Notes

- In Hanabi, players know both _explicit_ information and _implicit_ information about the cards in their hand.
  - _Explicit_ information comes from the clues on the card.
  - _Implicit_ information comes from the context when the clue was given and from everything that has happened since then.
- The figures show explicit information with `Clues[...]`.
- They show the current convention-level interpretation with `Note: "..."`.
- A note is not just a raw list of card identities.
- Instead, a note is a compact summary of:
  - which card identities are still being considered
  - _why_ each identity is still being considered
- In these figures, notes are written as comma-separated clauses of the form `Reason1: {card identities}, Reason2: {card identities}`.
- Common reason labels include:
  - `Play`
  - `Delayed Play`
  - `5 Save`
  - `2 Save`
  - `Critical Save`
  - `Prompt`
  - `Self-Prompt`
  - `Finesse`
  - `Good Touch`
  - `Tempo`
  - `Trash`
- For prompt chains, the note may also include a prompt-order field written as `Prompt Status: Current` or `Prompt Status: Waiting`.
- This is used when multiple prompted cards may need to be played in left-to-right order.
- In that case, the currently expected prompted card is marked `Prompt Status: Current`, and the later prompted cards are marked `Prompt Status: Waiting`.
- If a card identity does not appear anywhere in the note, then that identity is not currently being considered.
- The H-Group documents assume that everybody writes notes on everybody's cards.
- So, when a figure shows a note on a card, it is not only showing what the owner of the hand knows.
- It is also showing what the rest of the table is tracking about that card.
- More precisely, the note on a card should represent what the observing player believes the owner of that card currently ought to infer.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Note: "Play: {r1}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- Notes are not permanent historical records.
- A note is a summary of the _current_ H-Group interpretation of the card.
- Thus, after every observed action, the note on every card in every player's hand gets updated.
- This includes clues, plays, discards, draws, and also changes to the stacks or trash pile.
- A card can therefore keep the same clue information while its note becomes narrower over time.
- In other words, the note is designed so that a player does **not** need to rewind the game to understand what the card currently means.

```
Firework Stacks: Red 0, Yellow 0, Green 2, White 0, Blue 2

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Clues[Rank: 4], Note: "Delayed Play: {g4, b4}"
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {g3, b3}"
  Slot 0: Clued: No

--- After blue 3 plays: ---

Firework Stacks: Red 0, Yellow 0, Green 2, White 0, Blue 3

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Clues[Rank: 4], Note: "Play: {b4}"
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {g3}"
  Slot 0: Clued: No
```

- The note should always be interpreted **after** grounded belief has already been applied.
- This means that every identity written inside a positive clause should already be consistent with:
  - the explicit clue information on the card
  - negative clue information
  - card copies that are already gone
  - cards that are already played or otherwise useless
  - any other public grounded information
- The grounded belief itself does not have to be written separately in the figure.
- Instead, the note is assumed to already be filtered by grounded belief.

```
Firework Stacks: Red 3, Yellow 0, Green 1, White 0, Blue 1
Discard pile: Yellow 4, White 4

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 4], Note: "Play: {r4}, Critical Save: {w4}"
  Slot 1: Clued: Yes, Clues[Rank: 2], Note: "Play: {g2, b2}, 2 Save: {y2, w2}"
  Slot 0: Clued: Yes, Clues[Color: Yellow], Note: "Play: {y1}, Critical Save: {y4}"

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Card: Yellow 1, Clued: Yes, Clues[Color: Yellow], Note: "Play: {y1}"

--- After Bob plays yellow 1: ---

Firework Stacks: Red 3, Yellow 1, Green 1, White 0, Blue 1
Discard pile: Yellow 4, White 4

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 4], Note: "Play: {r4}, Critical Save: {w4}"
  Slot 1: Clued: Yes, Clues[Rank: 2], Note: "Play: {g2, b2}, 2 Save: {y2, w2}"
  Slot 0: Clued: Yes, Clues[Color: Yellow], Note: "Critical Save: {y4}"

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- A note does not have to place all surviving identities under one heading.
- If the card could mean different things for different convention reasons, then the note should preserve that structure.
- This is especially important for chop clues that could be a _Play Clue_ or a _Save Clue_.
- It is also important for cases where some identities survive only because of one specific convention, such as a _2 Save_ or a _Critical Save_.
- Keeping the reasons separate is much more informative than collapsing everything into one flat set.

```
Firework Stacks: Red 1, Yellow 3, Green 1, White 0, Blue 1
Discard pile: White 4, Blue 4

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Color: Blue], Note: "Play: {b2}, Critical Save: {b4}"
  Slot 1: Clued: Yes, Clues[Rank: 4], Note: "Play: {y4}, Critical Save: {w4}"
  Slot 0: Clued: Yes, Clues[Rank: 2], Note: "Play: {g2, r2}, 2 Save: {w2}"
```

- Some conventions are not just about _which_ identities are possible, but also about _where the card currently sits in a resolving sequence_.
- This happens most clearly with _Prompts_, _Self-Prompts_, and similar ordered sequences.
- In these cases, a plain identity set is not enough.
- The note should also say whether this card is merely a possible member of the sequence, or whether it is the current expected card.

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 4, Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Delayed Play, Note: "Delayed Play: {r4}"
  Slot 3: Card: Red 2, Clued: Yes, Clues[Color: Red], Info: Prompt card, Note: "Prompt: {r2}, Prompt Status: Current"
  Slot 2: Card: Red 3, Clued: Yes, Clues[Color: Red], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Waiting"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- A note can also explicitly mark that a card is known trash.
- This is useful because the H-Group strategy depends heavily on knowing which cards are safe to discard.
- If every surviving identity is trash, then the note should still use the standard reason format, such as `Trash: {y2}`.
- In rare cases, a card can be both _playable_ and _trash_ in different overlapping senses.
- Thus, `Trash: {...}` should be treated as another reason-label, not as a command to erase every other clause automatically.

```
Firework Stacks: Red 0, Yellow 2, Green 0, White 0, Blue 0

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Color: Yellow, Rank: 2], Note: "Trash: {y2}"
```

## Teaching Conventions

- Some figures also use a short banner line near the top.
- These are used to label the type of situation being shown.
- This is especially helpful when the figure is showing an example that is correct, illegal, forced, or tied to a particular phase of the game.
- Examples include `[Correct]`, `[Illegal!]`, `[Must clue]`, `[Early Game]`, and `[Mid-Game]`.
- If the figure is labeled `[Illegal!]`, then the reason that the situation is illegal should be visible to the reader from the figure itself.
- Some figures are not showing the correct move.
- Instead, they are showing an illegal clue, a bad touch, or a less-preferred line so that the text can explain why it is wrong.
- In those cases, the figure often uses a banner like `[Illegal!]` or an annotation like `Info: Duplicate card`.
- The duplicate-card example above is one of the standard ways the current documents make that visible.
- Some figures contain multiple states inside a single code block.
- In those cases, the states are separated by a line made of three dashes with explanatory text in the middle.
- This is used when the example wants to show an inference or a later state without starting a brand new figure.

```
Firework Stacks: Red 3, Yellow 2, Green 2, White 4, Blue 2

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: White]
  Slot 0: Clued: No
  
Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

--- From Good Touch Principle: ---

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: White], Note: "Good Touch: {w5}"
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- Not every figure is a literal snapshot of the exact game client at a single moment.
- Some are teaching figures.
- That means they may add explanatory labels like:
  - `Info: Prompt card`
  - `Info: Finesse position`
  - `Finessed Card`
- These are there to communicate how the example should be interpreted.

```
Firework Stacks: Red 2, Yellow 2, Green 2, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No, Finessed Card, Note: "Finesse: {r3, y3, g3}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Delayed Play, Note: "Delayed Play: {r4, y4, g4}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```
