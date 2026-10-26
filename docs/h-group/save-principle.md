# Save Principle

For HSM action classification, Save Principle means that a clue newly protects
an urgent discard target. The clue must focus and newly touch the recipient's
pre-clue chop, the focus must not already be literally clued or gotten through
a surviving Prompt or Finesse obligation, neither the focus nor an earlier
discard option may be known Trash, and the focus must have a supported direct,
Prompt-connected, or Finesse-connected Play meaning or a supported 5 Save,
2 Save, or Critical Save meaning.

A finessed card is treated as having an invisible clue for this decision even
while it remains physically unclued. Good Touch and Save Principle are
reported independently: urgent protection can establish Save Principle while
a side card is Bad Touch, but it does not erase that violation. The HSM's
violation-wins hierarchy still classifies the final action as violating.

The strategic examples below retain the guide's traditional language about
choosing a necessary save despite Good Touch. In compiler output, that choice
is represented by simultaneous Save-Principle follow evidence and a distinct
Good-Touch violation, not by one rule overriding the other.

- Earlier, we explained that the team must save certain types of cards with _Save Clues_.
- But above and beyond this, we also agree that we must "get" all of the playable cards. In other words, **we don't let each other discard playable cards!**
- So, the **full list** of what we must **not discard** is the following:
  - All 5's
  - Unique 2's (i.e. 2's that are the only copy currently visible)
  - Critical cards (i.e. cards that have all other copies discarded)
  - Unique playable cards (i.e. playable cards that are the only copy currently visible)
- Not letting each other discard important cards is called _Save Principle_ and **it is the most important principle of them all**. You are allowed to **break any other principle or rule** in order to prevent a card in this list from being discarded.

### Violating Good Touch Principle

- Sometimes, you will have to violate _Good Touch Principle_ in order to save a specific card, and that is okay.
- When this happens, the clue receiver will write wrong notes on some of their cards.
- In the example below:
  - Alice needs to save the final blue 3 on Bob's chop.
  - Alice knows that she is allowed to perform _Critical Saves_ with either a color clue or a rank clue.
  - If Alice clues blue, it will violate _Good Touch Principle_ because it will also touch both copies of blue 4.
  - If Alice clues rank 3, it will violate _Good Touch Principle_ because it will touch the red 3 (and the red 3 is already played on the stacks).
  - Here, Alice knows that it is better to violate _Good Touch Principle_ than to lose the chance at a perfect score. Thus, Alice must choose between the lesser of two evils and decide between cluing blue and cluing rank 3.
  - Alice decides to clue blue to Bob instead of rank 3 because at least one of the blue 4's will be useful later on.
  - Bob will write `Critical Save: {b3}` on his saved card on Slot 0.
  - From _Good Touch Principle_, Bob will write `Good Touch: {b4, b5}` on his two other blue cards.

```
Firework Stacks: Red 3, Yellow 0, Green 2, White 0, Blue 1
Discard pile: Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: Blue 4, Clued: No
  Slot 0: Card: Blue 3, Clued: No
  
Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Blue 2, Clued: No
  Slot 0: Clued: No

--- Save Principle overrides Good Touch Principle: ---

Firework Stacks: Red 3, Yellow 0, Green 2, White 0, Blue 1
Discard pile: Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 4, Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue, Note: "Good Touch: {b4, b5}"
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: Blue 4, Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue, Note: "Good Touch: {b4, b5}"
  Slot 0: Card: Blue 3, Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Critical Save, Note: "Critical Save: {b3}"
  
Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Blue 2, Clued: No
  Slot 0: Clued: No
```

## Save Principle (Question 1)

### Question

- Alice clues blue to Bob, touching a card on Slot 4. This must be a _Play Clue_ on the blue 1.
- Should Bob play the blue 1?

```
Firework Stacks: Red 1, Yellow 1, Green 0, White 3, Blue 0
Discard pile: Green 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Play: {b1}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: White 3, Clued: No
  Slot 1: Card: Red 1, Clued: No
  Slot 0: Card: Green 4, Clued: No
```

### Solution

- No. If Bob plays the blue 1 and Cathy discards the green 4, then the maximum score would be decreased.
- As long as there is a chance that Cathy will discard, Bob **must** save the green 4 right now before playing any playable cards.

```
Firework Stacks: Red 1, Yellow 1, Green 0, White 3, Blue 0
Discard pile: Green 4

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):  [Clue Giver]
  Slot 4: Clued: Yes, Clues[Color: Blue], Note: "Play: {b1}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: White 4, Clued: Yes, Clues[Rank: 4], Clue this turn: Rank 4, Note: "Good Touch: {r4, y4, g4, w4, b4}"
  Slot 2: Card: White 3, Clued: No
  Slot 1: Card: Red 1, Clued: No
  Slot 0: Card: Green 4, Clued: Yes, Clues[Rank: 4], Clue Type: Save or Play, Note: "Play: {w4}, Critical Save: {g4}"
```

## Save Principle (Question 2)

### Question

- What action should Alice perform?
- If Alice should give a clue, what _card note_ will be written on the focused card? (Be specific.)

```
Firework Stacks: Red 2, Yellow 0, Green 1, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Green 4, Clued: No
  Slot 3: Card: Blue 5, Clued: No
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Yellow 2, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 5, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: White 5, Clued: Yes
  Slot 0: Card: White 4, Clued: Yes
```

### Solution

- Alice needs to give a _Save Clue_ to Bob's yellow 2 before it is discarded (because everyone agrees that all unique 2's **must** be saved).
- Alice is not allowed to clue yellow, because 2's must be saved with a _2 Save_.
  - If Alice did clue yellow, then it would look like a _Play Clue_ on a yellow card and Bob would try to play it as the yellow 1.
- If Alice clues rank 2, then it would be a _2 Save_ on the yellow 2, but it would also duplicate the red 2 (which is already played on the stacks).
- Thus, Alice should clue rank 2 to Bob as a _2 Save_ (because it is more important to save cards than it is to satisfy _Good Touch Principle_).
- That clue would be focused on Slot 0. Bob will write the note `Play: {g2, b2}, 2 Save: {y2, w2}` on the focused card.

```
Firework Stacks: Red 2, Yellow 0, Green 1, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Green 4, Clued: No
  Slot 3: Card: Blue 5, Clued: No
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Red 2, Clued: Yes, Clues[Rank: 2], Clue this turn: Rank 2, Note: "Good Touch: {y2, g2, w2, b2}"
  Slot 0: Card: Yellow 2, Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: 2 Save or Play, Note: "Play: {g2, b2}, 2 Save: {y2, w2}"

Cathy (Player 2):
  Slot 4: Card: Red 5, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: White 5, Clued: Yes
  Slot 0: Card: White 4, Clued: Yes
```
