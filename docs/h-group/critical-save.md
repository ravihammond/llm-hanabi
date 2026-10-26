# The Critical Save

- Critical cards are defined as the final card of a suit and rank combination that is not discarded yet. For example:
  - If Alice has a red 2 in her hand, and the other copy of red 2 is in the deck, then Alice's red 2 is not critical.
  - If Alice has a red 2 in her hand, and the other copy of red 2 is already discarded, then Alice's red 2 is critical.
  - If Alice has a red 5 in her hand, then it is always critical. (There is only one copy of each 5 in a Hanabi deck.)
- _Save Clues_ **can only be given to cards on chop**.
  - So, if a clue is focused on a non-chop card, then it must be a _Play Clue_ instead.
- Obviously, critical cards need to be given _Save Clues_ so that they are not discarded. (If a critical card was discarded, then the maximum score of the game would decrease.)
- As long as the critical card is not a 5, we agree that players can save critical cards with **either a color clue or a rank clue**.
- Sometimes, a clue that focuses the chop card could be either a _Play Clue_ or a _Critical Save_.
- When this happens, the player receiving the clue must **consider both possibilities** and hold on to the card until they know for sure.
- Specifically, this means that they will write a _card note_ that includes all of the possibilities for a _Play Clue_ and all of the possibilities for a _Critical Save_.
- In the example below:
  - Alice clues Bob blue, which touches a card on Slot 1.
  - Before this clue, the only clued card in Bob's hand was the 5 on Slot 0.
  - Bob's first instinct is that this could be a _Play Clue_ on the blue 2. However, since the clue was focused on his chop, this could also be a _Save Clue_.
  - Bob looks through the discard pile and finds that there is a blue 4 there. Thus, this could be a _Critical Save Clue_ on the blue 4. So, Bob knows that for now, he has to hold on to the card.
  - Bob marks the card with the note `Play: {b2}, Critical Save: {b4}` so that he can keep track of it for later. Then, he discards.

```
Firework Stacks: Red 1, Yellow 1, Green 0, White 0, Blue 1
Discard pile: Blue 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Save or Play, Note: "Play: {b2}, Critical Save: {b4}"
  Slot 0: Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, y5, g5, w5}"
```

## The Critical Save (Question 1)

### Question

- Alice clues rank 3 to Bob, touching a card on Slot 2.
- Is this a _Play Clue_ or a _Save Clue_?
- What _card note_ does Bob write?

```
Firework Stacks: Red 1, Yellow 2, Green 0, White 3, Blue 0
Discard pile: Green 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3
  Slot 1: Clued: Yes, Clues[Rank: 4]
  Slot 0: Clued: Yes, Clues[Rank: 4]

Cathy (Player 2):
  Slot 4: Card: White 4, Clued: No
  Slot 3: Card: Red 2, Clued: Yes, Clues[Color: Red], Note: "Play: {r2}"
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Yellow 2, Clued: No
  Slot 0: Card: Yellow 4, Clued: No
```

### Solution

- Bob knows that this could be a _Play Clue_ on:
  - a yellow 3 (directly playable)
  - a red 3 (as a _Delayed Play Clue_ through Cathy's red 2)
- However, since it touched his chop, it could also be a _Save Clue_. Since green 3 is in the trash, a rank 3 clue matches that, so it could be the matching green 3.
- Bob does not know whether or not this is a _Play Clue_ or a _Save Clue_, but he has to treat it as a _Save Clue_ for the time being until he gets more information.
- Bob writes a _card note_ of `Play: {y3}, Delayed Play: {r3}, Critical Save: {g3}`.

```
Firework Stacks: Red 1, Yellow 2, Green 0, White 3, Blue 0
Discard pile: Green 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
  
Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3, Clue Type: Save or Play, Note: "Play: {y3}, Delayed Play: {r3}, Critical Save: {g3}"
  Slot 1: Clued: Yes, Clues[Rank: 4]
  Slot 0: Clued: Yes, Clues[Rank: 4]

Cathy (Player 2):
  Slot 4: Card: White 4, Clued: No
  Slot 3: Card: Red 2, Clued: Yes, Clues[Color: Red], Note: "Play: {r2}"
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Yellow 2, Clued: No
  Slot 0: Card: Yellow 4, Clued: No
```

## The Critical Save (Question 2)

### Question

- The team has 2 clue tokens left.
- Cathy has two critical cards in a row.
- What action should Alice perform?

```
Firework Stacks: Red 4, Yellow 0, Green 1, White 0, Blue 2
Discard pile: White 3, White 4

Alice (Player 0):  [Clue Giver]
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

Cathy (Player 2):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 5, Clued: No
```

### Solution

- Alice might be tempted to clue white to Cathy, which would "get" both white cards in one fell swoop.
- However, it would be illegal for Alice to do that because 5's must be saved with a _5 Save_.
- Thus, Alice should clue rank 5 to Cathy to save the white 5.
- Next, Bob would clue white to Cathy as a _Critical Save_ on the white 3.
- Cathy would treat her Slot 1 card as possibly:
  - white 1 (as a _Play Clue_)
  - white 3 (as a _Critical Save_)
  - white 4 (as a _Critical Save_)

```
Firework Stacks: Red 4, Yellow 0, Green 1, White 0, Blue 2
Discard pile: White 3, White 4

Alice (Player 0):  [Clue Giver]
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

Cathy (Player 2):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 5, Clued: Yes, Focus Card, Clues[Rank: 5], Clue this turn: Rank 5, Clue Type: 5 Save, Note: "5 Save: {r5, y5, g5, w5, b5}"

--- Then Bob clues: ---

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: White], Clue this turn: Color White, Clue Type: Save or Play, Note: "Play: {w1}, Critical Save: {w3, w4}"
  Slot 0: Card: White 5, Clued: Yes (re-clued), Clues[Color: White, Rank: 5], Clue this turn: Color White, Note: "5 Save: {w5}"
```

## The Critical Save (Question 3)

### Question

- Alice clues yellow to Bob, touching a card on Slot 1.
- Is this a _Play Clue_ or a _Save Clue_?
- What _card note_ does Bob write? (Be specific.)

```
Firework Stacks: Red 2, Yellow 0, Green 1, White 3, Blue 4
Discard pile: Yellow 3, Yellow 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Yellow], Clue this turn: Color Yellow
  Slot 0: Clued: Yes, Clues[Rank: 3]

Cathy (Player 2):
  Slot 4: Card: Green 3, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 3, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: White 1, Clued: No
```

### Solution

- Bob knows that this could be a _Play Clue_ on the yellow 1.
- However, since it touched his chop, it could also be a _Save Clue_:
  - It cannot be a yellow 2, because a yellow 2 would have to be saved with a _2 Save_.
  - It cannot be a yellow 3, because there are only two copies of yellow 3 in the deck, and Bob sees that one copy is in the trash and one copy is in Cathy's hand.
  - It could be a yellow 4, because one copy of yellow 4 is in the trash.
  - It cannot be a yellow 5, because a yellow 5 would have to be saved with a _5 Save_.
- Bob does not know whether or not this is a _Play Clue_ or a _Save Clue_, but he has to treat it as a _Save Clue_ for the time being until he gets more information.
- Bob writes the _card note_ `Play: {y1}, Critical Save: {y4}`.

```
Firework Stacks: Red 2, Yellow 0, Green 1, White 3, Blue 4
Discard pile: Yellow 3, Yellow 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Yellow], Clue this turn: Color Yellow, Clue Type: Save or Play, Note: "Play: {y1}, Critical Save: {y4}"
  Slot 0: Clued: Yes, Clues[Rank: 3]

Cathy (Player 2):
  Slot 4: Card: Green 3, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 3, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: White 1, Clued: No
```

## The Critical Save (Question 4)

### Question

- Alice clues red to Bob, touching a card on Slot 0.
- Is this a _Play Clue_ or a _Save Clue_?
- What _card note_ does Bob write? (Be specific.)

```
Firework Stacks: Red 0, Yellow 2, Green 2, White 2, Blue 2
Discard pile: Red 2

Alice (Player 0):  [Clue Giver]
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
  Slot 0: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red

Cathy (Player 2):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: Green 1, Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Green 2, Clued: No
```

### Solution

- Bob knows that this could be a _Play Clue_ on the red 1.
- However, since it touched his chop, it could also be a _Save Clue_. Since red 2 is in the trash and a red clue matches that card, it could be red 2.
- Bob does not know whether or not this is a _Play Clue_ or a _Save Clue_, but he has to treat it as a _Save Clue_ for the time being until he gets more information.
- Bob writes the _card note_ `Play: {r1}, Critical Save: {r2}`.
- Note that most of the time, players save 2's with a _2 Save_. However, if the first copy of a 2 gets discarded, the second copy of that 2 can be _Critical Saved_ in the exact same way that a 3 or a 4 would be.

```
Firework Stacks: Red 0, Yellow 2, Green 2, White 2, Blue 2
Discard pile: Red 2

Alice (Player 0):  [Clue Giver]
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
  Slot 0: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Save or Play, Note: "Play: {r1}, Critical Save: {r2}"

Cathy (Player 2):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: Green 1, Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Green 2, Clued: No
```
