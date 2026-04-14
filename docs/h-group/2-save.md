# The 2 Save

- _Save Clues_ **can only be given to cards on chop**.
  - So, if a clue is focused on a non-chop card, then it must be a _Play Clue_ instead.
- Even though there are two copies of each 2, we agree that 2's are so important that we need to save them in a manner similar to 5's.
- Thus, unique 2's are one of the specific card types that the team must save.
- We agree that 2's should be saved with **a rank 2 clue**. This is called a _2 Save_.
- The reason for saving 2's is not obvious. We agree to treat 2's similar to critical cards because they are really important for consistently getting the maximum score.
- Sometimes, a rank 2 clue that focuses the chop card could be either a _Play Clue_ or a _2 Save_.
- When this happens, the player receiving the clue must **consider both possibilities** and hold on to the card until they know for sure.
- Specifically, this means that they will write a _card note_ that includes all of the possibilities for a _Play Clue_ and all of the possibilities for a _2 Save_.
- In the example below:
  - Alice clues Bob rank 2, which touches a 2 on Slot 0.
  - Before this clue, Bob did not have any clued cards in his hand.
  - Since the clue was focused on his chop, Bob knows that this must be a _2 Save_ on the 2. It can be any 2 in the game.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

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
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: 2 Save, Note: "2 Save: {r2, y2, g2, w2, b2}"
```

### When Multiple Copies are Visible

- You can think of the _2 Save_ as a last resort to save a 2. Thus, players are not allowed to perform a _2 Save_ on a 2 if that same 2 is visible in someone else's hand.
- This is because the team does not actually need to save that 2 quite yet - they can save the other copy later on.
- For example, in a 3-player game:
  - Bob has a red 2 on Slot 0 (his chop).
  - Cathy has a red 2 on Slot 2.
  - Thus, it would be illegal for Alice to perform a _2 Save_ on Bob's red 2.

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Green 5, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Blue 3, Clued: No
  Slot 1: Card: Yellow 3, Clued: No
  Slot 0: Card: Red 2, Clued: No, Info: Duplicate card

Cathy (Player 2):
  Slot 4: Card: Blue 5, Clued: No
  Slot 3: Card: Yellow 2, Clued: No
  Slot 2: Card: Red 2, Clued: No, Info: Duplicate card
  Slot 1: Card: Yellow 3, Clued: No
  Slot 0: Card: Yellow 4, Clued: No
```

### Double Chop 2's

- The exception to the visible-copy rule is when the same 2 is on two players' chops at the same time.
- In that situation, players are allowed to _2 Save_ either one.
- And if it is the _Early Game_, then players **must** save one of them before discarding to initiate the _Mid-Game_.

## The 2 Save (Question 1)

### Question

- Alice clues rank 2 to Bob, touching his Slot 1.
- From Bob's perspective, is this a _Play Clue_ or a _Save Clue_?
- What _card note_ does Bob write?

```
Firework Stacks: Red 3, Yellow 0, Green 0, White 2, Blue 1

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
  Slot 1: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Play
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Yellow 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {y1}"
  Slot 2: Card: Red 3, Clued: No
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Blue 2, Clued: No
```

### Solution

- This cannot be a _Save Clue_ because the clue did not touch the card on Bob's chop. Thus, it must be a _Play Clue_.
- Bob writes the _card note_ `Play: {b2}, Delayed Play: {y2}`. Blue 2 (directly playable), and yellow 2 (as a Delayed Play Clue through Cathy's yellow 1)

```
Firework Stacks: Red 3, Yellow 0, Green 0, White 2, Blue 1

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
  Slot 1: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Play, Note: "Play: {b2}, Delayed Play: {y2}"
  Slot 0: Clued: No, Info: Chop position

Cathy (Player 2):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Yellow 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {y1}"
  Slot 2: Card: Red 3, Clued: No
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Blue 2, Clued: No
```

## The 2 Save (Question 2)

### Question

- Previously in the game, Bob was given a _Play Clue_ on a 1. He had planned on playing it on his next turn.
- Now, Alice clues rank 2 to Bob, touching his Slot 0.
- From Bob's perspective, is this a _Play Clue_ or a _Save Clue_?
- What _card note_ does Bob write? (Be specific.)

```
Firework Stacks: Red 0, Yellow 1, Green 2, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, w1, b1}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Save or Play

Cathy (Player 2):
  Slot 4: Card: Green 5, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 3, Clued: No
```

### Solution

- Bob already has a _card note_ of `Play: {r1, w1, b1}` on his 1 because these are the 1's left to play on the stacks.
- If this is a _Play Clue_, then the identity of his 2 would be:
  - a yellow 2 (directly playable)
  - or a _Delayed Play Clue_ on the 2 that matches his unknown 1 (e.g. red 2, white 2, blue 2)
- However, since Alice's clue touched Bob's chop, it could also be a _Save Clue_. If it is a _Save Clue_, then it could be a _2 Save_ on an unplayable 2.
- Bob does not know whether or not this is a _Play Clue_ or a _Save Clue_, but he has to treat it as a _Save Clue_ for the time being until he gets more information.
- Thus, Bob writes a _card note_ of `Play: {y2}, Delayed Play: {r2, b2, w2}, 2 Save: {r2, b2, w2}`.
  - (It cannot be a green 2 because that card is already played and is useless to the team; Alice would not waste a clue on a useless card like that.)

```
Firework Stacks: Red 0, Yellow 1, Green 2, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, w1, b1}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Save or Play, Note: "Play: {y2}, Delayed Play: {r2, b2, w2}, 2 Save: {r2, b2, w2}"

Cathy (Player 2):
  Slot 4: Card: Green 5, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 3, Clued: No
```

## The 2 Save (Question 3)

### Question

- What action should Alice perform?

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, g5, w5, b5}"
  Slot 0: Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, g5, w5, b5}"

Bob (Player 1):
  Slot 4: Card: Red 4, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Green 2, Clued: No

Cathy (Player 2):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Green 2, Clued: No
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Yellow 2, Clued: No
```

### Solution

- Alice is not allowed to perform a _2 Save_ on Bob's green 2 because the other copy of the green 2 is present in Cathy's hand and is not on chop.
- Alice is not allowed to perform a _2 Save_ on Cathy's yellow 2 because the other copy of the yellow 2 is present in Bob's hand and is not on chop.
- Thus, Alice should discard.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No, Info: Discard action
  Slot 1: Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, g5, w5, b5}"
  Slot 0: Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, g5, w5, b5}"

Bob (Player 1):
  Slot 4: Card: Red 4, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Yellow 2, Clued: No, Info: Duplicate card
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Green 2, Clued: No, Info: Duplicate card

Cathy (Player 2):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Green 2, Clued: No, Info: Duplicate card
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Yellow 2, Clued: No, Info: Duplicate card
```
