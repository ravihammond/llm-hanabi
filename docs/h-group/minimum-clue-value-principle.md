# Minimum Clue Value Principle (MCVP)

### No Nonsense Clues

- Usually, players only discard when they have nothing else to do. But don't take this the wrong way.
- Players are **not allowed** to just clue any card:
  - Players are **only allowed** to give _Play Clues_ to actual playable cards.
  - Players are **only allowed** to give _Save Clues_ to the specific cards outlined in the _Save Principle_ section.
- If a player has no cards to play and cannot give a legal _Play Clue_ or _Save Clue_, then they **must discard**.

### Tempo Clues

- Furthermore, players might be tempted to **clue a card again that already has a clue on it** in order to make it play right now. We call this kind of clue a _Tempo Clue_.
- A _Tempo Clue_ is defined as a _Play Clue_ that does not "get" any brand new cards.
- _Tempo Clues_ are quite inefficient - the team is using two clues to get one card. Since _Tempo Clues_ are so bad, we say that players are **only allowed to perform _Tempo Clues_ in special situations**, like when a player is forced to give a clue.
- For example, in a 3-player game:
  - Alice is in a special situation where she cannot discard.
  - Bob has a 2 in his hand that was saved with a _2 Save_ clue earlier on in the game. He does not know what color it is but assumes that it is either a red 2 (which is playable) or a blue 2 (which is not playable).
  - Alice clues red to Bob, "filling in" the red 2. This is a _Tempo Clue_ because there are no new cards introduced. (Since this is so inefficient, Alice would never do this unless she were in a special stalling situation.)
  - Bob can now play the red 2.

```
Firework Stacks: Red 1, Yellow 3, Green 3, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: Yes, Clues[Rank: 5]
  Slot 3: Clued: Yes, Clues[Rank: 5]
  Slot 2: Clued: Yes, Clues[Rank: 5]
  Slot 1: Clued: Yes, Clues[Rank: 5]
  Slot 0: Clued: Yes, Clues[Rank: 5]

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Card: Red 2, Clued: Yes (re-clued), Focus Card, Clues[Color: Red, Rank: 2], Clue this turn: Color Red, Info: Tempo clue, Note: "Play: {r2}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Minimum Clue Value Principle (MCVP)

- So, if a player only has the option to give a _Tempo Clue_ or to discard, then they **must discard**.
- We formally express this concept as _Minimum Clue Value Principle_: **all clues must get at least one previously unclued card played or saved**.
- In other words, as a group, we hold ourselves to a high standard, and we don't give inefficient clues.

## Minimum Clue Value Principle (Question 1)

### Question

- Alice is in a special situation where she cannot discard.
- Bob's blue 4 has been previously touched with a blue clue.
- Cathy's red 2 and yellow 2 have previously been touched with a rank 2 clue.
- Enumerate all of the legal _Tempo Clues_ that Alice can give.

```
[Must clue]

Firework Stacks: Red 1, Yellow 1, Green 0, White 0, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 5, Clued: No
  Slot 3: Card: Green 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 4, Clued: Yes, Clues[Color: Blue], Note: "Play: {b4}"
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 2, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Red 2, Clued: Yes, Clues[Rank: 2], Note: "Good Touch: {r2, y2, g2, w2}"
  Slot 0: Card: Yellow 2, Clued: Yes, Clues[Rank: 2], Note: "Play: {r2, y2}, 2 Save: {g2, w2}"
```

### Solution

- Alice could give a _Tempo Clue_ to the blue 4 in Bob's hand:
  - A rank 4 clue would be legal, since it would only touch Slot 1. This would "fill in" the 4 to be a blue 4.
  - A blue clue would be legal, since it would only touch Slot 1. This would not "fill in" the card, but the clue would still mean to "play the card", so it would still work properly.
- Alice could give a _Tempo Clue_ to the red 2 in Cathy's hand:
  - A rank 2 clue would not be legal, since it would focus Slot 4 instead of Slot 1.
  - A red clue would be legal, since it would only touch Slot 1.
- Alice cannot give a _Tempo Clue_ to the yellow 2 in Cathy's hand:
  - A rank 2 clue would not be legal, since it would focus Slot 4.
  - A yellow clue would not be legal, since it would focus Slot 2 instead of Slot 0.

```
[Must clue]

Firework Stacks: Red 1, Yellow 1, Green 0, White 0, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 5, Clued: No
  Slot 3: Card: Green 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 4, Clued: Yes (re-clued), Focus Card, Clues[Color: Blue, Rank: 4], Clue this turn: Rank 4, Clue Type: Tempo, Note: "Play: {b4}"
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 2, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Red 2, Clued: Yes, Clues[Rank: 2], Note: "Good Touch: {r2, y2, g2, w2}"
  Slot 0: Card: Yellow 2, Clued: Yes, Clues[Rank: 2], Note: "Play: {r2, y2}, 2 Save: {g2, w2}"

--- OR ---

Firework Stacks: Red 1, Yellow 1, Green 0, White 0, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 5, Clued: No
  Slot 3: Card: Green 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 4, Clued: Yes (re-clued), Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Tempo, Note: "Play: {b4}"
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 2, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Red 2, Clued: Yes, Clues[Rank: 2], Note: "Good Touch: {r2, y2, g2, w2}"
  Slot 0: Card: Yellow 2, Clued: Yes, Clues[Rank: 2], Note: "Play: {r2, y2}, 2 Save: {g2, w2}"

--- OR ---

Firework Stacks: Red 1, Yellow 1, Green 0, White 0, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 5, Clued: No
  Slot 3: Card: Green 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 4, Clued: Yes, Clues[Color: Blue], Note: "Play: {b4}"
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 2, Clued: No
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Red 2, Clued: Yes (re-clued), Focus Card, Clues[Color: Red, Rank: 2], Clue this turn: Color Red, Info: Tempo clue, Note: "Play: {r2}"
  Slot 0: Card: Yellow 2, Clued: Yes, Clues[Rank: 2], Note: "Play: {y2}, 2 Save: {g2, w2}" 
```
