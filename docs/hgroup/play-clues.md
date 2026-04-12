# Play Clues

- In our group, clues **always** have a specific meaning.
- Players are **only** allowed to give **two types of clues**:
  - a _Play Clue_ (meaning to play the focused card)
  - a _Save Clue_ (meaning to save the focused card for later)
- The first type of clue is called a _Play Clue_.
- The goal of Hanabi is to get all of the cards played on the stacks. Thus, players give _Play Clues_ to each other to communicate that specific cards are playable.
- Here, Alice clues red to Bob, touching a card on Slot 3.
- This is a message to "play this card". Thus, the clue tells bob that the card must be the red 1 (because no red cards are played on the stacks yet).
- After the clue, all players make a note on the card that it is `Play: {r1}`.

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
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play, Note: "Play: {r1}"
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- _Play Clues_ can be given with either a color clue or a rank clue.
- Here, Alice clues rank 1 to Bob, touching a card on Slot 2.
- Similar to before, this is a message to "play this card". Thus, from Bob's perspective it must either be a Yellow 1 or a Blue 1 (since those are the only two 1's that are not played yet).
- After the clue, all players make a note on the card that it is `Play: {y1, b1}`.

```
Firework Stacks: Red 2, Yellow 0, Green 1, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Rank: 1], Clue this turn: Rank 1, Clue Type: Play, Note: "Play: {y1, b1}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Play Clues (Question 1)

### Question

- Alice clues blue to Bob, which touches one card on Slot 2.
- From Bob's perspective, this must be a _Play Clue_. Bob marks down the identity of the card.
- What _card note_ does Bob write?

```
Firework Stacks: Red 5, Yellow 3, Green 2, White 2, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Bob writes `Play: {b2}`.
  - (Since the blue 1 is already played, the next blue card to play is the blue 2.)

```
Firework Stacks: Red 5, Yellow 3, Green 2, White 2, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Play: {b2}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Play Clues (Question 2)

### Question

- Alice clues rank 4 to Bob, which touches one card on Slot 1.
- From Bob's perspective, this must be a _Play Clue_. Bob marks down the identity of the card.
- What _card note_ does Bob write? (Be specific.)

```
Firework Stacks: Red 3, Yellow 4, Green 3, White 2, Blue 3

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
  Slot 1: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Play
  Slot 0: Clued: No
```

### Solution

- Bob writes `Play: {r4, g4, b4}`.
  - (These are the suits that have playable 4's, so the card can be any of these possibilities.)

```
Firework Stacks: Red 3, Yellow 4, Green 3, White 2, Blue 3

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
  Slot 1: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Play, Note: "Play: {r4, g4, b4}"
  Slot 0: Clued: No
```
