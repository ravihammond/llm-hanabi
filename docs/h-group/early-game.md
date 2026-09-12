# The Early Game

- In Hanabi, the beginning of the game can be stressful - there can be a lot of important cards on chop. For this reason, it is nice if players can be certain that their teammates will give a clue instead of discarding.
- We formalize this concept as _The Early Game_: the period before the first accepted discard of a literally unclued card. That discard initiates the _Mid-Game_ even if the card is known Trash, is not chop, or its discard violates conventions. Discarding a literally clued card does not end the _Early Game_.
- Before discarding a non-known-Trash chop during the _Early Game_, players **must** "extinguish" all available plays, including _Prompt_ and _Finesse_ responses, and all available _Play Clues_ and _Save Clues_. An alternative must be legal and follow the convention hierarchy; a clue must also meet _Minimum Clue Value Principle_.
- Known-Trash discards are exempt from this restriction even when a qualifying play or clue is available. _Trash Before Chop_ still applies.

## The Early Game (Question 1)

### Question

- On the first turn of the game, Alice clues rank 1 to Cathy, touching three cards.
- Bob discards a red 1.
- Is it now the _Early Game_ or the _Mid-Game_?

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0
Discard pile: Red 1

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

Cathy (Player 2):  [Clue Giver]
  Slot 4: Card: Blue 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, y1, g1, w1, b1}"
  Slot 3: Card: Green 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, y1, g1, w1, b1}"
  Slot 2: Card: Red 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, y1, g1, w1, b1}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- It is the _Mid-Game_ because Bob discarded.

```
[Mid-Game]

Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0
Discard pile: Red 1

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

Cathy (Player 2):  [Clue Giver]
  Slot 4: Card: Blue 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, y1, g1, w1, b1}"
  Slot 3: Card: Green 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, y1, g1, w1, b1}"
  Slot 2: Card: Red 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, y1, g1, w1, b1}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## The Early Game (Question 2)

### Question

- It is currently the _Early Game_. There is 1 clue token left.
- Previously, Bob was clued about some 1's. He will go on to play the white 1 and the green 1 in the future.
- What action should Alice perform?

```
[Early Game]

Firework Stacks: Red 1, Yellow 2, Green 0, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 5]

Bob (Player 1):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: Green 2, Clued: No
  Slot 2: Card: White 1, Clued: Yes
  Slot 1: Card: Green 1, Clued: Yes
  Slot 0: Card: Yellow 2, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 3, Clued: No
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: White 4, Clued: No
  Slot 1: Card: White 5, Clued: Yes
  Slot 0: Card: Green 5, Clued: Yes
```

### Solution

- The **only** legal action that Alice can perform is to clue green to Bob as a _Delayed Play Clue_ on the green 2.
  - Other than this green clue, there are no other possible legal clues to give.
  - Alice is not allowed to discard because it is the _Early Game_ and not all of the _Play Clues_ have been extinguished yet.

```
[Early Game]

Firework Stacks: Red 1, Yellow 2, Green 0, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 5]

Bob (Player 1):
  Slot 4: Card: Red 1, Clued: No
  Slot 3: Card: Green 2, Clued: Yes, Focus Card, Clues[Color: Green], Clue this turn: Color Green, Clue Type: Play, Note: "Delayed Play: {g2}"
  Slot 2: Card: White 1, Clued: Yes, Clues[Rank: 1]
  Slot 1: Card: Green 1, Clued: Yes (re-clued), Clues[Color: Green, Rank: 1], Clue this turn: Color Green, Note: "Play: {g1}"
  Slot 0: Card: Yellow 2, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 3, Clued: No
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: White 4, Clued: No
  Slot 1: Card: White 5, Clued: Yes
  Slot 0: Card: Green 5, Clued: Yes
```

## The Early Game (Question 3)

### Question

- It is currently the _Early Game_. There is 1 clue token left.
- What action should Alice perform?

```
[Early Game]

Firework Stacks: Red 1, Yellow 0, Green 1, White 1, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Red 1, Clued: Yes
  Slot 1: Card: Red 3, Clued: Yes
  Slot 0: Card: White 1, Clued: No

Cathy (Player 2):
  Slot 3: Card: Green 1, Clued: No
  Slot 2: Card: White 2, Clued: No
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Yellow 4, Clued: No

Donald (Player 3):
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: Green 5, Clued: No
  Slot 0: Card: Blue 4, Clued: No
```

### Solution

- The **only** legal action that Alice can perform is to clue white to Cathy as a _Play Clue_ on the white 2.
  - Alice cannot clue rank 2 to Cathy, since that would touch red 2 and would violate _Good Touch Principle_.

```
[Early Game]

Firework Stacks: Red 1, Yellow 0, Green 1, White 1, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Red 1, Clued: Yes
  Slot 1: Card: Red 3, Clued: Yes
  Slot 0: Card: White 1, Clued: No

Cathy (Player 2):
  Slot 3: Card: Green 1, Clued: No
  Slot 2: Card: White 2, Clued: Yes, Focus Card, Clues[Color: White], Clue this turn: Color White, Clue Type: Play, Note: "Delayed Play: {w2}"
  Slot 1: Card: Red 2, Clued: No
  Slot 0: Card: Yellow 4, Clued: No

Donald (Player 3):
  Slot 3: Card: Green 4, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: Green 5, Clued: No
  Slot 0: Card: Blue 4, Clued: No
```

## The Early Game (Question 4)

### Question

- It is currently the _Early Game_. There is 1 clue token left.
- What action should Alice perform?

```
[Early Game]

Firework Stacks: Red 2, Yellow 1, Green 3, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: Red 4, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: Green 1, Clued: No

Cathy (Player 2):
  Slot 3: Card: White 2, Clued: No
  Slot 2: Card: Blue 4, Clued: No
  Slot 1: Card: Blue 4, Clued: No
  Slot 0: Card: Red 2, Clued: No

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Red 1, Clued: No
```

### Solution

- At level 1, there are no legal actions that can be performed. Thus, Alice must discard.

```
[Early Game]

Firework Stacks: Red 2, Yellow 1, Green 3, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No, Info: Discard action

Bob (Player 1):
  Slot 3: Card: Red 4, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: Green 1, Clued: No

Cathy (Player 2):
  Slot 3: Card: White 2, Clued: No
  Slot 2: Card: Blue 4, Clued: No
  Slot 1: Card: Blue 4, Clued: No
  Slot 0: Card: Red 2, Clued: No

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Red 1, Clued: No
```
