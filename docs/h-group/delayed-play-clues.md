# Delayed Play Clues

- It is permitted to give a _Play Clue_ to a card that can only play on the stacks _after_ other people have played cards of the same suit. This is called a _Delayed Play Clue_.
- We agree to treat **all _Play Clues_** as **potential _Delayed Play Clues_**.
- An already established play can connect a later card without becoming a _Prompt_. A _Prompt_ adds an obligation to a clued card whose owner would otherwise hold it. One connection can contain both established plays and new prompts, in the order needed by the stacks.
- A previously accepted delayed play remains established while waiting for its predecessors. Reusing it does not create a new _Prompt_, and its play evidence does not transfer to other cards in the same hand.

## What "Playable" Means in This Guide

- _Playable_ is a property of a card.
- When we say that an unclued card is currently _playable_, we do **not** mean that the card would be able to play on the stacks right this instant.
- If an unclued card is _playable_, then what we really mean is that it would be legal for someone to give either a _Play Clue_ **or** a _Delayed Play Clue_ to the card.
- In other words, if an unclued _playable_ card was given a _Delayed Play Clue_, that card would eventually play on the stack without any additional clues needing to be given by anyone else. All of the in-between cards, if any, would already be present and accounted for at the moment that the _Play Clue_ was given.

- For example, in a 3-player game:
  - Alice clues Bob rank 2, which is a _Play Clue_ on a 2.
  - Now, it is Bob's turn. If his 2 is the red 2, then he can play it right now.
  - However, Bob also knows that this could be a _Delayed Play Clue_ through the yellow 1, the green 1, or the blue 1. So, Bob must wait for Cathy to play all of her 1's first before he can try to play the 2.
  - Bob records this information on the card as a note, and then discards.

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Play, Note: "Play: {r2}, Delayed Play: {y2, g2, b2}"
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Card: Yellow 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {y1, g1, w1, b1}"
  Slot 2: Card: Green 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {y1, g1, w1, b1}"
  Slot 1: Card: Blue 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {y1, g1, w1, b1}"
  Slot 0: Clued: No
```

## Delayed Play Clues (Question 1)

### Question

- Alice clues red to Donald, which touches one card on Slot 2. (This is a _Play Clue_.)
- Bob clues red to Cathy, which touches one card on Slot 1. (This is a _Delayed Play Clue_.)
- Cathy writes a _card note_ with the identity of the card.

1. What _card note_ does Cathy write?
1. Is this a _Delayed Play Clue_?
1. What action should Cathy perform?

```
Firework Stacks: Red 1, Yellow 4, Green 4, White 3, Blue 2

Alice (Player 0):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Delayed Play
  Slot 0: Clued: No

Donald (Player 3):
  Slot 3: Clued: No
  Slot 2: Card: Red 2, Clued: Yes, Clues[Color: Red], Note: "Play: {r2}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

1. Cathy writes the _card note_ `Delayed Play: {r3}`.
1. Yes, this is a _Delayed Play Clue_ through the red 2 in Donald's hand.
1. Since Cathy cannot play the red 3 yet, she should give an unrelated clue or discard.

```
Firework Stacks: Red 1, Yellow 4, Green 4, White 3, Blue 2

Alice (Player 0):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Delayed Play, Note: "Delayed Play: {r3}"
  Slot 0: Clued: No

Donald (Player 3):
  Slot 3: Clued: No
  Slot 2: Card: Red 2, Clued: Yes, Clues[Color: Red], Note: "Play: {r2}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Delayed Play Clues (Question 2)

### Question

- Previously, Cathy was clued about some 1's, and will go on to play both of them.
- Alice clues rank 3 to Bob, which touches one card on Slot 4. (This is a _Play Clue_.)
- Bob writes a _card note_ with the identity of the card.

1. What _card note_ does Bob write? (Be specific.)
1. Is this a _Delayed Play Clue_?
1. What action should Bob perform?

```
Firework Stacks: Red 0, Yellow 1, Green 0, White 2, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3, Clue Type: Play
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Card: Red 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, g1}"
  Slot 1: Card: Green 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, g1}"
  Slot 0: Clued: No
```

### Solution

1. Bob writes the _card note_ `Play: {b3, w3}`.
1. No, this is not a _Delayed Play Clue_. Bob's 3 cannot connect to Cathy's red 1 or green 1 because no-one else has any connecting 2's.
1. Bob should probably play the 3 immediately (unless he has a good clue to give).

```
Firework Stacks: Red 0, Yellow 1, Green 0, White 2, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3, Clue Type: Play, Note: "Play: {b3, w3}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Card: Red 1, Clued: Yes, Clues[Rank: 1], Note: "Play: {r1, g1}"
  Slot 1: Card: Green 1, Clued: Yes, Clues[Rank: 1], Note: "Good Touch: {r1, g1}"
  Slot 0: Clued: No
```

## Delayed Play Clues (Question 3)

### Question

- Alice clues rank 4 to Bob, which touches one card on Slot 3. (This is a _Play Clue_.)
- Bob writes a _card note_ with the identity of the card.

1. What _card note_ does Bob write? (Be specific.)
1. Is this a _Delayed Play Clue_?
1. What action should Bob perform?

```
Firework Stacks: Red 3, Yellow 1, Green 0, White 3, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Play
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Yellow 2, Clued: Yes, Clues[Color: Yellow, Rank: 2], Note: "Play: {y2}"
  Slot 1: Card: Yellow 3, Clued: Yes, Clues[Color: Yellow], Note: "Delayed Play: {y3}"
  Slot 0: Card: Green 5, Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, y5, g5, b5}"

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: Blue 3, Clued: Yes, Clues[Color: Blue], Note: "Play: {b3}"
```

### Solution

1. Bob writes the _card note_ `Play: {r4, w4}, Delayed Play: {y4, b4}`.
   - First, it could be a direct _Play Clue_ on a red 4 or a white 4.
   - Second, it could be a _Delayed Play Clue_ on a yellow 4 through Cathy's yellow 2 and yellow 3.
   - Third, it could be a _Delayed Play Clue_ on a blue 4 through Donald's blue 3.
1. Bob does not know whether this is a _Play Clue_ or a _Delayed Play Clue_. However, since Bob has to treat all _Play Clues_ as potential _Delayed Play Clues_, Bob cannot play the 4 on this turn.
1. Since Bob cannot play the 4 yet, he should give an unrelated clue or discard.

```
Firework Stacks: Red 3, Yellow 1, Green 0, White 3, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Play, Note: "Play: {r4, w4}, Delayed Play: {y4, b4}"
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Yellow 2, Clued: Yes, Clues[Color: Yellow, Rank: 2], Note: "Play: {y2}"
  Slot 1: Card: Yellow 3, Clued: Yes, Clues[Color: Yellow], Note: "Delayed Play: {y3}"
  Slot 0: Card: Green 5, Clued: Yes, Clues[Rank: 5], Note: "5 Save: {r5, y5, g5, b5}"

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: Blue 3, Clued: Yes, Clues[Color: Blue], Note: "Play: {b3}"
```
