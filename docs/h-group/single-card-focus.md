# Single Card Focus

- So far, we have learned about the two types of clues: _Play Clues_ and _Save Clues_.
- But all of the _Play Clues_ and _Save Clues_ that we have seen so far have only "touched" a single card.
- Obviously, it is also possible to give a clue that touches **two or more** cards.
- We agree that if a clue touches two or more cards, the clue only delivers a message about **one specific card**. This is referred to as the _focus_ of the clue.
- With every clue, only **one card is focused**. Nothing specific is implied about non-focused cards (except that they will be useful at some point later on).
- For example, if Alice gives a _Play Clue_ to Bob that touches two cards, then Bob can **only play the focused card**. He has to hold on to the non-focused card for later.
- This focus rule does not forbid an independently known play: a side card may also be played when every identity remaining in the player's own knowledge is playable now.

### New Cards

- When determining the focus of a clue, you need to look for "new" cards.
- New cards are specifically defined as **cards that are touched by a clue that did not have any clues "on" them already**.

### Determining the Focus: 4 Steps

So, when two or more cards are touched by a clue, which card is focused?

1. If no cards are new, then **the focus is on the leftmost re-touched card**.
1. If only one card is new, then **the focus is on the new card**.
1. If two or more cards are new, and one of them was on chop, then **the focus is on the chop**.
1. If two or more cards are new, and none of them were on chop, then **the focus is on the leftmost new card**.

### Example 1: Leftmost Focus

- In the example below, Alice clues red to Bob. This must be a _Play Clue_.
- Before this clue, Bob's hand was completely unclued. So, with this clue, **two new cards were introduced** - the red card on Slot 3 and the red card on Slot 1.
- Bob knows that in this situation, the focus of the clue is the leftmost of the two new cards. This must be a _Play Clue_ on the next red card.

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 0: Clued: No
```

### Example 2: Chop-Focus

- In the example below, no cards have been discarded and Alice clues red to Bob. This must be a _Play Clue_.
- Before this clue, Bob's hand was completely unclued. So, with this clue, **three new cards were introduced** - Slot 4, Slot 3, and Slot 0.
- Before this clue, Bob's chop was Slot 0. So, since the clue touched his chop and _Chop-Focus_ has precedence, this must be a _Chop-Focus Play Clue_ on the next red card.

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

- Note that even though it touches Bob's chop card, Bob knows that this cannot be a _Save Clue_. Specifically:
  - It can't be a _5 Save_ on a red 5, because Alice would have clued number 5 for that.
  - It can't be a _2 Save_ on a red 2, because Alice would have clued number 2 for that.
  - It can't be a _Critical Save_, because there are no red cards in the trash yet.

## Single Card Focus (Question 1)

### Question

- Bob has a completely unclued hand.
- Alice clues white to Bob, touching four cards.
- Which slot is focused?

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 3: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 2: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 1: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Slot 4, because it is the leftmost card.
  - (All of the cards are "new" and none of them are on chop.)

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Focus Card, Clues[Color: White], Clue this turn: Color White, Clue Type: Play
  Slot 3: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 2: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 1: Clued: Yes, Clues[Color: White], Clue this turn: Color White
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Single Card Focus (Question 2)

### Question

- Bob has a completely unclued hand.
- Alice clues green to Bob, touching five cards.
- Which slot is focused?

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 3: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 2: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 1: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 0: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Slot 0, because it is the chop card.
  - (All of the cards are "new".)

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 3: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 2: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 1: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 0: Clued: Yes, Focus Card, Clues[Color: Green], Clue this turn: Color Green

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Single Card Focus (Question 3)

### Question

- Bob has two 2's clued in his hand.
- Alice clues blue to Bob, touching two cards.
- Which slot is focused?

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes (re-clued), Clues[Color: Blue, Rank: 2], Clue this turn: Color Blue
  Slot 2: Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 2]

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Slot 2, because it is the only new card.
  - (Slot 3 was previously touched, so the blue clue "fills it in".)

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes (re-clued), Clues[Color: Blue, Rank: 2], Clue this turn: Color Blue
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 2]

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Single Card Focus (Question 4)

### Question

- Bob has a 5 and a 2 clued in his hand.
- Alice clues red to Bob, touching four cards.
- Which slot is focused?

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 2: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 1: Clued: Yes, Clues[Rank: 5]
  Slot 0: Clued: Yes (re-clued), Clues[Color: Red, Rank: 2], Clue this turn: Color Red

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Slot 2, because there are two new cards and the focused one is the new red card closer to chop.
  - (Slot 0 was previously touched, so the red clue "fills it in".)

```
Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
  
Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red
  Slot 1: Clued: Yes, Clues[Rank: 5]
  Slot 0: Clued: Yes (re-clued), Clues[Color: Red, Rank: 2], Clue this turn: Color Red

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```
