# Clue Interpretation

## Clue Overview

To interpret a clue, combine the rules from _Play Clues_, _Delayed Play Clues_, _Single Card Focus_, and the three save-clue pages.

In particular, remember that a clue focused on the chop card can sometimes preserve both a _Play Clue_ interpretation and a _Save Clue_ interpretation at the same time.

## Clue Interpretation Algorithm

When a clue happens and you need to figure out what it means, **always ask yourself the following questions**:

1. What slot is focused?
   - Use the 4-step process we covered in the previous section.
1. Is it a _Play Clue_ or a _Save Clue_ or could it still be either?
   - Non-chop clues are always _Play Clues_.
   - Chop clues can be either a _Play Clue_ or a _Save Clue_.
1. What is the identity of the card?
   - Record as a _card note_ all possible identities for a playable card (if it could be a _Play Clue_) AND all possible identities for a saved card (if it could be a _Save Clue_).

Following these steps every time can help you avoid mistakes.

## Clue Interpretation (Question 1)

### Question

- Cathy has a completely unclued hand.
- Alice clues green to Cathy, touching Slot 1 and Slot 0.

1. What slot is focused?
1. Is this a _Play Clue_ or a _Save Clue_?
1. What _card note_ does Cathy write on the focused card?

```
Firework Stacks: Red 1, Yellow 3, Green 2, White 1, Blue 3
Discard pile: Green 1, Blue 2, Green 3

Alice (Player 0):  [Clue Giver]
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
  Slot 1: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 0: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green

Donald (Player 3):
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: White 3, Clued: Yes
  Slot 0: Card: Red 3, Clued: Yes
```

### Solution

1. Slot 0 is focused (i.e. the chop card).
1. Since green 2 is played on the stacks, the card on Slot 0 must be either a green 3, a green 4, or a green 5.
   - If it is a green 3, then this would be a _Chop-Focus Play Clue_. That is legal.
   - If it is a green 4, then it wouldn't make any sense, because green 4 is neither playable nor critical. (All clues must either be _Play Clues_ or _Save Clues_.)
   - If it is a green 5, then it wouldn't make any sense, because green 5 is not playable. Green 5 is critical, but it must be saved with a rank 5 clue as a _5 Save_.
   - Thus, it must be a _Chop-Focus Play Clue_ on the green 3.
1. Cathy writes the _card note_ `Play: {g3}` on her Slot 0 card.

```
Firework Stacks: Red 1, Yellow 3, Green 2, White 1, Blue 3
Discard pile: Green 1, Blue 2, Green 3

Alice (Player 0):  [Clue Giver]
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
  Slot 1: Clued: Yes, Clues[Color: Green], Clue this turn: Color Green
  Slot 0: Clued: Yes, Focus Card, Clues[Color: Green], Clue this turn: Color Green, Clue Type: Play, Note: "Play: {g3}"

Donald (Player 3):
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: White 3, Clued: Yes
  Slot 0: Card: Red 3, Clued: Yes
```

## Clue Interpretation (Question 2)

### Question

- Bob has a completely unclued hand.
- Alice clues rank 2 to Bob, touching Slot 0.

1. What slot is focused?
1. Is this a _Play Clue_ or a _Save Clue_?
1. What _card note_ does Bob write on his Slot 0 card?

```
Firework Stacks: Red 2, Yellow 1, Green 1, White 3, Blue 2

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
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

1. Slot 0 is focused.
1. This is a _Play Clue_.
   - (Normally, this would look like a _2 Save_ clue, but all of the 2's are currently playable. So it can't be a _2 Save_ and is just a simple _Play Clue_ instead.)
1. Bob writes the _card note_ `Play: {y2, g2}`.

```
Firework Stacks: Red 2, Yellow 1, Green 1, White 3, Blue 2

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
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Play, Note: "Play: {y2, g2}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Clue Interpretation (Question 3)

### Question

- Bob has a clued 2 and a clued 5 in his hand.
- Alice clues red to Bob, touching Slot 3, Slot 2, Slot 1, and Slot 0.

1. What slot is focused?
1. Is this a _Play Clue_ or a _Save Clue_?
1. What _card note_ does Bob write on the focused card?

```
Firework Stacks: Red 1, Yellow 0, Green 3, White 4, Blue 5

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
  Slot 1: Clued: Yes (re-clued), Clues[Color: Red, Rank: 2], Clue this turn: Color Red, Note: "Play: {r2}"
  Slot 0: Clued: Yes (re-clued), Clues[Color: Red, Rank: 5], Clue this turn: Color Red, Note: "5 Save: {r5}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

1. Slot 2 is focused.
1. Red 1 is played on the stacks and Bob already has a red 2 and a red 5. Thus, the focused red card can be either a red 3 or a red 4.
   - If it is a red 3, then this would be a _Chop-Focus Delayed Play Clue_ through his own red 2. That is legal.
   - If it is a red 4, then it wouldn't make any sense, because red 4 is neither playable nor critical. (All clues must either be _Play Clues_ or _Save Clues_.)
   - Thus, it must be a _Chop-Focus Delayed Play Clue_ on the red 3.
1. Bob writes the _card note_ `Delayed Play: {r3}` on his Slot 2 card.

```
Firework Stacks: Red 1, Yellow 0, Green 3, White 4, Blue 5

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
  
Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Clues[Color: Red], Clue this turn: Color Red, Note: "Good Touch: {r4}"
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Delayed Play, Note: "Delayed Play: {r3}"
  Slot 1: Clued: Yes (re-clued), Clues[Color: Red, Rank: 2], Clue this turn: Color Red, Note: "Play: {r2}"
  Slot 0: Clued: Yes (re-clued), Clues[Color: Red, Rank: 5], Clue this turn: Color Red, Note: "5 Save: {r5}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Clue Interpretation (Question 4)

### Question

- Bob has a clued 2 in this hand.
- Alice clues blue to Bob, touching Slot 2, Slot 1, and Slot 0.

1. What slot is focused?
1. Is this a _Play Clue_ or a _Save Clue_?
1. What _card note_ does Bob write on the focused card?

```
Firework Stacks: Red 5, Yellow 0, Green 2, White 2, Blue 1
Discard pile: Blue 3, Blue 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue
  Slot 1: Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue
  Slot 0: Clued: Yes (re-clued), Clues[Color: Blue, Rank: 2], Clue this turn: Color Blue, Note: "2 Save: {b2}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

1. Slot 1 is focused.
1. Blue 1 is played on the stacks and Bob already has a blue 2. Thus, the focused blue card can be either a blue 3, a blue 4, or a blue 5.
   - If it is a blue 3, then this would be a _Chop-Focus Delayed Play Clue_ through his own blue 2. That is legal.
   - If it is a blue 4, then this would be a _Critical Save_ on the blue 4.
   - If it is a blue 5, then it wouldn't make any sense, because blue 5 is not playable. Blue 5 is critical, but it must be saved with a rank 5 clue as a _5 Save_.
   - Thus, this can either be a _Chop-Focus Delayed Play Clue_ on the blue 3 or a _Critical Save_ on the blue 4.
1. Bob writes the _card note_ `Delayed Play: {b3}, Critical Save: {b4}` on his Slot 1 card.

- Note that before this clue, Bob was not able to play the 2 in his hand, because it could have been the yellow 2 (which is not playable).
- This blue clue "filled in" his 2 to be the blue 2, so now Bob can go ahead and play it.
- However, this does **not** make the clue a _Play Clue_. Since it was focused on Slot 1, it is first and foremost a potential _Save Clue_. The clue also happened to make the blue 2 playable as a side effect. (Blue 2 was not the focus of the clue.)

```
Firework Stacks: Red 5, Yellow 0, Green 2, White 2, Blue 1
Discard pile: Blue 3, Blue 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
  
Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Color: Blue], Clue this turn: Color Blue, Note: "Good Touch: {b4, b5}"
  Slot 1: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Save or Play, Note: "Delayed Play: {b3}, Critical Save: {b4}"
  Slot 0: Clued: Yes (re-clued), Clues[Color: Blue, Rank: 2], Clue this turn: Color Blue, Note: "2 Save: {b2}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```
