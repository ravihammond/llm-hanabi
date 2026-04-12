# The 5 Save

- In our group, clues **always** have a specific meaning. Players are **only** allowed to give _Play Clues_ and _Save Clues_.
- This file covers one specific type of _Save Clue_.
- _Save Clues_ **can only be given to cards on chop**.
  - So, if a clue is focused on a non-chop card, then it must be a _Play Clue_ instead.
- In Hanabi, there is only one copy of each 5. So, we need to stop players from discarding them.
- Thus, 5's are one of the specific card types that the team must save.
- We agree that 5's must be saved with **a rank 5 clue**. This is called a _5 Save_.
- In the example below:
  - Alice clues Bob rank 5, which touches a single 5 on Slot 0.
  - Before this clue, Bob did not have any clued cards in his hand.
  - Since the clue was focused on his chop, Bob knows that this must be a _5 Save_ on the 5. It can be any 5 in the game.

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
  Slot 0: Clued: Yes, Focus Card, Clues[Rank: 5], Clue this turn: Rank 5, Clue Type: 5 Save, Note: "5 Save: {r5, y5, g5, w5, b5}"
```

## The 5 Save (Question 1)

### Question

- What action should Alice perform?

```
Firework Stacks: Red 1, Yellow 2, Green 0, White 1, Blue 1
Discard pile: Green 3

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: Yellow 5, Clued: No
  Slot 0: Card: Yellow 1, Clued: No

Cathy (Player 2):
  Slot 3: Card: Yellow 4, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: Green 3, Clued: Yes
  Slot 0: Card: Green 2, Clued: Yes

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Blue 5, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 3, Clued: No
```

### Solution

- Bob has one 5 in his hand. However, it is not on chop.
- Donald has two 5's in his hand. However, neither of them are on chop.
- Alice knows that you are **only allowed** to give _Save Clues_ to cards that are on chop.
- Thus, Alice has nothing to do and should discard.

```
Firework Stacks: Red 1, Yellow 2, Green 0, White 1, Blue 1
Discard pile: Green 3

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No, Info: Discard action

Bob (Player 1):
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: Yellow 5, Clued: No
  Slot 0: Card: Yellow 1, Clued: No, Info: Chop position

Cathy (Player 2):
  Slot 3: Card: Yellow 4, Clued: No
  Slot 2: Card: Green 4, Clued: No, Info: Chop position
  Slot 1: Card: Green 3, Clued: Yes
  Slot 0: Card: Green 2, Clued: Yes

Donald (Player 3):
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Blue 5, Clued: No
  Slot 1: Card: White 3, Clued: No
  Slot 0: Card: White 3, Clued: No, Info: Chop position
```

## The 5 Save (Question 2)

### Question

- List all of the legal actions that Alice can perform.
- What action should Alice perform?

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 2, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: White 5, Clued: No
  Slot 1: Card: Green 5, Clued: No
  Slot 0: Card: Yellow 2, Clued: No

Cathy (Player 2):
  Slot 3: Card: Red 4, Clued: No
  Slot 2: Card: Yellow 5, Clued: No
  Slot 1: Card: Blue 5, Clued: Yes
  Slot 0: Card: Yellow 2, Clued: Yes
```

### Solution

- Bob has a yellow 2 on chop, which would normally need to be saved. However, Cathy already has the other copy clued in her hand, so Bob's yellow 2 is trash and should be ignored.
- Bob also has two 5's, but neither of them are on chop, so they cannot be saved yet.
- Cathy has two 5's. One of them is already saved (i.e. has a clue on it), but one of them is not already saved and is on chop.
  - (Cathy's chop is Slot 2 because the cards on Slot 1 and Slot 0 have a clue on them.)
- Thus, the actions that Alice can perform are:
  - to save Cathy's 5
  - to discard
- But which is better? In this situation, either Alice or Bob can save the 5:
  - If Alice saves Cathy's 5, then Bob would discard a yellow 2 (which is trash).
  - If Alice discards, then she would discard an unknown card, and Bob would save Cathy's 5.
- Since discarding trash is better than discarding an unknown card, Alice should give the clue to let Bob discard.

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 2, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: White 5, Clued: No
  Slot 1: Card: Green 5, Clued: No
  Slot 0: Card: Yellow 2, Clued: No

Cathy (Player 2):
  Slot 3: Card: Red 4, Clued: No
  Slot 2: Card: Yellow 5, Clued: Yes, Focus Card, Clues[Rank: 5], Clue this turn: Rank 5, Clue Type: 5 Save
  Slot 1: Card: Blue 5, Clued: Yes (re-clued), Clues[Rank: 5], Clue this turn: Rank 5
  Slot 0: Card: Yellow 2, Clued: Yes
```
