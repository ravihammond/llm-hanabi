# Other General Strategy

- In general, players can use the three main principles to guide their actions:
  - _Good Touch Principle_
  - _Save Principle_
  - _Minimum Clue Value Principle_
- But besides that, here are some other things that you should get in the habit of thinking about.

### Check Team Chops

- The first thing you should do on your turn is to **look at the chop cards of everyone on the team**.
- Are there any cards on chop that need to be saved (or played)? If so, do you have to do it, or can someone else do it?
  - If no-one else can do it, then you need to give the _Save Clue_ (or _Play Clue_), even if you have a card to play.
  - If someone else can do it, would it be better for you to save the card, or for them? If they have a card to play and you do not have a card to play, then it is better teamwork for you to save the card.

### Give _Play Clues_ Over _Save Clues_

- If a player could be given a _Play Clue_ **or** a _Save Clue_, then just give them a _Play Clue_.
- There's no need to save a card now if you can preoccupy the player with playing a card!

### Prefer Color Clues

- In general, if you have a choice, **color clues should be given over rank clues**. This is because color clues are usually more specific, telling the player the exact identity of the card.
- Of course, don't be afraid to disregard this advice and use rank clues if it "gets" additional cards or it helps to "fill in" other cards in the hand.

### Discard Without Fear

- **Don't be afraid of discarding**. If you discard something important, it won't be your fault - it is your teammates' responsibility to save any important cards.

## Other General Strategy (Question 1)

### Question

- It is Alice's turn and she has a yellow 2 to play.
- Cathy has a critical blue 5 on chop.
- Should Alice play the yellow 2 or save Cathy's blue 5?

```
Firework Stacks: Red 0, Yellow 1, Green 0, White 3, Blue 1
Discard pile: Green 3, Green 4, White 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Card: Yellow 2, Clued: Yes, Clues[Color: Yellow, Rank: 2], Note: "Play: {y2}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 2, Clued: No
  Slot 3: Card: Blue 1, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Yellow 1, Clued: No
  Slot 0: Card: White 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Yellow 5, Clued: No
  Slot 0: Card: Blue 5, Clued: No
```

### Solution

- Alice has a playable card and Bob doesn't have anything to do.
- Thus, it would be bad teamwork for Alice to save Cathy's blue 5.
- Alice should play the yellow 2 and let Bob handle saving Cathy's blue 5.

```
Firework Stacks: Red 0, Yellow 1, Green 0, White 3, Blue 1
Discard pile: Green 3, Green 4, White 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Card: Yellow 2, Clued: Yes, Clues[Color: Yellow, Rank: 2], Note: "Play: {y2}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 2, Clued: No
  Slot 3: Card: Blue 1, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Yellow 1, Clued: No
  Slot 0: Card: White 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: Yellow 5, Clued: No
  Slot 0: Card: Blue 5, Clued: No
```

## Other General Strategy (Question 2)

### Question

- It is the _Early Game_.
- Enumerate all of the legal clues that Alice can give.
- Of these possibilities, what clue should Alice give?

```
[Early Game]

Firework Stacks: Red 1, Yellow 2, Green 2, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 2]

Bob (Player 1):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: Green 2, Clued: No
  Slot 0: Card: Blue 4, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Green 3, Clued: No
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: Red 5, Clued: No
```

### Solution

- Alice can clue green to Cathy as a _Play Clue_ on the green 3.
- Alice can clue rank 5 to Cathy as a _5 Save_ on the red 5.
- It makes more sense for Alice to give the _Play Clue_ instead of the _Save Clue_, since Cathy won't be discarding anything on her turn if she is preoccupied with playing a card.

```
[Early Game]

Firework Stacks: Red 1, Yellow 2, Green 2, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 2]

Bob (Player 1):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Red 1, Clued: No
  Slot 1: Card: Green 2, Clued: No
  Slot 0: Card: Blue 4, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Green 3, Clued: Yes, Focus Card, Clues[Color: Green], Clue this turn: Color Green, Clue Type: Play, Note: "Play: {g3}"
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: Red 5, Clued: No
```

## Other General Strategy (Question 3)

### Question

- Enumerate all of the legal clues that Alice can give.
- Of these possibilities, what clue should Alice give?

```
Firework Stacks: Red 3, Yellow 1, Green 3, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 3, Clued: No
  Slot 3: Card: Red 2, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: Red 1, Clued: No
  Slot 0: Card: Blue 5, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Yellow 2, Clued: Yes
  Slot 2: Card: White 4, Clued: No
  Slot 1: Card: Red 3, Clued: No
  Slot 0: Card: White 1, Clued: No
```

### Solution

- Alice can clue yellow to Bob as a _Play Clue_ on the yellow 3 (through Cathy's yellow 2).
- Alice can clue rank 3 to Bob as a _Play Clue_ on the yellow 3 (through Cathy's yellow 2).
- Alice can clue rank 5 to Bob as a _5 Save_ on the blue 5.
- Normally, Alice would prefer to give a _Play Clue_ over a _Save Clue_. However, in this case, her _Play Clue_ would be a _Delayed Play Clue_, because Bob would not be able to play the card yet. (Bob would have to wait for Cathy to play the yellow 2.)
- So, if Alice gave a _Play Clue_ to the yellow 3, then Bob might have nothing to do and might discard the critical blue 5. This means that Alice must perform some other action.
- Thus, Alice should clue rank 5 to Bob as a _5 Save_.

```
Firework Stacks: Red 3, Yellow 1, Green 3, White 3, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 3, Clued: No
  Slot 3: Card: Red 2, Clued: No
  Slot 2: Card: Green 2, Clued: No
  Slot 1: Card: Red 1, Clued: No
  Slot 0: Card: Blue 5, Clued: Yes, Focus Card, Clues[Rank: 5], Clue this turn: Rank 5, Clue Type: 5 Save, Note: "5 Save: {r5, y5, g5, w5, b5}"

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Yellow 2, Clued: Yes
  Slot 2: Card: White 4, Clued: No
  Slot 1: Card: Red 3, Clued: No
  Slot 0: Card: White 1, Clued: No
```

## Other General Strategy (Question 4)

### Question

- Enumerate all of the legal clues that Alice can give.
- Of these possibilities, what clue should Alice give?

```
Firework Stacks: Red 4, Yellow 1, Green 4, White 1, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Blue 2, Clued: No
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: White 1, Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Alice can clue blue to Bob as a _Play Clue_ on the blue 2.
  - If she did that, Bob would write a _card note_ of `Play: {b2}`.
- Alice can clue rank 2 to Bob as a _Play Clue_ on the blue 2.
  - If she did that, Bob would write a _card note_ of `Play: {y2, b2, w2}`.
- By default, Alice knows that color clues should be preferred over rank clues. Specifically, in this situation, Alice knows that a blue clue will communicate the exact identity of the card, while a rank clue would communicate three different possibilities.
- Thus, Alice should give a blue clue to Bob.

```
Firework Stacks: Red 4, Yellow 1, Green 4, White 1, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 3, Clued: No
  Slot 3: Card: Blue 2, Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Play: {b2}"
  Slot 2: Card: Yellow 1, Clued: No
  Slot 1: Card: White 1, Clued: No
  Slot 0: Card: White 1, Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Other General Strategy (Question 5)

### Question

- Enumerate all of the legal clues that Alice can give.
- Of these possibilities, what clue should Alice give?

```
Firework Stacks: Red 5, Yellow 0, Green 2, White 1, Blue 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Blue 4, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: Yellow 3, Clued: No
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Alice can clue green to Bob as a _Play Clue_ on the green 3.
  - This would "get" one card.
- Alice can clue rank 3 to Bob as a _Play Clue_ on the green 3.
  - This would "get" two cards. (Bob would play the green 3 and hold on to the yellow 3 for later.)
- Alice knows that normally, color clues are preferred to rank clues. But that's only when the color clue and the rank clue are more or less "the same". Here, it is much better to get two cards than to get one card, so Alice should clue rank 3.

```
Firework Stacks: Red 5, Yellow 0, Green 2, White 1, Blue 4

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 5, Clued: No
  Slot 3: Card: Blue 4, Clued: No
  Slot 2: Card: Green 3, Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3, Clue Type: Play, Note: "Play: {g3}"
  Slot 1: Card: Yellow 3, Clued: Yes, Clues[Rank: 3], Clue this turn: Rank 3, Note: "Good Touch: {y3, w3}"
  Slot 0: Card: Red 1, Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```
