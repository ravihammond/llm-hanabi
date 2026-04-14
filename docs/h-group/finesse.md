# The Finesse

- Prompts and finesses are the two special efficiency moves used to get multiple cards played from one clue.
- This file covers the _Finesse_.
- Normally, players play cards that have been clued by someone else on the team.
- However, it is also possible to tell a player to blind-play a card without any clues on it at all.
- In the example below:
  - Bob has no clued cards in his hand.
  - Alice clues red to Cathy, touching a red 4. This must be a _Play Clue_ on the red 4.
  - Bob sees that the red 4 is currently unplayable. Assuming Alice is not making a mistake, this clue implies that someone has the red 3.
  - Bob does not see a red 3 clued in anyone else's hand. So, Alice must be promising him that he has a red 3.
  - Normally, this would indicate a _Prompt_. But Bob does not have any red cards and Bob does not have any 3's. So where is the red 3?
  - Bob knows that this must be a _Finesse_ - he is promised that his leftmost unclued card, Slot 4, is the red 3.
  - Bob blind-plays his Slot 4 card, and it is the red 3.
  - Cathy sees the blind-play happen immediately after this red clue, so she knows that she must have the connecting red card, the red 4.
  - Cathy plays the red 4.

```
Firework Stacks: Red 2, Yellow 2, Green 2, White 2, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 3, Clued: No, Finessed Card, Info: Finesse position
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play, Note: "Play: {r4}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Prompts > Finesses

- **_Prompts_ always take precedence over _Finesses_**.
- This means that if Alice has to decide between:
  1. playing a card in her hand with a red clue on it, and
  1. blind-playing a potential red card from her _Finesse Position_
- Then Alice should always do #1.

### Finesse Urgency

- When a _Finesse_ occurs, it causes temporary information desynchronization.
- For example, in the previous scenario, if Bob discarded instead of blind-played, Cathy would go on to think that she had the red 3. But she really doesn't have the red 3, which means that information is not synchronized throughout the team.
- For this reason, blind-playing a card into a _Finesse_ is very important - by doing so, it resynchronizes all of the information. So, **if a player is _Finessed_, they should usually blind-play the card immediately**, even if they have other important cards to play or some good clue to give.

### Finesse Position

- We define the _Finesse Position_ as the slot that a player's leftmost unclued card is in.
- A player's _Finesse Position_ can move around, and if it does, it is still possible to _Finesse_ them.
- In the example below:
  - Alice clues Cathy red, which touches two red cards on Slot 3 and Slot 2.
  - Cathy assumes that the Slot 3 card is a red 1.
  - Next, Bob clues Donald blue, which touches a blue 2.
  - Now, it is Cathy's turn. Cathy knows that she must have the blue 1 and that Bob is trying to perform a _Finesse_.
  - Blind-playing the blue 1 is more important than playing the red 1.
  - Normally, Cathy's _Finesse Position_ would be her leftmost card. However, since Cathy's Slot 3 and Slot 2 cards are already clued, her _Finesse Position_ card has shifted down to Slot 1. Thus, Cathy must blind-play the blue 1 from Slot 1.

```
Firework Stacks: Red 0, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):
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
  Slot 3: Clued: Yes, Clues[Color: Red], Note: "Play: {r1}"
  Slot 2: Clued: Yes, Clues[Color: Red]
  Slot 1: Clued: No, Finessed Card, Info: Finesse position, Note: "Finesse: {b1}"
  Slot 0: Clued: No

Donald (Player 3):
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Delayed Play: {b2}"
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Finessed Cards

- Even though _Finessed_ cards are unclued, you can think of them as having an invisible clue on them. (Because they are already "gotten".)
- Thus, if a clue touches a _Finessed_ card and some other card that did not have a clue on it, then the focus of the clue would be on the other card.
- In other words, a _Finessed_ card does not count as a newly introduced card for focus purposes, because the focus of a clue is always on the "new" card introduced.

## The Finesse (Question 1)

### Question

- Enumerate the 5 legal clues that Alice can give right now, along with their clue names.
- What is the best clue?

```
Firework Stacks: Red 0, Yellow 1, Green 2, White 1, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 1, Clued: No
  Slot 3: Card: Yellow 5, Clued: Yes
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Green 5, Clued: Yes
  Slot 0: Card: Red 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: White 4, Clued: No
  Slot 3: Card: Yellow 2, Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Green 4, Clued: Yes
  Slot 0: Card: White 3, Clued: Yes
```

### Solution

1. Alice can clue blue to Bob, touching the blue 1 as a _Play Clue_.
1. Alice can clue number 1 to Bob, touching the blue 1 as a _Play Clue_.
1. Alice can clue yellow to Cathy, touching the yellow 2 as a _Play Clue_.
1. Alice can clue blue to Cathy, touching the blue 2 as a _Finesse_ on the blue 1.
1. Alice can clue number 2 to Cathy, touching the yellow 2 and the blue 2 as a _2 Save_.

The best clue is the _Finesse_ because it gets two cards played right now. (The team can give a _Play Clue_ to the yellow 2 later on.)

```
Firework Stacks: Red 0, Yellow 1, Green 2, White 1, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 1, Clued: No, Finessed Card, Info: Finesse position, Note: "Finesse: {b1}"
  Slot 3: Card: Yellow 5, Clued: Yes
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Green 5, Clued: Yes
  Slot 0: Card: Red 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: White 4, Clued: No
  Slot 3: Card: Yellow 2, Clued: No
  Slot 2: Card: Blue 2, Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Delayed Play: {b2}"
  Slot 1: Card: Green 4, Clued: Yes
  Slot 0: Card: White 3, Clued: Yes
```

## The Finesse (Question 2)

### Question

- Alice clues yellow to Cathy, touching a yellow 4 as a _Play Clue_.
- From Bob's perspective, is this a _Finesse_? Why or why not?

```
Firework Stacks: Red 0, Yellow 2, Green 2, White 4, Blue 4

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
  Slot 1: Clued: Yes, Clues[Rank: 3]
  Slot 0: Clued: Yes, Clues[Rank: 5]

Cathy (Player 2):
  Slot 4: Card: Yellow 4, Clued: Yes, Focus Card, Clues[Color: Yellow], Clue this turn: Color Yellow, Clue Type: Play
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- No, it is not a _Finesse_.
- Bob has a clued 3 in his hand, which could be the yellow 3. Therefore, this could be a _Prompt_ on Bob.
- Bob knows that _Prompts_ take precedence over _Finesses_. Since a _Prompt_ is possible, it cannot be a _Finesse_.

```
Firework Stacks: Red 0, Yellow 2, Green 2, White 4, Blue 4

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
  Slot 1: Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {y3}, Prompt Status: Current"
  Slot 0: Clued: Yes, Clues[Rank: 5]

Cathy (Player 2):
  Slot 4: Card: Yellow 4, Clued: Yes, Focus Card, Clues[Color: Yellow], Clue this turn: Color Yellow, Clue Type: Play, Note: "Delayed Play: {y4}"
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```
