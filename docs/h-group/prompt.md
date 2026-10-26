# The Prompt

- Prompts and finesses are the two special efficiency moves used to get multiple cards played from one clue.
- This file covers the _Prompt_.
- In the example below:
  - Bob has a clued red card in his hand, but the full identity of the card is still unknown to him. In this situation, he knows he is supposed to just keep the card in his hand and continue to discard unclued cards.
  - Alice clues red to Cathy, which touches a red 4. This must be a _Play Clue_ on the red 4.
  - Bob sees that red 4 is currently unplayable, since the red 3 is not played yet. Thus, this clue implies that someone has the red 3.
  - Bob does not see a red 3 clued in anyone else's hand. So, Alice must be promising him that his unknown red card is red 3 and that he can safely play it.

```
Firework Stacks: Red 2, Yellow 2, Green 2, White 2, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Card: Red 3, Clued: Yes, Clues[Color: Red], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Current"
  Slot 1: Clued: No
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play, Note: "Delayed Play: {r4}"
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- We call this move a _Prompt_ because it is "prompting" a player to play a card that they would have otherwise held on to for a while longer.
- In this way, clues can deliver messages to a different player than the person who actually received the clue.
- A card whose owner already knows to play it is an established play dependency. A later clue can depend on that play without assigning the card a new _Prompt_. What matters is the owner's knowledge before the later clue, not another player's ability to see the card.
- A prompted card can be waiting for an earlier connecting card to play. Its _Prompt_ note exists while waiting, but the note does not authorize a premature play. Only the appropriate current response is actionable, and one player's response does not impose an obligation on another player.
- If a player is _Prompted_ and there are multiple cards in the hand that the _Prompt_ could apply to, they should play the leftmost.
- In the example below:
  - Bob is _Prompted_ for a red 3 in the exact same way as the previous example.
  - Bob has two different cards clued as red in Slot 1 and Slot 0.
  - Since both cards are unknown to Bob, Bob should choose to play the Slot 1 card since it is the leftmost.

```
Firework Stacks: Red 2, Yellow 2, Green 2, White 2, Blue 2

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
  Slot 1: Card: Red 3, Clued: Yes, Clues[Color: Red], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Current"
  Slot 0: Clued: Yes, Clues[Color: Red], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Waiting, Good Touch: {r5}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play, Note: "Play: {r4}"
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- In the example below:
  - Bob has an unknown 3 in his hand.
  - Alice clues rank 4 to Bob, which touches a 4. It must be a _Play Clue_ on the 4.
  - There is no 4 that could possibly be playable right now. Thus, this must be a _Self-Prompt_, meaning that Bob's 3 must be either green 3 or blue 3.
  - Bob plays his 3, and it is blue 3. Thus, he knows that the 4 must connect and be a blue 4.

```
Firework Stacks: Red 1, Yellow 1, Green 2, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Focus Card, Clues[Rank: 4], Clue this turn: Rank 4, Clue Type: Play, Note: "Delayed Play: {g4, b4}"
  Slot 2: Clued: No
  Slot 1: Card: Blue 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {g3, b3}, Prompt Status: Current"
  Slot 0: Clued: No

--- After blue 3 plays: ---

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 4], Note: "Play: {b4}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- The _Prompt_ is a **promise** that the player has the connecting card. Therefore, if the leftmost card is not the correct one, the player should continue to play his clued cards (left to right) until the expected card is found. (It is the responsibility of the player giving the clue to ensure that all those previous cards will play successfully.)
- In the example below:
  - Bob has three separate unknown 3's in his hand.
  - Alice clues red to Cathy, which touches a red 4. This is a _Play Clue_ on the red 4.
  - Bob knows that he must have the red 3 and this is a _Prompt_. Bob plays his leftmost 3 from Slot 3.
  - However, after playing it, Bob sees that it is not the red 3 - it was the blue 3 (which played successfully). Bob now knows that the next-leftmost 3 must be the red 3 (on Slot 2).
  - Cathy can see the clued red 3 in Bob's hand. Thus, she knows from the _Good Touch Principle_ that her red card must be the red 4.
  - Cathy does something unrelated.
  - On his next turn, Bob tries to play his Slot 2 card as the red 3. However, after playing it, Bob sees that it was not the red 3 - it was the green 3 (which played successfully). Bob now knows that his final 3 must be the red 3 (on Slot 1).
  - On his next turn, Bob plays his Slot 1 card, and it is red 3.
  - Cathy can now finally play her red 4.

```
Firework Stacks: Red 2, Yellow 1, Green 2, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Card: Blue 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Current"
  Slot 2: Card: Green 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Waiting"
  Slot 1: Card: Red 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {r3}, Prompt Status: Waiting"
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Delayed Play, Note: "Delayed Play: {r4}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## The Prompt (Question 1)

### Question

- Bob has two unknown 2's previously clued in his hand.
- Cathy has an unknown 5 and an unknown 4 previously clued in her hand.
- Alice clues red to Cathy.
- What is Bob's interpretation of Alice's clue?

```
Firework Stacks: Red 1, Yellow 0, Green 3, White 5, Blue 0
Discard pile: Green 1, Green 4, Red 3, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 2]
  Slot 1: Clued: Yes, Clues[Rank: 2]
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Yellow 3, Clued: No
  Slot 2: Card: Red 3, Clued: Yes, Clues[Color: Red]
  Slot 1: Card: Green 4, Clued: Yes, Clues[Rank: 4]
  Slot 0: Card: Red 5, Clued: Yes (re-clued), Clues[Color: Red, Rank: 5]
```

### Solution

- Since the red 3 is in the trash, this is a _Critical Save_ on the red 3 (i.e. a _Save Clue_).
- Bob should therefore not react in any way.
- If the red 3 were not in the trash, then it would be a _Prompt_ on Bob's leftmost 2.

```
Firework Stacks: Red 1, Yellow 0, Green 3, White 5, Blue 0
Discard pile: Green 1, Green 4, Red 3, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: Yes, Clues[Rank: 2]
  Slot 1: Clued: Yes, Clues[Rank: 2]
  Slot 0: Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Yellow 3, Clued: No
  Slot 2: Card: Red 3, Clued: Yes, Clues[Color: Red], Note: "Critical Save: {r3}"
  Slot 1: Card: Green 4, Clued: Yes, Clues[Rank: 4]
  Slot 0: Card: Red 5, Clued: Yes (re-clued), Clues[Color: Red, Rank: 5]
```

## The Prompt (Question 2)

### Question

- Cathy has two unknown 3's in her hand.
- What are the two possible clues that Alice can give?
- Which one is better and why?

```
Firework Stacks: Red 1, Yellow 2, Green 1, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 4, Clued: No
  Slot 3: Card: Blue 4, Clued: No
  Slot 2: Card: White 1, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: White 4, Clued: No

Cathy (Player 2):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Yellow 3, Clued: Yes, Clues[Rank: 3]
  Slot 1: Card: Blue 3, Clued: Yes, Clues[Rank: 3]
  Slot 0: Card: White 5, Clued: Yes
```

### Solution

- First, Alice can clue yellow to Bob:
  - This would be a _Play Clue_ on the yellow 4, which would _Prompt_ Cathy.
  - Cathy would play her leftmost 3 and then stop.
- Second, Alice can also clue blue to Bob:
  - This would be a _Play Clue_ on the blue 4, which would _Prompt_ Cathy.
  - Cathy would try to play blue 3 from Slot 2. However, it would be yellow 3, which would successfully play.
  - Cathy would know that she is promised to have the blue 3, so she would go on to play her other 3 as the blue 3.
- The second clue is better than the first clue because it gets Cathy to play two cards instead of one.

```
Firework Stacks: Red 1, Yellow 2, Green 1, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Yellow 4, Clued: No
  Slot 3: Card: Blue 4, Clued: Yes, Focus Card, Clues[Color: Blue], Clue this turn: Color Blue, Clue Type: Play, Note: "Delayed Play: {b4}"
  Slot 2: Card: White 1, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: White 4, Clued: No

Cathy (Player 2):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: Red 1, Clued: No
  Slot 2: Card: Yellow 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {b3}, Prompt Status: Current"
  Slot 1: Card: Blue 3, Clued: Yes, Clues[Rank: 3], Info: Prompt card, Note: "Prompt: {b3}, Prompt Status: Waiting"
  Slot 0: Card: White 5, Clued: Yes
```

## The Prompt (Question 3)

### Question

- Cathy already has two white cards noted in her hand.
- Alice wants to straighten out those white cards before giving the later _Play Clue_ she has in mind.
- What clue should Alice give?

```
Firework Stacks: Red 0, Yellow 0, Green 1, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 1, Clued: No
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Red 5, Clued: Yes

Cathy (Player 2):
  Slot 4: Card: Green 4, Clued: No
  Slot 3: Card: Blue 1, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Clued: Yes, Clues[Color: White, Rank: 3], Note: "Prompt: {w3}"
  Slot 0: Clued: Yes, Clues[Color: White, Rank: 2], Note: "Prompt: {w2}"
```

### Solution

- Cathy currently has white clues on her Slot 1 and Slot 0 cards.
- Alice would like to attempt to give a _Play Clue_ to the white 4 in Bob's hand either by cluing white or by cluing rank 4. Both clues would focus the white 4.
- However, this would signal a Prompt to Cathy, and she would play her white cards from left to right. That means that the white 3 would misplay from slot 1.
- Thus, Alice should not give that later _Play Clue_ yet.
- Instead, Alice can clue rank 3 to Cathy. This focuses the white 3 as a _Self-Prompt_.
- After that, Alice can give a _Play Clue_ to the white 4 without any problems.
- Note that normally, players are not supposed to give _Tempo Clues_, because they do not meet _Minimum Clue Value Principle_. But here, Alice has a very good reason to give a _Tempo Clue_ - Cathy's cards are "out of order". So, it is okay to break the rule.

```
Firework Stacks: Red 0, Yellow 0, Green 1, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Blue 1, Clued: No
  Slot 3: Card: White 4, Clued: No
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Red 5, Clued: Yes, Clues[Rank: 5]

Cathy (Player 2):
  Slot 4: Card: Green 4, Clued: No
  Slot 3: Card: Blue 1, Clued: No
  Slot 2: Card: Green 4, Clued: No
  Slot 1: Card: White 3, Clued: Yes (re-clued), Focus Card, Clues[Color: White, Rank: 3], Clue this turn: Rank 3, Clue Type: Play, Note: "Play: {w3}"
  Slot 0: Card: White 2, Clued: Yes, Clues[Color: White], Info: Prompt card, Note: "Prompt: {w2}, Prompt Status: Current"
```
