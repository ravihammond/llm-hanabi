# Good Touch Principle (GTP)

For HSM action classification, focus Bad Touch and side Bad Touch are distinct.
The focused card must itself have a valid, non-redundant Play or Save meaning.
A newly touched side card must have a supported future-play explanation or be
known Trash. Save Principle can override unavoidable side Bad Touch for an
urgent focus, but it cannot override a Bad Touch on the focus itself.

- When cluing cards, we follow _Good Touch Principle_ - **we only touch cards that will eventually be played**.
  - It would be a _Bad Touch_ if someone touched a card that was already played on the stacks or was already clued in someone else's hand.
- _Good Touch Principle_ is a powerful building block for logic and reasoning. If everyone only touches good cards, then players can greatly narrow down the possibilities for the clued cards in their hand!

## What Counts as Trash

- Trash is a property of a card.
- A card is considered trash if it can never play on the stacks or if another card is independently promised to supply its useful copy. That promise does not make the promised card itself Trash.
- Since we play with _Good Touch Principle_, we intentionally avoid touching trash cards.
- In rare cases, it can be possible for a card to be both _playable_ and trash at the same time.

An identity ruled out by a card's own meaning is not automatically Trash. For
example, learning that an unknown yellow card is Y3 through a _Prompt_ does
not make Y5 useless. The same rule applies when a _Play Clue_ or _Finesse_
identifies the card. Y1 can still be Trash because it has already played, and
Y4 can be redundant because another card is independently promised as Y4.

The HSM applies this uniformly by comparing an ordinary copy with an additional
useful copy after omitting the target card's own convention restrictions.
Other cards' promises and literal knowledge remain in force. A duplicate
deduction holds only when no surviving comparison allows an additional useful
copy. These comparisons do not change literal Grounded knowledge or the card's
actual positive meaning; the full mechanics are in the
[runtime contract](../reference/h-group-runtime-contract.md#batched-capacitated-grounding).

**A unique useful focus with Trash side cards:**

A clue can follow _Good Touch Principle_ when the receiver can infer exactly
one useful identity for an unambiguous focus and every other touched card is
Trash. All interpretations compatible with the receiver's knowledge must agree
on that identity and focused card. The giver seeing the cards is not enough.
The focus must still have a valid Play or Save meaning.

For example, with G1 already played, Cathy receives a rank-2 clue focused on
her G2. R2, Y2, and W2 have also played, and Donald has an independently
promised B2. Cathy can therefore identify G2 as the only useful identity.
The focus reserves that useful copy, so a touched side card is Trash even if
it could also be G2.
This also permits touching two actual G2s: the focused copy keeps its Play
meaning, and the other copy is redundant. Already-played cards, cards blocked
by exhausted lower ranks, and independently promised duplicates all contribute
to the same Trash calculation.

Grounded knowledge retains physical possibilities. For a side R2 with the
following grounded possibilities, its notes are:

```text
Card 2 (R2):
  Grounded: R2,Y2,G2,W2
  Trash: R2,Y2,G2,W2
```

There is no additional trash-status label. This exception does not permit
ordinary duplicate touches, such as the two G3s in Question 4: the receiver
still has multiple useful identities compatible with those clues.

- In the example below:
  - Alice wants to give a _Play Clue_ to the red 2.
  - Alice has a choice between cluing red and cluing rank 2.
  - If she clues rank 2, it would uniquely touch the red 2 on Slot 4.
  - If she clues red, then it would touch Slot 4, Slot 3, and Slot 2. This clue would violate _Good Touch Principle_, since the red 4's would be duplicated in Bob's hand.
  - Thus, the correct clue for Alice to give is rank 2.

```
[Correct]

Firework Stacks: Red 1, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 2, Clued: Yes, Focus Card, Clues[Rank: 2], Clue this turn: Rank 2, Clue Type: Play, Note: "Play: {r2}"
  Slot 3: Card: Red 4, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

```
[Illegal!]

Firework Stacks: Red 1, Yellow 0, Green 0, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: Red 2, Clued: Yes, Focus Card, Clues[Color: Red], Clue this turn: Color Red, Clue Type: Play, Note: "Play: {r2}"
  Slot 3: Card: Red 4, Clued: Yes, Clues[Color: Red], Clue this turn: Color Red, Note: "Good Touch: {r3, r4, r5}", Info: Duplicate card
  Slot 2: Card: Red 4, Clued: Yes, Clues[Color: Red], Clue this turn: Color Red, Note: "Good Touch: {r3, r4, r5}", Info: Duplicate card
  Slot 1: Clued: No
  Slot 0: Clued: No
```

- In the example below:
  - Alice has an unknown white card in her hand.
  - Alice can see that the white stack is played up to white 4. The only other useful white card left is the white 5.
  - Alice also knows that according to _Good Touch Principle_, every clued card will eventually be played.
  - Thus, by process of elimination, she can reason that the unknown white card in her hand must be white 5, and she can immediately play it.

```
Firework Stacks: Red 3, Yellow 2, Green 2, White 4, Blue 2

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: White]
  Slot 0: Clued: No

--- From Good Touch Principle: ---

Alice (Player 0):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: Yes, Clues[Color: White], Note: "Good Touch: {w5}"
  Slot 0: Clued: No
```

- In the example below:
  - In the middle of a game, Alice clues yellow to Bob, touching Slot 3 and Slot 2.
  - The focus of the clue is on Slot 3. This must be a _Play Clue_, so Bob marks his Slot 3 card as a yellow 3.
  - Slot 2 was also touched by the clue, but it was not the focus. From _Good Touch Principle_, Bob knows that it must be playable in the future.
  - Therefore, Bob marks his Slot 2 card as either yellow 4 or yellow 5.

```
Firework Stacks: Red 1, Yellow 2, Green 0, White 0, Blue 1

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Clued: No
  Slot 3: Clued: Yes, Focus Card, Clues[Color: Yellow], Clue this turn: Color Yellow, Clue Type: Play, Note: "Play: {y3}"
  Slot 2: Clued: Yes, Clues[Color: Yellow], Clue this turn: Color Yellow, Note: "Good Touch: {y4, y5}"
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Good Touch Principle (Question 1)

### Question

- What action should Alice perform?

```
Firework Stacks: Red 1, Yellow 4, Green 5, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Blue 2, Clued: No
  Slot 0: Card: Blue 3, Clued: No

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

### Solution

- Alice needs to give a _Play Clue_ to Bob's blue 3 before it is discarded.
- If Alice clues blue, then it would focus the blue 3, but the blue 2 would be duplicated (because it is already played on the stacks).
- If Alice clues rank 3, then it would focus the blue 3, but it would also touch the red 3. The red 3 is useful to the team in the future, so this is a good thing.
- Thus, Alice should clue rank 3 to Bob.

```
Firework Stacks: Red 1, Yellow 4, Green 5, White 1, Blue 2

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: Red 3, Clued: Yes, Clues[Rank: 3], Clue this turn: Rank 3, Note: "Good Touch: {r3, w3}"
  Slot 2: Card: Green 1, Clued: No
  Slot 1: Card: Blue 2, Clued: No
  Slot 0: Card: Red 3, Clued: Yes, Focus Card, Clues[Rank: 3], Clue this turn: Rank 3, Clue Type: Play, Note: "Play: {b3}"

Cathy (Player 2):
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No
```

## Good Touch Principle (Question 2)

### Question

- What action should Alice perform?
- If Alice should give a clue, what _card note_ will be written on the focused card? (Be specific.)

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 3, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Red 2, Clued: No

Cathy (Player 2):
  Slot 4: Card: Green 2, Clued: No
  Slot 3: Card: White 2, Clued: No
  Slot 2: Card: Red 3, Clued: Yes
  Slot 1: Card: Red 4, Clued: Yes
  Slot 0: Card: Green 3, Clued: Yes
```

### Solution

- Alice needs to give a _Play Clue_ to Bob's red 2 before it is discarded.
- If Alice clues red, then it would focus the red 2, but the red 4 would be duplicated (because it is already clued in Cathy's hand).
- If Alice clues rank 2, then it would only touch the red 2.
- Thus, Alice should clue rank 2 to Bob.
- Bob will write a _card note_ with the following identities:
  - red 2 (as a _Play Clue_)
  - yellow 2 (as a _2 Save_)
- (Bob knows that it cannot be a _2 Save_ on a green 2 because that card is present in Cathy's hand and it is not on chop yet.)

```
Firework Stacks: Red 1, Yellow 0, Green 0, White 3, Blue 3

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 1, Clued: No
  Slot 3: Card: White 5, Clued: No
  Slot 2: Card: Red 4, Clued: No
  Slot 1: Card: Blue 1, Clued: No
  Slot 0: Card: Red 2, Clued: Yes, Focus Card, Clues[Rank: 2], Note: "Play: {r2}, 2 Save: {y2}"

Cathy (Player 2):
  Slot 4: Card: Green 2, Clued: No
  Slot 3: Card: White 2, Clued: No
  Slot 2: Card: Red 3, Clued: Yes
  Slot 1: Card: Red 4, Clued: Yes
  Slot 0: Card: Green 3, Clued: Yes
```

## Good Touch Principle (Question 3)

### Question

- Alice has a clued 2 in her hand of an unknown color. (It was _2 Saved_ earlier on in the game.)
- What action should Alice perform?
- If Alice should give a clue, what card note will be written on the focused card?

```
Firework Stacks: Red 0, Yellow 1, Green 1, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: Yes, Clues[Rank: 2]

Bob (Player 1):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Blue 3, Clued: No
  Slot 1: Card: White 5, Clued: No
  Slot 0: Card: White 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Blue 5, Clued: No
  Slot 2: Card: Blue 4, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Green 3, Clued: No
```

### Solution

- Alice could clue yellow to Bob or clue rank 2 to Bob. Either clue would be a _Play Clue_ on the yellow 2.
- However, it is possible that Alice's clued 2 is a yellow 2. If it is, then Alice would be violating _Good Touch Principle_ and would be wasting a clue.
- Thus, it is not Alice's responsibility to clue the yellow 2. Someone else on the team will take care of that. Alice should discard, since there are no other clues to give.

```
Firework Stacks: Red 0, Yellow 1, Green 1, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No, Info: Discard action
  Slot 0: Clued: Yes, Clues[Rank: 2], Note: "2 Save: {y2}"

Bob (Player 1):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: White 3, Clued: No
  Slot 2: Card: Blue 3, Clued: No
  Slot 1: Card: White 5, Clued: No
  Slot 0: Card: White 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Blue 5, Clued: No
  Slot 2: Card: Blue 4, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Green 3, Clued: No
```

## Good Touch Principle (Question 4)

### Question

- Green 3 needs to be played on the stacks.
- What action should Alice perform?
- If Alice should give a clue, what card note will be written on the focused card?

```
Firework Stacks: Red 0, Yellow 0, Green 2, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No

Bob (Player 1):
  Slot 4: Card: White 3, Clued: No
  Slot 3: Card: Red 2, Clued: No
  Slot 2: Card: Green 3, Clued: No
  Slot 1: Card: White 4, Clued: No
  Slot 0: Card: Green 3, Clued: No

Cathy (Player 2):
  Slot 4: Card: Red 5, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Yellow 4, Clued: No
  Slot 1: Card: Yellow 2, Clued: No
  Slot 0: Card: Green 1, Clued: No
```

### Solution

- Both a color and rank clue would duplicate the green 3 and violate _Good Touch Principle_.
- Thus, Alice should wait patiently for Bob to discard the green 3. Once the first copy of the green 3 is discarded, the team can clue the remaining green 3.
- Since there are no legal clues to give, Alice must discard.

```
Firework Stacks: Red 0, Yellow 0, Green 2, White 0, Blue 0

Alice (Player 0):  [Clue Giver]
  Slot 4: Clued: No
  Slot 3: Clued: No
  Slot 2: Clued: No
  Slot 1: Clued: No
  Slot 0: Clued: No, Info: Discard action

Bob (Player 1):
  Slot 4: Card: White 3, Clued: No
  Slot 3: Card: Red 2, Clued: No
  Slot 2: Card: Green 3, Clued: No, Info: Duplicate card
  Slot 1: Card: White 4, Clued: No
  Slot 0: Card: Green 3, Clued: No, Info: Duplicate card

Cathy (Player 2):
  Slot 4: Card: Red 5, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Yellow 4, Clued: No
  Slot 1: Card: Yellow 2, Clued: No
  Slot 0: Card: Green 1, Clued: No
```
