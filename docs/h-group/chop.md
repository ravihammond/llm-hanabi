# The Chop

- In Hanabi, players discard cards from their hand to generate clues for the team. But which card should they discard?
- The rightmost **unclued card** in a player's hand is called their "chop" card.
  - This is a metaphor of a card being "on the chopping block".
- More formally, a player's chop is **the next unclued card that they would discard if they had nothing else to do**.
- When a player needs to discard, they should discard their chop card. This way, **everyone discards in a predictable way**.

### Trash Before Chop

- There is one important discard convention that goes along with the chop: **trash before chop**.
- If a player has a clued card that is known to be useless/trash, then they will **discard the trash/useless card first**, before discarding their chop.
- However, that trash/useless card does **not** count as the chop. Their chop remains the rightmost unclued card.

## Without Clues

- In the example below:
  - Alice's chop card is the red 5 (on Slot 0).
  - Bob's chop card is the red 3 (on Slot 0).

```
Alice (Player 0):
  Slot 4: Card: Yellow 3, Clued: No
  Slot 3: Card: Blue 1, Clued: No
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: Green 1, Clued: No
  Slot 0: Card: Red 5, Clued: No, Info: Chop position

Bob (Player 1):
  Slot 4: Card: Green 5, Clued: No
  Slot 3: Card: Red 2, Clued: No
  Slot 2: Card: Blue 4, Clued: No
  Slot 1: Card: Blue 3, Clued: No
  Slot 0: Card: Red 3, Clued: No, Info: Chop position
```

## With Clues

- In the example below:
  - Alice's chop card is the blue 4 (on Slot 1), because Slot 0 is already clued.
  - Bob's chop card is the blue 3 (on Slot 3), because Slots 2, 1, and 0 are already clued.

```
Alice (Player 0):
  Slot 4: Card: Red 2, Clued: No
  Slot 3: Card: Red 3, Clued: No
  Slot 2: Card: Red 3, Clued: No
  Slot 1: Card: Blue 4, Clued: No, Info: Chop position
  Slot 0: Card: Red 5, Clued: Yes 

Bob (Player 1):
  Slot 4: Card: Blue 4, Clued: No
  Slot 3: Card: Blue 3, Clued: No, Info: Chop position
  Slot 2: Card: Green 3, Clued: Yes
  Slot 1: Card: Green 4, Clued: Yes
  Slot 0: Card: Green 5, Clued: Yes
```

## The Chop (Question 1)

### Question

- What slot is Alice's chop?

```
Alice (Player 0):
  Slot 4: Card: Blue 5, Clued: No
  Slot 3: Card: Yellow 1, Clued: No
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: Yellow 3, Clued: No
  Slot 0: Card: Green 1, Clued: No
```

### Solution

- Slot 0, the green 1 (because no cards have clues on them).

```
Alice (Player 0):
  Slot 4: Card: Blue 5, Clued: No
  Slot 3: Card: Yellow 1, Clued: No
  Slot 2: Card: Yellow 2, Clued: No
  Slot 1: Card: Yellow 3, Clued: No
  Slot 0: Card: Green 1, Clued: No, Info: Chop position
```

## The Chop (Question 2)

### Question

- What slot is Alice's chop?

```
Alice (Player 0):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: Blue 3, Clued: No
  Slot 2: Card: Green 2, Clued: Yes
  Slot 1: Card: White 4, Clued: Yes
  Slot 0: Card: Blue 1, Clued: Yes
```

### Solution

- Slot 3, the blue 3 (because Slots 2, 1, and 0 have clues on them).

```
Alice (Player 0):
  Slot 4: Card: Yellow 2, Clued: No
  Slot 3: Card: Blue 3, Clued: No, Info: Chop position
  Slot 2: Card: Green 2, Clued: Yes
  Slot 1: Card: White 4, Clued: Yes
  Slot 0: Card: Blue 1, Clued: Yes
```

## The Chop (Question 3)

### Question

- What slot is Alice's chop?

```
Alice (Player 0):
  Slot 4: Card: Yellow 1, Clued: No
  Slot 3: Card: Red 3, Clued: Yes
  Slot 2: Card: Blue 2, Clued: No
  Slot 1: Card: Red 4, Clued: Yes
  Slot 0: Card: Red 5, Clued: Yes
```

### Solution

- Slot 2, the blue 2 (because Slots 1 and 0 have clues on them).

```
Alice (Player 0):
  Slot 4: Card: Yellow 1, Clued: No
  Slot 3: Card: Red 3, Clued: Yes
  Slot 2: Card: Blue 2, Clued: No, Info: Chop position
  Slot 1: Card: Red 4, Clued: Yes
  Slot 0: Card: Red 5, Clued: Yes
```

## The Chop (Question 4)

### Question

- What slot is Alice's chop?

```
Alice (Player 0):
  Slot 4: Card: Green 4, Clued: Yes
  Slot 3: Card: White 3, Clued: Yes
  Slot 2: Card: White 4, Clued: Yes
  Slot 1: Card: Green 5, Clued: Yes
  Slot 0: Card: Blue 5, Clued: Yes
```

### Solution

- This is a trick question. Alice **does not have a chop**, because all of her cards are clued. Alice is **not allowed to discard**.

```
Alice (Player 0):
  Slot 4: Card: Green 4, Clued: Yes
  Slot 3: Card: White 3, Clued: Yes
  Slot 2: Card: White 4, Clued: Yes
  Slot 1: Card: Green 5, Clued: Yes
  Slot 0: Card: Blue 5, Clued: Yes
```
