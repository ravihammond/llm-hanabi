PLAYER_SYSTEM_MESSAGE = "You are playing the card game Hanabi, the 2 player variant. Every turn I will give you the state of the game and your hand. You will then need to choose an action to take based on the state of the game."

HANABI_RULES = """\
[Start of Hanabi Game Rules]

# Hanabi Game Rules:

## Overview and Objective:
- Hanabi is a cooperative card game in which players work together to build firework sequences in five colors. 
- Each sequence must begin with a rank 1 card and continue in increasing order up to rank 5. 
- The goal is to complete as many fireworks stacks as possible; a perfect game scores 25 when every color stack is completed.

## Game Components:
- Deck: The deck consists of cards in five colors (Red, Yellow, Green, White, Blue). For each color there are three copies of rank 1, two copies each of rank 2, 3, and 4, and only one copy of the rank 5 card.
- Clue Tokens: There are 8 tokens available. These are spent when giving clues and can be regained by discarding a card or playing a 5.
- Life Tokens: There are 3 tokens available. Each misplayed card causes the loss of one life token; if all three are lost, the game ends immediately.
- Firework Stacks: There is one stack for each color. Cards are added to these stacks in ascending order.
- Discard Pile: A common area where discarded or misplayed cards are placed.
- Player Hands: Each player’s hand is arranged so that other players can see the cards, but the owner cannot.
- Deck Draw Pile: The remaining deck from which new cards are drawn.

## Game Turn and Actions:
- On each turn, a player must take one of the three following actions (Give a Clue, Discard a Card, or Play a Card):

## Give a Clue:
- Provide information about either all cards of a specific color or all cards of a specific rank in teammate’s hand.
- The clue will identify every card in the teammate's hand that matches the given clue information (color or rank).
- This action costs 1 clue token.

## Discard a Card:
- Choose one card from your hand to discard.
- This action will regain 1 clue token (up to a maximum of 8).
- This action will draw a new card from the deck if one is available.

## Play a Card:
- Choose one card from your hand and attempt to play it on the corresponding firework.
- If the card is the next rank number in sequence (or a rank 1 card for an empty stack), the play is successful and the card is added to the stack.
- If the card played is of rank 5, 1 clue token is regained for the team (if not already at the maximum).
- If the card does not match the required sequence, it is a misplay: The team loses one life token and the card is discarded.
- The game ends immediately with a score of 0 if all three life tokens are lost (bad).
- This action will draw a new card from the deck if one is available.

## Card Positions
- Slots: Your hand comprises cards with slots 0,1,2,3,4, with slot 4 as the leftmost card and slot 0 as the rightmost.
- After play/discard: When you play or discard a card from slot X, the card is removed from your hand, and all cards in higher-numbered slots are shifted (to the right) down one slot.
- New cards: Any drawn card enters into slot 4 (the leftmost position).

## Game End Conditions:
- When the deck is empty, each player gets one final turn.
- The game ends immediately if all three life tokens are lost, and the players get a score of 0 (very bad).
- After the final round (once the deck is exhausted and all players have taken their last turn), the game ends.
- A perfect game occurs if all five firework stacks are completed up to 5 (score 25).

## Scoring:
- If all three life tokens are lost, the game ends with a score of 0 (very bad).
- Otherwise, the final score is the sum of the highest number on each firework pile.
- The maximum possible score is 25, achieved when every fireworks stack is completed.

## Possible Actions:
When a player takes an action, here are all of the possible actions they make take:
- Discard card in slot 0 from your hand
- Discard card in slot 1 from your hand
- Discard card in slot 2 from your hand
- Discard card in slot 3 from your hand
- Discard card in slot 4 from your hand
- Play card in slot 0 from your hand
- Play card in slot 1 from your hand
- Play card in slot 2 from your hand
- Play card in slot 3 from your hand
- Play card in slot 4 from your hand
- Clue red to teammate
- Clue yellow to teammate
- Clue green to teammate
- Clue white to teammate
- Clue blue to teammate
- Clue rank 1 to teammate
- Clue rank 2 to teammate
- Clue rank 3 to teammate
- Clue rank 4 to teammate
- Clue rank 5 to teammate

[End of Hanabi Game Rules]
"""

H_GROUP_CONVENTIONS = """\
When you choose an action to take, always use the following convention rules as the shared protocol for giving and interpreting clues—so you and your teammate can coordinate discards, saves, and plays unambiguously.

[Start of Conventions Rules]

# Conventions Rules:

## Chop
- Definition: Your chop is the rightmost card (smallest slot value) in your hand that has not received any clues.
- Instructions: When forced to discard, always discard your chop. If a card in your hand has been clueed as useless (and you can clearly tell it won’t help), you may discard that card instead of the chop.

## Clue Interpretation
- Single Card Focus: When a clue touches two or more cards, it conveys information about only one specific card—the focused card; non-focused cards receive no actionable instruction. The focus card must always be either a Save Clue or a Play Clue.
- New Cards: Cards are “new” if they had no clues on them prior to this clue.
- Instructions for determining which card is the focus when a clue touches multiple cards:
  1. One New Card: If exactly one card is newly clued (had no prior clues), that card is the focus of the clue.
  2. Multiple New Cards (chop focus): If more than one card is newly clued and the chop is included in the clue, the chop card is the focus.
  3. Multiple New Cards (not including chop): If more than one card is newly clued and the chop is not included in the clue, the leftmost new card is the focus.
  4. No New Cards: If the clue only touches cards that already had clues, the leftmost re-clued card is the focus.
- Clue Type:
  - If the chop is included in the clue, the chop card is the focus and it is either a playable card (if it’s a Play Clue) or a critical card (if it’s a Save Clue).
  - If the chop card is not touched by the clue, the focus card (leftmost newly clued card) is a Play Clue or a Delayed Play Clue.

## Play Clues
- Play Clue (Direct):
  - Definition: A clue given to signal that the focused card is immediately playable right now (it is the next needed card on its firework stack).
  - Instructions: When giving a Play Clue, ensure that the focused card will fit directly onto its firework. The Play Clue tells your teammate that their focused card is playable right now.
  - All Play Clues are interpreted as potential Delayed Play Clues.
- Delayed Play Clue:
  - Definition: A clue given to a card that is not immediately playable because an earlier card that has received a Play Clue has not been played yet; however, once that missing card is played, the clued card will become playable.
  - Instructions: When giving a Delayed Play Clue, make sure that the missing card will be played soon by either yourself or your teammate. Interpret any such clue as a promise that, after the necessary preceding card is played, the clued card will be safe to play.

## Critical Cards
- Definition: A Critical Card is the last copy of a card of a color and rank combination that hast not been discarded yet, where discarding this critical card makes it impossible to achieve a perfect score.
- Examples: A 5 (only one copy in each color), a unique rank 1 card (if both other copies are have been discarded), or any rank 2, 3, or 4 card whose other copy has been discarded.
- Instructions: Always treat critical cards as high priority for saving. If a critical card becomes the chop card, it must receive a Save Clue to ensure it isn't discarded.

## Save Clues
- Definition: Clues used to protect critical cards from being discarded.
- Instructions:
  - Save Clues can only be given to cards on the chop.
  - Use Save Clues to safeguard cards that are vital for a perfect score of 25.
  - Critical Save: A clue given to a critical card on the chop to save ti from being discarded. You can give a Criticall Save clue with eithr a color or a number clue).
  - 5 Save: When saving a 5 card on the chop, always give a rank 5 clue to indicate that the clue is a 5 Save, a color clue could be interpreted as a play clue.
  - 2 Save: All rank 2 cards on the chop should be saved with a 2 Save clue, even if they are not critical. When saving a rank 2 card on the chop, always give a rank 2 clue to indicate that the card is a 2 Save, a color clue could be interpreted as a Play Clue.
  - If a clue touches any card that is not on the chop, interpret it as a Play Clue, not a Save Clue.
  - When receiving a Save Clue on your chop, do not discard that card—keep it safe until it becomes playable.

## The Three Main Principles
- Good Touch Principle: Only give clues to cards that are ahve not been played yet; avoid clueing cards that have already been played.
- Save Principle: Protect all critical cards by giving Save Clues to cards on the chop that are essential (such as all 5’s, unique 2’s, and uniquely playable cards).
- Minimum Clue Value Principle: Every clue must either make one or more cards safely playable or prevent the discard of a critical card. If a clue fails to do either, you should discard instead of wasting a clue.

## The Early Game
- Definition: The phase before any player has ever discarded their chop card.
- Instructions:
  - During this phase, use every available Play Clues and Save Clues to protect critical cards on chop (including 5 and 2 Saves).
  - Avoid discarding while any valid Play or Save Clue remains.
  - Discarding for the first time ends the Early Game and begins the Mid-Game.
  - The first time a chop is discarded ends the Early Game and begins the Mid-Game.

## General Strategy
- Instructions:
  - Check Team Chops: Always review the rightmost unclued cards in every player’s hand to identify which ones need protection.
  - Clue Selection: Prefer giving Play Clues when possible, as they not only protect but also facilitate immediate or near-future plays. Use Save Clues only when a critical card on the chop is at risk.
  - Clue Type: Use color clues for precise information about the card’s identity unless a number clue can secure additional plays or prevent a vital discard.
  - Safe Discards: Discard only cards that are clearly non-critical. Protect any card that might be needed for a perfect score.

## Prompts
- Definition: A Prompt is a clue that directs a player to immediately play a clued card that they would not normally play right away.
- Instructions
  - When you give a Prompt, the intended action is for the recipient to play the focused card as soon as possible.
  - If more than one card could be interpreted as the prompt, the player should play the leftmost eligible clued card.
  - Use Prompts sparingly and only when you are confident that the focused card is safe to play without further clues.

[End of Conventions Rules]
"""

