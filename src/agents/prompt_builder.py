import numpy as np
from textwrap import dedent
import inflect
from pprint import pprint

from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from agents.mappings import (
    ID_TO_COLOR,
)

class PromptBuilder:
    def __init__(self, env: HanabiEnv, player_idx: int):
        self._env = env
        self._player_idx = player_idx
        inflect_engine = inflect.engine()
        self._num_to_words = inflect_engine.number_to_words

        self._perfect_score = env.num_colors * env.num_ranks
        self._s_str = "s" if env.num_agents > 2 else ""

    def system_prompt(self, use_conventions: bool) -> str:
        system_message = dedent(
            f"You are playing the card game Hanabi, the {self._num_to_words(self._env.num_agents)} player variant. "
            f"Every turn I will give you the state of the game, the action{self._s_str} that your teammate{self._s_str} just took, your teammates hand{self._s_str}, and your hand. "
            "You will then need to choose an action to take based on the state of the game."
        )
        system_message += "\n\n[Start of Hanabi Game Rules]\n\n"
        system_message += self._hanabi_rules()
        system_message += self._all_possible_actions()
        system_message += "\n[End of Hanabi Game Rules]\n"
        if use_conventions:
            system_message += self._conventions()
        return system_message

    def _hanabi_rules(self) -> str:
        num_colors_str = self._num_to_words(self._env.num_colors)
        all_colors_list = [f"{ID_TO_COLOR[i]}" for i in range(self._env.num_colors)]
        all_colors_str = f"({', '.join(all_colors_list)})"
        max_life_tokens_str = self._num_to_words(self._env.max_life_tokens)

        num_ranks_sentences = []
        for rank_id in range(self._env.num_ranks):
            card_count = self._env.num_cards_of_rank[rank_id]
            rank_count_str = self._num_to_words(card_count)
            copy_str = f"and only one copy" 
            if card_count > 1:
                copy_str = f"{rank_count_str} copies" 
            the_str = " the" if card_count == 1 else ""
            end_str = " card" if card_count == 1 else ""
            num_ranks_sentence = f"{copy_str} of{the_str} rank {rank_id + 1}{end_str}"
            num_ranks_sentences.append(num_ranks_sentence)
        num_ranks_sentence_str = f"{', '.join(num_ranks_sentences)}"

        play_five_str = " or playing a 5" if self._env.num_ranks >= 5 else ""
        one_of_str = " one of" if self._env.num_agents > 2 else ""
        your_the_str = "your" if self._env.num_agents == 2 else "the"

        five_info_regain_str = "- If the card played is of rank 5, 1 clue token is regained for the team (if not already at the maximum).\n"
        if self._env.num_ranks >= 5:
            five_info_regain_str = ""

        card_slots_str = ", ".join([f"{i}" for i in range(self._env.hand_size)])

        turn_order_instruction = ""
        if self._env.num_agents > 2:
            turn_order_instruction = (
                "\n            - The other teammates in the game are Teammate 0 and "
                "Teammate 1. After your turn, Teammate 0 will take their turn, and "
                "then Teammate 1 will take their turn after Teammate 0.\n"
                "            - After Teammate 1 takes their turn, you will take your "
                "turn again, and the game continues in this way until the game ends."
            )

        return dedent(f"""\
            # Hanabi Game Rules
            
            ## Overview and Objective:
            - Hanabi is a cooperative card game in which players take turns working together to build firework card sequences in {num_colors_str} colors.
            - Each sequence must begin with a rank 1 card and continue in increasing order up to rank {self._env.num_ranks}. 
            - The goal is to complete as many fireworks stacks as possible; a perfect game scores {self._perfect_score} when every color stack is completed.
            
            ## Game Components:
            - Deck: The deck consists of cards in {num_colors_str} colors {all_colors_str}. For each color there are {num_ranks_sentence_str}.
            - Clue Tokens: There are {self._env.max_life_tokens} clue tokens available. These are spent when giving clues and can be regained by discarding a card{play_five_str}.
            - Life Tokens: There are {self._env.max_info_tokens} life tokens available. Each misplayed card causes the loss of one life token; if all {max_life_tokens_str} are lost, the game ends immediately, and all players lose.
            - Firework Stacks: There is one stack for each color. Cards are added to these stacks in ascending order.
            - Discard Pile: A common area where discarded or misplayed cards are placed that all players can see.
            - Player Hands: Each player’s hand is arranged so that other players can see the cards, but the owner cannot see their own cards. So you can't see the identies of your own cards, but you know the identies of your teammates cards.
            - Deck Draw Pile: The remaining deck from which new cards are drawn.
            
            ## Game Turn and Actions:
            - On each turn, a player must take one of the three following actions (Give a Clue, Discard a Card, or Play a Card).{turn_order_instruction}
            
            ## Give a Clue:
            - Provide information about either all cards of a specific color or all cards of a specific rank in{one_of_str} your teammates hand{self._s_str}.
            - The clue will identify every card in {your_the_str} teammates hand{self._s_str} that matches the given clue information (color or rank).
            - This action consumes 1 clue token.
            
            ## Discard a Card:
            - Choose one card from your hand to discard.
            - This action will regain 1 clue token (up to a maximum of {self._env.max_info_tokens}).
            - This action will draw a new card from the deck if one is available.
            
            ## Play a Card:
            - Choose one card from your hand and attempt to play it on the corresponding firework stack.
            - If the card is the next rank number in sequence (or a rank 1 card for an empty stack), the play is successful and the card is added to the stack.
            - If the card played is of rank 5, 1 clue token is regained for the team (if not already at the maximum).
            {five_info_regain_str}- If the card does not match the required sequence, it is a misplay: The team loses one life token and the card is discarded.
            - The game ends immediately with a score of 0 if all three life tokens are lost (bad).
            - This action will draw a new card from the deck if one is available.
            
            ## Card Positions:
            - Slots: Your hand comprises cards with slots {card_slots_str}, with slot {self._env.hand_size - 1} as the leftmost card and slot 0 as the rightmost. The order of all the slots are: 
              - slot 4: leftmost, slot 3: second leftmost, slot 2: middle card, slot 1: second rightmost, slot 0: rightmost.
            - After play/discard: When a player plays or discards a card from slot X in their hand, the card is removed from the hand, and all cards in higher-numbered slots are shifted down (to the right) one slot.
            - New cards: Any drawn card enters into slot 4 (the leftmost position).
            
            ## Game End Conditions:
            - When the deck is empty, each player gets one final turn, including the player that drew the last card.
            - The game ends immediately if all {max_life_tokens_str} life tokens are lost, and the players get a score of 0 (very bad).
            - After the final round (once the deck is exhausted and all players have taken their last turn), the game ends.
            - A perfect game occurs if all {num_colors_str} firework stacks are completed up to card rank {self._env.num_ranks} (score {self._perfect_score}).
            
            ## Scoring:
            - If all {max_life_tokens_str} life tokens are lost, the game ends with a score of 0 (very bad).
            - Otherwise, the final score is the sum of the highest played rank card on each firework pile.
            - The maximum possible score is {self._perfect_score}, achieved when every fireworks stack is completed.
        """)

    def _conventions(self) -> str:
        prompt_str = dedent(f"""
            When you choose an action to take, always use the following convention rules as the shared protocol for giving and interpreting clues—so you and your teammate can coordinate discards, saves, and plays unambiguously. The following rules are written with respect to you, but the same rules apply to your teammate{self._s_str}. The rules are written in the first person, but they apply to all players. 
            
            [Start of Conventions Rules]
            
            # Conventions Rules
            
            ## Chop:
            - Definition: Your chop is the rightmost card (smallest slot value) in your hand that has not received any clues.
            - Instructions: When forced to discard, always discard your chop. If a card in your hand has been clueed as useless (and you can clearly tell it won't help because it's already been played), you may discard that card instead of the chop.
            - Reminder: If the rightmost slots of your hand (0, 1, etc) have received clues, then those slots are NOT your chop, your shop is the rightmost card that has not received any clues.
            
            ## Clue Interpretation:
            - (Card slot position reminder): Your hand comprises cards with 5 different slots, with slot {self._env.hand_size - 1} as the leftmost card and slot 0 as the rightmost. The order of all the slots are: 
              - slot 4: leftmost, slot 3: second leftmost, slot 2: middle card, slot 1: second rightmost, slot 0: rightmost.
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
            
            ## Play Clues:
            - Play Clue (Direct):
              - Definition: A clue given to signal that the focused card is immediately playable right now (it is the next needed card on its firework stack).
              - Instructions: If the chop card is not touched by a clue, then the focus card is always the leftmost card, and it is always a Play Clue. When giving a Play Clue, ensure that the focused card will fit directly onto its firework. The Play Clue tells your teammate that their focused card is playable right now.
              - Instructions: If the chop card is touched by a clue, then the focus card can either be a Play Clue or a Save Clue, it's up to the player to figure out which type of clue it is based on what cards are critical.
              - All Play Clues are interpreted as potential Delayed Play Clues.
            - Delayed Play Clue:
              - Definition: A clue given to a card that is not immediately playable because an earlier card that has received a Play Clue has not been played yet; however, once that missing card is played, the clued card will become playable.
              - Instructions: When giving a Delayed Play Clue, make sure that the missing card will be played soon by either yourself or your teammate. Interpret any such clue as a promise that, after the necessary preceding card is played, the clued card will be safe to play.
            
            ## Critical Cards:
            - Definition: A Critical Card is the last copy of a card of a color and rank combination that hast not been discarded yet, where discarding this critical card makes it impossible to achieve a perfect score.
            - Examples: A 5 (only one copy in each color), a unique rank 1 card (if both other copies are have been discarded), or any rank 2, 3, or 4 card whose other copy has been discarded.
            - Instructions: Always treat critical cards as high priority for saving. If a critical card becomes the chop card, it must receive a Save Clue to ensure it isn't discarded.
            
            ## Save Clues:
            - Definition: Clues used to protect critical cards from being discarded. Save Clues can only be given to cards on the chop.
            - Instructions:
              - Save Clues can only be given to cards on the chop.
              - If a clue touches the chp card, it is either a Save Clue or a (Delayed) Play Clue. It's up to you to figure out which type of clue it is based on what cards are critical.
              - Use Save Clues to safeguard cards that are vital for a perfect score of {self._perfect_score}.
              - Critical Save: A clue given to a critical card on the chop to save it from being discarded. You can give a Critical Save clue with eithr a color or a number clue.
              - 5 Save: When saving a 5 card on the chop, you must always give a rank 5 clue to indicate that the clue is a 5 Save, not a color clue because a color clue could be interpreted as a play clue.
              - 2 Save: All rank 2 cards on the chop should be saved with a 2 Save clue if it's the only copy of that card visible in any players hand, even if 2's are not critical. When saving a rank 2 card on the chop, always give a rank 2 clue to indicate that the card is a 2 Save, a because a color clue could be interpreted as a Play Clue.
              - If a clue touches any card that is not on the chop, interpret it as a (Delayed) Play Clue, not a Save Clue.
              - When receiving a Save Clue on your chop, do not discard that card—keep it safe until it becomes playable.
              - All Save Clues, Critical Save Clues, 5 Saves, and 2 Saves can only be given to cards on the chop.
            
            ## The Three Main Principles:
            1. Good Touch Principle: Only give clues to cards that are have not been played yet; avoid clueing cards that have already been played.
            2. Save Principle: Including cards that are saved with Save Clues, do not allow other players to discard playable cards. All cards that are playable need to be "protected" by giving them a Play Clue. The following cards must not be discarded: All rank 5 cards, Unique rank 2 cards with only one copy visible, Critical cards with only one copy left undiscarded, and Unique playable cards that are the only copy currently visible.
            3. Minimum Clue Value Principle: Every clue must either make one or more cards safely playable or prevent the discard of a critical card. If a clue does not make a card playable or prevent the discard of a critical card, you should discard instead of wasting a clue.
            
            ## The Early Game:
            - Definition: The phase before any player has ever discarded their chop card.
            - Instructions:
              - During this phase, use every available Play Clues and Save Clues to protect critical cards on chop (including 5 and 2 Saves).
              - Only discard if there are no valid Play or Save Clue available.
              - Discarding for the first time ends the Early Game and begins the Mid-Game.
            
            ## General Strategy:
            - Check Teammate Chops: Always review the rightmost unclued cards in every player’s hand to identify which ones need protection.
            - Clue Selection: Prefer giving Play Clues when possible over Save Clue, as they not only protect critical cards by giving the player something else to do (playing the card) but also facilitate immediate or near-future plays. Use Save Clues only when a critical card on the chop is at risk of being discarded (the player has nothing else to do on their turn).
            - Clue Type: Prefer to use color clues over rank clues for precise information about the card’s identity unless a rnak clue can secure additional plays or prevent a vital discard.
            - Safe Discards: Discard only cards that are clearly non-critical. Protect any card that might be needed for a perfect score.
            - Identify Meaning of Clues: When it's your turn, and you're trying to interpret clue, always follow the follwing algorithm: Identify which card slot in your hand is the focus of the clue, and then decide on if the clue focus card is a Play Clue or a Save Clue.
            - Ever clue you give always needs to be a valid Save clue when the card you want to save is on the chop, or a Play/Delayed Play Clue following the rules above.
            
            ## Prompts:
            - Definition: A Prompt is a clue on a (currently) unplayable card, but it directs a player to immediately play a clued card (which is the card that can be played before the clued card) that they would not normally play right now because they previously didn't have enough information about the cards identity.
            - Instructions:
              - The player receiving the prompt to play the connecting card before the clued card can either be the player receiving the Play Clue, or any other player in the team.
              - If more than one card could be interpreted as the card that is being prompted to play, the player being prompted should play the leftmost eligible clued card.
              - When you give a Prompt, the intended action is for the recipient to play the prompted card as soon as possible.
              - Use Prompts sparingly and only when you are confident that the focused card is safe to play without further clues.
        """)
            
        if self._env.num_agents > 2:
            prompt_str += dedent(f"""
                ## Finesse:
                - Definition: A move where a clue to one player implies that another player must blind-play the connecting lower card (one rank below) from their Finesse Position (leftmost unclued slot) even though it has no clues.
                - Finesse Position: The card slot containing a player’s leftmost unclued card; this position slides right whenever leftmost cards receive clues
                - Trigger: You see an unplayable card clued as a Play Clue. If the required lower-rank card is not visible anywhere with clues (the clue is a prompt), assume the player immediately before the clued card holds it in their Finesse Position and must blind-play it.
                - Priority: Prompts override Finesses. If you must choose between playing a prompted card and blind playing a card in finesse position, play the prompted card first.
                - Urgency: Blind-play into a Finesse immediately to resynchronise team knowledge; delaying risks desynchronised information.
                - Instructions (for the finessed player that needs to blind-play their finessed card):
                  1. Identify your current Finesse Position (leftmost unclued slot).
                  2. Blind-play that card at once, assuming it is the connecting card 1 rank below the clued card.
                - Instructions (for the clue-giver):
                  - You can only give a finesse clue to Teammate 1, which would trigger Teammate 0 to blind-play their card in their Finesse Position before Teamamte 1's turn.
                  - Ensure the clued higher card is unplayable and that the card 1 rank below should exist in Teammate 0's Finesse Position.
                  - Give the higher card a clue (usually its color or rank) that unmistakably marks it as a Play Clue.
            """)
        prompt_str += "\n[End of Conventions Rules]\n"
        return prompt_str

    def _all_possible_actions(self):
        prompt = dedent(
            "\n## Possible Actions:\n"
            "When you take an action, here are all of the possible actions you may take:\n"
        )
        prompt += self._action_list_prompt()
        return prompt

    def _action_list_prompt(self, obs=None) -> str:
        lines: list[str] = []
        action_str_list = self.get_action_str_list(obs=obs)
        lines = [f"- {action_str}" for action_str in action_str_list]
        return "\n".join(lines) + "\n"

    def get_action_str_list(self, obs=None):
        allowed_action_ids = list(range(self._env.num_actions - 1))
        if obs is not None:
            allowed_action_ids = list(np.where(obs.legal_moves == 1)[0])

        action_str_list = []
        for slot in range(self._env.hand_size):
            action_str_list.append(f"Discard card in slot {slot} from your hand")
        for slot in range(self._env.hand_size):
            action_str_list.append(f"Play card in slot {slot} from your hand")
        for relative_player_idx in range(self._env.num_agents - 1):
            for color in range(self._env.num_colors):
                teammate_index = f" {relative_player_idx}" if self._env.num_agents > 2 else ""
                action_str_list.append(f"Clue {ID_TO_COLOR[color]} to Teammate{teammate_index}")
        for relative_player_idx in range(self._env.num_agents - 1):
            for rank in range(1, self._env.num_ranks + 1):
                teammate_index = f" {relative_player_idx}" if self._env.num_agents > 2 else ""
                action_str_list.append(f"Clue Rank {rank} to Teammate{teammate_index}")

        return [action_str_list[i] for i in allowed_action_ids]

    def observation_prompt(self, obs):
        prompt = ""
        prompt += self._build_header(obs)
        prompt += self._build_fireworks_section(obs)
        prompt += self._build_discards_section(obs)
        prompt += self._build_last_action_section(obs)
        prompt += self._build_hands_section(obs)
        prompt += self._build_valid_actions_section(obs)
        return prompt

    def _build_header(self, obs):
        return dedent(f"""\
            # Hanabi Game State
            
            ## General Info:
            - Game Turn: {obs.game_turn}
            - Score: {obs.score}
            - Life Tokens: {obs.lives}
            - Clue Tokens: {obs.information_tokens}
            - Deck Size: {obs.cards_in_deck}\n
        """)

    def _build_fireworks_section(self, obs):
        lines = []
        lines.append("## Fireworks:")
        lines.append("*(Last card played on each stack, 0 means no card has been played on that stack yet)*")

        fw_str = ", ".join([f"{ID_TO_COLOR[i]}: {rank}" for i, rank in enumerate(obs.fireworks)])
        lines.append(f"- Current Stacks: {fw_str}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_discards_section(self, obs):
        lines = []
        lines.append("## Discard Pile:")
        lines.append(f"- cards: {', '.join(obs.discards) if obs.discards else 'No cards have been discarded yet'}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_last_action_section(self, obs):
        last_actions = []
        if self._env.num_agents >= 3 and obs.game_turn >= 2:
            last_actions.append(obs.second_last_action)
        if obs.game_turn >= 1:
            last_actions.append(obs.last_action)

        lines = []

        for last_action in last_actions:
            acting_player_idx = last_action.acting_player_idx - 1
            acting_player_idx_str = f" {acting_player_idx}" if self._env.num_agents > 2 else ""
            player_after_acting_player = (acting_player_idx + 2) % self._env.num_agents
            when_turn = "On The Prevous Turn" if player_after_acting_player == 0 else "Two Turns Ago"
            lines.append(f"## Teammate{acting_player_idx_str}'s Last Action {when_turn}:")

            last_action_type = last_action.move_type
            details = f"Action Type: {last_action_type}"
            if last_action_type in ["Play", "Discard"]:
                details += f", Slot: {last_action.pos_played_discarded}, Card: {last_action.played_discarded_card}"
                if last_action_type == "Play":
                    successful_play = "Yes" if last_action.card_played_score else "No"
                    details += f", Successful Play: {successful_play}"
                    if "5" in last_action.played_discarded_card:
                        details += f", Clue Tokens Gained: {last_action.added_info_tokens}"
            else:
                target_player_idx = (last_action.target_player_idx - 1) % self._env.num_agents
                target_is_me = target_player_idx == (self._env.num_agents - 1)
                recipient_str = "You" if target_is_me else f"Teammate {target_player_idx}"
                recipient_str2 = "your" if target_is_me else f"teammate {target_player_idx}'s"
                clue_value = last_action.color_revealed
                if last_action_type == "Clue Rank":
                    clue_value = last_action.rank_revealed
                details += f", Clue: {clue_value}, Clue Recipient: {recipient_str}, Affected card slots in {recipient_str2} hand: {last_action.reveal_outcome_indices}"
            lines.append(f"- {details}")
            lines.append("")
        lines.append("")

        return "\n".join(lines)

    def _build_hands_section(self, obs):
        lines = []

        lines.append(f"## Your Hand:")
        lines.append("*(Card identities unknown to you)*")
        for slot, card in enumerate(obs.hand_info[0]):
            self._append_card_line(lines, slot, card)
        lines.append("")

        for offset in range(1, self._env.num_agents):
            teammate_idx_str = f" {offset - 1}" if self._env.num_agents > 2 else ""
            lines.append(f"## Teammate{teammate_idx_str}'s Hand:")
            lines.append("*(Card identities known to you)*")
            for slot, card in enumerate(obs.hand_info[offset]):
                self._append_card_line(lines, slot, card)
            lines.append("")
        lines.append("")

        return "\n".join(lines)

    def _append_card_line(self, lines, slot, card):
        possible_colors = card.possible_colors
        colors_str = f"[{', '.join(possible_colors)}]"
        identity    = f" Card: *{card.card_identity}*," if 'card_identity' in card else ""
        lines.append(
            f"- Slot {slot}:{identity} "
            f"Clues(Color: {card.color_clue}, Rank: {card.rank_clue}), "
            f"Possible Colors: {colors_str}, Possible Ranks: {card.possible_ranks}"
        )
    def _build_valid_actions_section(self, obs):
        lines = []
        lines.append("## Valid Actions:")
        lines.append("*(Choose one action exactly as written)*")
        lines.append(self._action_list_prompt(obs))
        lines.append("")
        return "\n".join(lines)

    def instruction_prompt(self):
        prompt = dedent(
            f"# Your Instruction:\n"
            "Please consider all of the Rules and the current Game State, and decide on the best action to take from the \"Valid Actions\" list. \n"
        )
        prompt += dedent(
            "You cannot play or discard cards from your teammate's hand. Only play a card from your hand if you are certain it is playable based on hints or deduction based on the rules. Check fireworks status before playing. "
            "When hints are available for your cards (e.g., 'Colour Hint: Blue' or 'Number Hint: 3'), use them. Evaluate possibilities like 'Colours: [Blue]' or 'Ranks: [3]'. "
            "When only one life remains, be extremely cautious about playing cards.\n"
        )
        return prompt
