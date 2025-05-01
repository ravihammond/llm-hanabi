# from jax import numpy as jnp
# import json
# import numpy as np
# from textwrap import dedent
# from pprint import pprint
#
# from agents.base_llm_agent import BaseLLMAgent
# from agents.prompt_text.simple_prompt_text import (
#     HANABI_RULES,
#     PLAYER_SYSTEM_MESSAGE
# )
# from agents.mappings import (
#     ACTION_TO_ID, 
#     ID_TO_ACTION,
#     ID_TO_COLOUR,
# )
#
# class SimpleLLMAgent(BaseLLMAgent):
#     def __init__(
#         self,
#         env,
#         player_idx,
#         model_name,
#         verbose,
#     ):
#         super().__init__(env, player_idx, model_name, verbose)
#
#     def _system_message(self):
#         return dedent(
#             f"{PLAYER_SYSTEM_MESSAGE}\n\n"
#             f"{HANABI_RULES}"
#         )
#
#     def _act(self, obs_vector, curr_player, turn, score, legal_moves):
#         valid_actions = np.where(legal_moves == 1)[0]
#         if curr_player != self._player_idx:
#             return valid_actions[0]
#
#         obs = self._obs_vector_to_obs(
#             obs_vector, legal_moves, turn, score)
#         observation_prompt = self._observation_prompt(obs)
#         prompt= observation_prompt
#         prompt += dedent(
#             f"\n\nPlease consider this entire observation and decide on the best next action to take. You cannot play or discard cards from your teammates' hands. Only play a card from your hand if you know that there is a logical reason why it is definitely 100% playable right now.\n"
#             f"Before playing a card, check the inferred color possibilities and the inferred rank possibilities for that card.\n"
#             f"When there is only one life remaining be extra careful when playing, because playing a card that is not playable will lose the game.\n\n"
#         )
#
#         result = self._step(self._chat_agent, prompt)
#         action = result["best_action"].lower()
#         action_id = ACTION_TO_ID[action]
#
#         return action_id
#
#     def _observation_prompt(self, obs):
#         lines = []
#
#         # Header
#         lines.append("# Hanabi Game State\n")
#
#         # General Information
#         lines.append("## General Information")
#         lines.append(f"- Score: {obs.score}  ")
#         lines.append(f"- Information Tokens: {obs.information_tokens}  ")
#         lines.append(f"- Lives Remaining: {obs.lives}  ")
#         lines.append(f"- Cards in Deck: {obs.cards_in_deck}  ")
#         lines.append(f"- Game Turn: {obs.game_turn}  ")
#         lines.append("")
#
#         # Discards
#         lines.append("## Discards")
#         if obs.discards:
#             for card in obs.discards:
#                 lines.append(f"- {card}  ")
#         else:
#             lines.append("- None  ")
#         lines.append("")
#
#         # Fireworks
#         lines.append("## Fireworks")
#         for color_id in range(5):
#             current = obs.fireworks[color_id]
#             if current < 5:
#                 next_card = f"{ID_TO_COLOUR[color_id]} {current + 1}"
#             else:
#                 next_card = "Stack is finished"
#             lines.append(f"- {ID_TO_COLOUR[color_id]}: Next card needed → {next_card}  ")
#         lines.append("")
#
#         # Last Action (only if a move has been made)
#         if obs.game_turn > 0:
#             lines.append("## Last Action")
#             move = obs.last_action["move_type"]
#             lines.append(f"- Type: {move}  ")
#             if move in ["Play", "Discard"]:
#                 lines.append("- Details:")
#                 slot = obs.last_action['pos_played_discarded']
#                 card_identity = obs.last_action['played_discarded_card']
#                 if move == "Play":
#                     outcome_str = "Successful (Added 1 to the score)" if obs.last_action.get("card_played_score") else "Failed"
#                     lines.append(f"  - Played card from slot {slot}: *{card_identity}*  ")
#                     lines.append(f"  - Play Outcome: {outcome_str}  ")
#                 else:  # Discard
#                     lines.append(f"  - Discarded card from slot {slot}: *{card_identity}*  ")
#                     if obs.last_action.get("added_info_tokens", 0) > 0:
#                         lines.append("  - Regained 1 information token  ")
#             elif move in ["Hint Colour", "Hint Rank"]:
#                 lines.append("- Details:")
#                 hint_given = obs.last_action.get("color_revealed") if move == "Hint Colour" else obs.last_action.get("rank_revealed")
#                 lines.append(f"  - Hint Given: {hint_given}  ")
#                 if "reveal_outcome" in obs.last_action:
#                     affected_str = f"[{', '.join(obs.last_action['reveal_outcome'])}]"
#                     lines.append(f"  - Affected Cards in Your Hand: {affected_str}  ")
#             lines.append("")
#
#         # Your Hand
#         lines.append("## Your Hand")
#         lines.append("*(You cannot see your own cards; only hints and inferred possibilities are shown)*")
#         lines.append("")
#         for i, card in enumerate(obs.hand_info[self._player_idx]):
#             lines.append(f"- Slot {i}")
#             hints = f"Colour Hint: {card['color_hint'] if card['color_hint'] is not None else 'None'}; Number Hint: {card['rank_hint'] if card['rank_hint'] is not None else 'None'}"
#             lines.append(f"  - Hints: {hints}  ")
#             colors = card["possible_colors"]
#             ranks = card["possible_ranks"]
#             lines.append("  - Possibilities:")
#             if len(colors) == 1:
#                 lines.append(f"    - Colours: The card is definitely {colors[0]}  ")
#             else:
#                 lines.append(f"    - Colours: {colors}  ")
#             if len(ranks) == 1:
#                 lines.append(f"    - Ranks: The card is definitely {ranks[0]}  ")
#             else:
#                 lines.append(f"    - Ranks: {ranks}  ")
#             lines.append("")
#
#         # Teammate's Hand
#         teammate_idx = (self._player_idx + 1) % self._env.num_agents
#         lines.append("## Teammate's Hand")
#         lines.append("*(You know their actual cards, but the hints reflect what they see)*")
#         lines.append("")
#         for i, card in enumerate(obs.hand_info[teammate_idx]):
#             lines.append(f"- Slot {i}")
#             lines.append(f"  - Card: {card['card_identity']}  ")
#             hints = f"Colour → {card['color_hint'] if card['color_hint'] is not None else 'None'}; Number → {card['rank_hint'] if card['rank_hint'] is not None else 'None'}"
#             lines.append(f"  - Hints: {hints}  ")
#             colors = card["possible_colors"]
#             ranks = card["possible_ranks"]
#             lines.append("  - Inferred Possibilities:")
#             lines.append(f"    - Colours: {colors}  ")
#             lines.append(f"    - Ranks: {ranks}  ")
#             lines.append("")
#
#         # Valid Actions
#         lines.append("## Valid Actions")
#         lines.append("*(When you select an action from this list, say the action exactly as it is written here)*")
#         lines.append("")
#         valid_actions = np.where(obs.legal_moves == 1)[0]
#         for action in valid_actions:
#             lines.append(f"- {ID_TO_ACTION[action]}  ")
#
#         return "\n".join(lines)

# -*- coding: utf-8 -*-
# from jax import numpy as jnp # Not used directly here
import json
import numpy as np
from textwrap import dedent
# from pprint import pprint # Not used
from typing import Optional # Added Optional

import chex # For type hinting obs_vector

from agents.base_llm_agent import BaseLLMAgent
from agents.prompt_text.simple_prompt_text import (
    HANABI_RULES,
    PLAYER_SYSTEM_MESSAGE
)
from agents.mappings import (
    ACTION_TO_ID,
    ID_TO_ACTION,
    ID_TO_COLOUR,
)
from persistence import GameRecorder

import logging # Use standard logging
logger = logging.getLogger(__name__)

class SimpleLLMAgent(BaseLLMAgent):
    def __init__(
        self,
        env,
        player_idx: int,
        model_name: str,
        recorder: Optional[GameRecorder] = None,
        agent_name: str = "SimpleLLMAgent",
        temperature: float = 0.7,
        max_tokens: Optional[int] = 512,
    ):
        """Initializes the SimpleLLMAgent."""
        super().__init__(
            env=env,
            player_idx=player_idx,
            model_name=model_name,
            recorder=recorder,
            agent_name=agent_name, # Pass specific name
            temperature=temperature,
            max_tokens=max_tokens,
        )
        logger.debug(f"{self._agent_name} (Player {player_idx}) initialized.")

    def _system_message(self) -> str:
        """Provides the system message for the simple LLM agent."""
        # Use f-string for consistency if needed, dedent is good
        return dedent(
            f"{PLAYER_SYSTEM_MESSAGE}\n\n"
            f"{HANABI_RULES}"
        )

    # --- Implement the internal _act method ---
    def _act(
        self,
        obs_vector: chex.Array,
        curr_player: int,
        turn: int,
        score: int,
        legal_moves_arr: chex.Array, # Binary array
        game_id: str,
    ) -> int: # Return integer action ID
        """Generates prompt, calls LLM, and returns action ID."""

        # 1. Convert observation vector to readable format
        # Pass the binary legal_moves_arr here
        obs = self._obs_vector_to_obs(obs_vector, legal_moves_arr, turn, score)

        # 2. Create the prompt using the observation
        observation_prompt = self._observation_prompt(obs)

        # 3. Construct the full prompt (including instructions)
        # (Keep your existing prompt logic here)
        prompt = observation_prompt
        prompt += dedent(
            f"\n\nPlease consider this entire observation and decide on the best next action to take from the 'Valid Actions' list. You cannot play or discard cards from your teammate's hand. Only play a card from your hand if you are certain it is playable based on hints or deduction. Check fireworks status before playing.\n"
            f"When hints are available for your cards (e.g., 'Colour Hint: Blue' or 'Number Hint: 3'), use them. Evaluate possibilities like 'Colours: [Blue]' or 'Ranks: [3]'.\n"
            f"When only one life remains, be extremely cautious about playing cards.\n\n"
      )

        # 4. Call the LLM via the _step method (which handles logging)
        result = self._step(
            agent=self._chat_agent,
            prompt=prompt,
            game_id=game_id,
            turn=turn
            # player_idx is handled in _step -> wrapper.step
        )

        # 5. Process the result
        if result and "best_action" in result:
            action_str = result["best_action"].lower()
            if action_str in ACTION_TO_ID:
                action_id = ACTION_TO_ID[action_str]
                # We'll validate legality in the main `act` method after this returns
                return int(action_id)
            else:
                 logger.error(f"[{self._agent_name}] LLM returned invalid action string: '{action_str}'. Valid keys: {list(ACTION_TO_ID.keys())}")
        else:
            logger.error(f"[{self._agent_name}] Failed to get valid 'best_action' from LLM. Result: {result}")

        # 6. Fallback action if LLM fails
        logger.warning(f"[{self._agent_name}] Falling back to first legal action due to LLM failure.")
        valid_actions_indices = np.where(legal_moves_arr == 1)[0]
        return int(valid_actions_indices[0]) if valid_actions_indices.size > 0 else 0 # Default to action 0

    def _observation_prompt(self, obs):
        prompt = ""
        prompt += self._build_header(obs)
        prompt += self._build_discards_section(obs)
        prompt += self._build_fireworks_section(obs)
        prompt += self._build_last_action_section(obs)
        prompt += self._build_hands_section(obs)
        prompt += self._build_valid_actions_section(obs)
        return prompt

    def _build_header(self, obs):
        header = dedent(f"""\
            ======================================
                        HANABI GAME STATE
            ======================================

            GENERAL INFORMATION:
            --------------------------------------
            Score             : {obs.score:<3} (Number of cards successfully played)
            Information Tokens: {obs.information_tokens:<3} (Number tokens available for giving hints)
            Lives Remaining   : {obs.lives:<3} (Mistakes allowed before game over)
            Cards in Deck     : {obs.cards_in_deck:<3} (Undealt cards remaining in the deck)
            Game Turn         : {obs.game_turn:<3} (This is the {ordinal(obs.game_turn)} move of the game)

            DISCARDS:
            --------------------------------------
        """)
        return header

    def _build_discards_section(self, obs):
        section = ""
        if obs.discards:
            section += dedent("""\
                *Note: Discarded cards (from misplays or voluntary discarding) would be listed here in order of discard.
                """)
            for card in obs.discards:
                section += f" - {card}\n"
        else:
            section += dedent("(No cards have been discarded yet)\n")
        section += "\n"
        return section

    def _build_fireworks_section(self, obs):
        section = dedent("""\
            FIREWORKS:
            --------------------------------------
            *Note: Each firework pile must be built in ascending order from 1 to 5.
            These are the only cards that are playable on the fireworks stacks right now:
        """)
        for color_id in range(5):
            current = obs.fireworks[color_id]
            if current < 5:
                next_card_str = f"{ID_TO_COLOUR[color_id]} {current + 1}"
                next_card = f"{next_card_str:<8}"
            else:
                next_card = "Stack is finished"
            note = "   (No card played yet)" if current == 0 else ""
            section += f"{ID_TO_COLOUR[color_id]} Fireworks: The next card needed for the {ID_TO_COLOUR[color_id]} firework pile is {next_card}{note}\n"
        return section

    def _build_last_action_section(self, obs):
        section = ""
        if obs.game_turn > 0:
            section += dedent(
                f"\nLAST ACTION\n"
                "--------------------------------------\n"
                "*Note: This is the action taken by your teammate on the previous turn. "
                "The board state above already incorporates the effects of this action.\n"
            )
            last_action = obs.last_action  # Already transformed as needed
            move = last_action["move_type"]
            section += f"Last Action Type: {move}\n"

            if move in ["Play", "Discard"]:
                header = "Play Details:" if move == "Play" else "Discard Details:"
                section += header + "\n"
                action_word = "Played" if move == "Play" else "Discarded"
                section += f"  - {action_word} Card Index: Card slot {last_action['pos_played_discarded']}\n"
                section += f"  - Card Identity: {last_action['played_discarded_card']}\n"
                if move == "Play":
                    outcome_str = "Successful (Added 1 to the score)" if last_action["card_played_score"] else "Failed"
                    section += f"  - Play Outcome: {outcome_str}\n"
                if move == "Discard" or last_action["added_info_tokens"] > 0:
                    section += f"  - Information Token: 1 new information token added\n"
            elif move in ["Hint Colour", "Hint Rank"]:
                section += "Hint Details:\n"
                hint_given = last_action["color_revealed"] if move == "Hint Colour" else last_action["rank_revealed"]
                section += f"  - Hint Given: {hint_given}\n"
                affected_str = f"[{', '.join(last_action['reveal_outcome'])}]"
                section += f"  - Affected Cards in Your Hand: {affected_str}\n"
        return section

    def _build_hands_section(self, obs):
        section = ""
        hand_order = [
            (obs.hand_info[self._player_idx],
             "YOUR HAND",
             "*Note: You cannot see your own card identities; the information below shows only the hints you have received and the inferred possibilities regarding your own cards.",
             False),
            (obs.hand_info[(self._player_idx + 1) % self._env.num_agents],
             "TEAMMATE'S HAND",
             "*Note: You know your teammate's actual card identities. However, the hint information and inferred possibilities below represent what your teammate perceives about their own cards.",
             True)
        ]
        for hand, header_title, header_note, show_identity in hand_order:
            section += dedent(f"""
                {header_title}:
                --------------------------------------
                {header_note}:
            """)
            for i, card in enumerate(hand):
                section += f"Card slot {i}:"
                if show_identity:
                    section += " (This card is in your teammate's hand, not your hand, so you can not play this card)"
                else:
                    section += f" (If you play your card in slot {i}, this is the card you will play)"
                section += "\n"
                if show_identity:
                    section += f"  - Known Card Identity: {card['card_identity']} (You can not play this card)\n"
                section += f"  - Hint Information: Colour Hint: {card['color_hint']}; Number Hint: {card['rank_hint']}\n"

                possible_colors = card["possible_colors"]
                possible_ranks = card["possible_ranks"]

                colors_str = f"[{', '.join(possible_colors)}]"
                if len(possible_colors) == 1:
                    colors_line = f"      • Colours: The card is definitely colour {possible_colors[0]}"
                else:
                    colors_line = f"      • Colours: The card could be any of these colours {colors_str}"

                if len(possible_ranks) == 1:
                    ranks_line = f"      • Ranks: The card is definitely rank {possible_ranks[0]}"
                else:
                    ranks_line = f"      • Ranks: The card could be any of these ranks {possible_ranks}"
                section += "  - Inferred Possibilities:\n" + colors_line + "\n" + ranks_line + "\n"
        return section

    def _build_valid_actions_section(self, obs):
        section = dedent(
            "\nVALID ACTIONS:\n"
            "--------------------------------------\n"
            "*Note: Here is a list of all the valid actions you can currently take. When you select an action from this list, say the action EXACTLY as it is written here.\n"
        )
        section += self._get_legal_moves_text(obs) + "\n"
        return section

    def _get_legal_moves_text(self, obs):
        valid_actions = np.where(obs.legal_moves == 1)[0]
        legal_moves_lines = [
            f"  - {ID_TO_ACTION[action]}"
            for action in valid_actions
        ]
        return "\n".join(legal_moves_lines)

    def _refine_action(self, initial_action_id, state_description, obs):
        candidate_action = ID_TO_ACTION[initial_action_id].lower()

        for attempt in range(self._max_verification_attempts):
            # Verification
            verification_prompt = self._build_verification_prompt(
                candidate_action, state_description, attempt
            )
            verification_response = self._step(
                self._verification_agent,
                verification_prompt,
                f"Verifier {self._player_idx}"
            )
            verification_result = self._parse_response(
                verification_response, "Verification").lower()

            if verification_result.lower() == "okay":
                return candidate_action

            # Alternative action
            prompt = self._build_alternative_prompt(
                candidate_action, verification_response, obs)
            prompt += self._choose_name_instructions()
            new_action_response = self._step(
                self._chat_agent, prompt, f"Player {self._player_idx}")
            candidate_action = self._parse_response(
                new_action_response, "action")

            print(f"New candidate action (attempt {attempt + 1}): {candidate_action}")

        return candidate_action

    def _build_verification_prompt(
        self,
        candidate_action_text,
        state_description,
        attempt
    ):
        verification_prompt = ""
        if attempt == 1:
            verification_prompt += dedent(
                "State Information:\n"
                f"{state_description}\n\n"
                f"The selected action for you to verify is: {candidate_action_text}.\n\n"
            )
        else:
            verification_prompt += f"The next selected action for you to verify is: {candidate_action_text}.\n\n"
        verification_prompt += dedent(
            "Please verify that the action is logical given the current state, and is safe to take. If the action is a play card, and there is only one life remaining, the card might lose the game if it is not safe to play.\n"
            "If the card in your hand that will be played is the next card to play on the corresponding fireworks stack, then it is indeed safe to play. \n"
            "Think about how the game would change after taking this action, would there be any negative repurcussions like losing a life?"

            "Your response needs to be valid JSON that contains two keys. "
            "The first key is 'Verification', and the value is either "
            "'Okay' if the chosen action is okay to take or 'Not Okay' if the action is not okay to take.\n"
            "The second key is 'reason', and the value for this key is one sentence with the reason why "
            f"you have chosen to take that verification outcome. Just respond "
            "with the plain text, and don't wrap the JSON with ``` characters."
        )

        return verification_prompt


    def _build_alternative_prompt(
        self,
        candidate_action_text,
        verification_response,
        obs,
    ):
        legal_moves_text = self._get_legal_moves_text(obs)
        return dedent(
            f"The previous action \"{candidate_action_text}\" was not verified as safe.\n"
            f"Verification details: {verification_response}\n"
            "Please choose a different valid action from the following options:\n"
            f"{legal_moves_text}\n"
        )


def ordinal(n):
    n = int(n)
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    last_digit = n % 10
    if last_digit == 1:
        return f"{n}st"
    elif last_digit == 2:
        return f"{n}nd"
    elif last_digit == 3:
        return f"{n}rd"
    else:
        return f"{n}th"




    # def _observation_prompt(self, obs) -> str:
    #     """Formats the observation dictionary into a string prompt."""
    #     # --- Use the refined observation structure from BaseLLMAgent ---
    #     lines = []
    #     lines.append("# Hanabi Game State\n")
    #     lines.append("## General Info")
    #     lines.append(f"- Turn: {obs.game_turn}, Score: {obs.score}, Lives: {obs.lives}, Info Tokens: {obs.information_tokens}, Deck Size: {obs.cards_in_deck}")
    #     lines.append("")
    #
    #     lines.append("## Fireworks")
    #     fw_str = ", ".join([f"{ID_TO_COLOUR[i]}:{rank}" for i, rank in enumerate(obs.fireworks)])
    #     lines.append(f"- Current: {fw_str}")
    #     lines.append("")
    #
    #     lines.append("## Discard Pile")
    #     lines.append(f"- Cards: {', '.join(obs.discards) if obs.discards else 'Empty'}")
    #     lines.append("")
    #
    #     if "last_action" in obs:
    #         lines.append("## Last Action (Player {})".format((self._player_idx -1 + self._env.num_agents) % self._env.num_agents)) # Show who acted last relative to self
    #         la = obs.last_action
    #         la_type = la.get('move_type', 'Unknown')
    #         details = f"Type: {la_type}"
    #         if la_type == "Play":
    #              details += f", Slot: {la['pos_played_discarded']}, Card: {la['played_discarded_card']}, Success: {la['card_played_score']}"
    #         elif la_type == "Discard":
    #              details += f", Slot: {la['pos_played_discarded']}, Card: {la['played_discarded_card']}, Info Gained: {la['added_info_tokens']}"
    #         elif la_type == "Hint Colour":
    #              target_player_rel = (la['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
    #              target_str = "You" if target_player_rel == 0 else "Teammate"
    #              details += f", Hint: {la['color_revealed']}, To: {target_str}, Affected Slots: {la['reveal_outcome_indices']}"
    #         elif la_type == "Hint Rank":
    #              target_player_rel = (la['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
    #              target_str = "You" if target_player_rel == 0 else "Teammate"
    #              details += f", Hint: {la['rank_revealed']}, To: {target_str}, Affected Slots: {la['reveal_outcome_indices']}"
    #         lines.append(f"- {details}")
    #         lines.append("")
    #
    #
    #     # Your Hand (Player 0 relative)
    #     lines.append("## Your Hand (Player 0 - You)")
    #     lines.append("*(Card identities unknown to you)*")
    #     for i, card in enumerate(obs.hand_info[0]): # Index 0 is self in player-relative view
    #         lines.append(f"- Slot {i}: Hints(C:{card['color_hint']}, R:{card['rank_hint']}), Possible Colors: {card['possible_colors']}, Possible Ranks: {card['possible_ranks']}")
    #     lines.append("")
    #
    #     # Teammate's Hand (Player 1 relative)
    #     if self._env.num_agents > 1:
    #         lines.append("## Teammate's Hand (Player 1)")
    #         lines.append("*(Card identities known to you)*")
    #         for i, card in enumerate(obs.hand_info[1]): # Index 1 is first teammate
    #             lines.append(f"- Slot {i}: Card: *{card.get('card_identity', 'Unknown')}*, Hints(C:{card['color_hint']}, R:{card['rank_hint']}), Inferred Colors: {card['possible_colors']}, Inferred Ranks: {card['possible_ranks']}")
    #         lines.append("")
    #
    #
    #     lines.append("## Valid Actions")
    #     lines.append("*(Choose one action exactly as written)*")
    #     for action_desc in obs.legal_moves: # Use the descriptive list
    #         lines.append(f"- {action_desc}")
    #     lines.append("") # Add trailing newline
    #
    #     return "\n".join(lines)
