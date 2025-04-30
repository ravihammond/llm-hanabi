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
    ID_TO_RANK # Added ID_TO_RANK
)
# --- Import Recorder ---
from persistence import GameRecorder

import logging # Use standard logging
logger = logging.getLogger(__name__)

class SimpleLLMAgent(BaseLLMAgent):
    def __init__(
        self,
        env,
        player_idx: int,
        model_name: str,
        verbose: int,
        # --- Add recorder and agent_name ---
        recorder: Optional[GameRecorder] = None,
        agent_name: str = "SimpleLLMAgent",
        # Pass LLM params if needed
        temperature: float = 0.7,
        max_tokens: Optional[int] = 512,
    ):
        """Initializes the SimpleLLMAgent."""
        # --- Pass recorder and agent_name to BaseLLMAgent ---
        super().__init__(
            env=env,
            player_idx=player_idx,
            model_name=model_name,
            verbose=verbose,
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
        legal_moves_arr: chex.Array, # Binary array
        turn: int,
        score: int,
        # --- Add game_id ---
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


    def _observation_prompt(self, obs) -> str:
        """Formats the observation dictionary into a string prompt."""
        # --- Use the refined observation structure from BaseLLMAgent ---
        lines = []
        lines.append("# Hanabi Game State\n")
        lines.append("## General Info")
        lines.append(f"- Turn: {obs.game_turn}, Score: {obs.score}, Lives: {obs.lives}, Info Tokens: {obs.information_tokens}, Deck Size: {obs.cards_in_deck}")
        lines.append("")

        lines.append("## Fireworks")
        fw_str = ", ".join([f"{ID_TO_COLOUR[i]}:{rank}" for i, rank in enumerate(obs.fireworks)])
        lines.append(f"- Current: {fw_str}")
        lines.append("")

        lines.append("## Discard Pile")
        lines.append(f"- Cards: {', '.join(obs.discards) if obs.discards else 'Empty'}")
        lines.append("")

        if obs.last_action:
            lines.append("## Last Action (Player {})".format((self._player_idx -1 + self._env.num_agents) % self._env.num_agents)) # Show who acted last relative to self
            la = obs.last_action
            la_type = la.get('move_type', 'Unknown')
            details = f"Type: {la_type}"
            if la_type == "Play":
                 details += f", Slot: {la['pos_played_discarded']}, Card: {la['played_discarded_card']}, Success: {la['card_played_score']}"
            elif la_type == "Discard":
                 details += f", Slot: {la['pos_played_discarded']}, Card: {la['played_discarded_card']}, Info Gained: {la['added_info_tokens']}"
            elif la_type == "Hint Colour":
                 target_player_rel = (la['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
                 target_str = "You" if target_player_rel == 0 else "Teammate"
                 details += f", Hint: {la['color_revealed']}, To: {target_str}, Affected Slots: {la['reveal_outcome_indices']}"
            elif la_type == "Hint Rank":
                 target_player_rel = (la['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
                 target_str = "You" if target_player_rel == 0 else "Teammate"
                 details += f", Hint: {la['rank_revealed']}, To: {target_str}, Affected Slots: {la['reveal_outcome_indices']}"
            lines.append(f"- {details}")
            lines.append("")


        # Your Hand (Player 0 relative)
        lines.append("## Your Hand (Player 0 - You)")
        lines.append("*(Card identities unknown to you)*")
        for i, card in enumerate(obs.hand_info[0]): # Index 0 is self in player-relative view
            lines.append(f"- Slot {i}: Hints(C:{card['color_hint']}, R:{card['rank_hint']}), Possible Colors: {card['possible_colors']}, Possible Ranks: {card['possible_ranks']}")
        lines.append("")

        # Teammate's Hand (Player 1 relative)
        if self._env.num_agents > 1:
            lines.append("## Teammate's Hand (Player 1)")
            lines.append("*(Card identities known to you)*")
            for i, card in enumerate(obs.hand_info[1]): # Index 1 is first teammate
                lines.append(f"- Slot {i}: Card: *{card.get('card_identity', 'Unknown')}*, Hints(C:{card['color_hint']}, R:{card['rank_hint']}), Inferred Colors: {card['possible_colors']}, Inferred Ranks: {card['possible_ranks']}")
            lines.append("")


        lines.append("## Valid Actions")
        lines.append("*(Choose one action exactly as written)*")
        for action_desc in obs.legal_moves: # Use the descriptive list
            lines.append(f"- {action_desc}")
        lines.append("") # Add trailing newline

        return "\n".join(lines)
