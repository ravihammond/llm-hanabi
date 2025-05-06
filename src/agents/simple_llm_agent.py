# -*- coding: utf-8 -*-
import numpy as np
from textwrap import dedent
from pprint import pprint
from typing import Optional
import chex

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
from utils.llm_model_wrapper import LLMMode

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
        max_tokens: Optional[int] = None,
        llm_mode: LLMMode = "full_chat",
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
            llm_mode=llm_mode,
        )
        logger.debug(f"{self._agent_name} (Player {player_idx}) initialized.")

    def _system_message(self) -> str:
        """Provides the system message for the simple LLM agent."""
        # Use f-string for consistency if needed, dedent is good
        return dedent(
            f"{PLAYER_SYSTEM_MESSAGE}\n\n"
            f"{HANABI_RULES}"
        )

    def _act(
        self,
        obs_vector: chex.Array,
        curr_player: int,
        turn: int,
        score: int,
        legal_moves_arr: chex.Array,
        game_id: str,
    ) -> int:
        valid_actions = np.where(legal_moves_arr == 1)[0]
        if curr_player != self._player_idx:
            return valid_actions[0]

        obs = self._obs_vector_to_obs(obs_vector, legal_moves_arr, turn, score)

        observation_prompt = self._observation_prompt(obs)

        prompt = observation_prompt
        prompt += dedent(
            f"\n\nPlease consider this entire observation and decide on the best "
            "next action to take from the 'Valid Actions' list. "
        )
        prompt += dedent(
            "You cannot play or discard cards from your teammate's hand. Only play a card from your hand if you are certain it is playable based on hints or deduction. Check fireworks status before playing.\n"
            "When hints are available for your cards (e.g., 'Colour Hint: Blue' or 'Number Hint: 3'), use them. Evaluate possibilities like 'Colours: [Blue]' or 'Ranks: [3]'.\n"
            "When only one life remains, be extremely cautious about playing cards.\n\n"
        )
        prompt += "\n"

        result = self._step(
            agent=self._chat_agent,
            prompt=prompt,
            game_id=game_id,
            turn=turn
        )
        action = result["best_action"].lower()
        action_id = ACTION_TO_ID[action]

        return action_id

    def _observation_prompt(self, obs):
        prompt = ""
        prompt += self._build_header(obs)
        prompt += self._build_fireworks_section(obs)
        prompt += self._build_discards_section(obs)
        prompt += self._build_last_action_section(obs)
        prompt += self._build_hands_section(obs)
        prompt += self._build_valid_actions_section(obs)
        return prompt

    def _build_header(self, obs):
        lines = []
        lines.append("# Hanabi Game State\n")
        lines.append("## General Info")
        lines.append(f"- Game Turn: {obs.game_turn}")
        lines.append(f"- Score: {obs.score}")
        lines.append(f"- Lives: {obs.lives}")
        lines.append(f"- Info Tokens: {obs.information_tokens}")
        lines.append(f"- Deck Size: {obs.cards_in_deck}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_fireworks_section(self, obs):
        lines = []
        lines.append("## Fireworks")
        lines.append("*(Last card played on each stack, 0 means no card has been played on that stack yet)*")

        fw_str = ", ".join([f"{ID_TO_COLOUR[i]}:{rank}" for i, rank in enumerate(obs.fireworks)])
        lines.append(f"- Current Stacks: {fw_str}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_discards_section(self, obs):
        lines = []
        lines.append("## Discard Pile")
        lines.append(f"- cards: {', '.join(obs.discards) if obs.discards else 'No cards have been discarded yet'}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_last_action_section(self, obs):
        if obs.game_turn == 0:
            return ""

        lines = []
        lines.append("## Last Action (Player {})".format((self._player_idx -1 + self._env.num_agents) % self._env.num_agents))
        last_action = obs.last_action
        last_action_type = last_action.get('move_type', 'Unknown')
        details = f"Type: {last_action_type}"
        if last_action_type == "Play":
            details += f", Slot: {last_action['pos_played_discarded']}, Card: {last_action['played_discarded_card']}, Success: {last_action['card_played_score']}"
        elif last_action_type == "Discard":
            details += f", Slot: {last_action['pos_played_discarded']}, Card: {last_action['played_discarded_card']}, Info Gained: {last_action['added_info_tokens']}"
        elif last_action_type == "Hint Colour":
            target_player_rel = (last_action['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
            target_str = "You" if target_player_rel == 0 else "Teammate"
            details += f", Hint: {last_action['color_revealed']}, To: {target_str}, Affected Slots: {last_action['reveal_outcome_indices']}"
        elif last_action_type == "Hint Rank":
            target_player_rel = (last_action['target_player_idx'] - self._player_idx + self._env.num_agents) % self._env.num_agents
            target_str = "You" if target_player_rel == 0 else "Teammate"
            details += f", Hint: {last_action['rank_revealed']}, To: {target_str}, Affected Slots: {last_action['reveal_outcome_indices']}"
        lines.append(f"- {details}")
        lines.append("\n")
        return "\n".join(lines)

    def _build_hands_section(self, obs):
        lines = []

        hand_order = [
            (obs.hand_info[self._player_idx],
            f"Your Hand (Player {self._player_idx} - You)",
            "unknown"),
            (obs.hand_info[(self._player_idx + 1) % self._env.num_agents],
            f"Teammate's Hand (Player {(self._player_idx + 1) % self._env.num_agents})",
            "known")
        ]

        for hand, header_title, known_str in hand_order:
            lines.append(f"## {header_title}")
            lines.append(f"*(Card identities {known_str} to you)*")
            for i, card in enumerate(hand):
                colors_str = f"[{', '.join(card['possible_colors'])}]"
                card_identity = f" Card: *{card['card_identity']}*," if "card_identity" in card.keys() else ""
                lines.append(f"- Slot {i}:{card_identity} Hints(Color:{card['color_hint']}, Rank:{card['rank_hint']}), Possible Colors: {colors_str}, Possible Ranks: {card['possible_ranks']}")
            lines.append("")
        lines.append("\n")

        return "\n".join(lines)

    def _build_valid_actions_section(self, obs):
        lines = []
        lines.append("## Valid Actions")
        lines.append("*(Choose one action exactly as written)*")

        valid_actions = np.where(obs.legal_moves == 1)[0]
        legal_moves_text = [
            f"{ID_TO_ACTION[action]}"
            for action in valid_actions
        ]
        for action_text in legal_moves_text:
            lines.append(f"- {action_text}")

        return "\n".join(lines)
