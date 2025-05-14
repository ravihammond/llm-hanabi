# # -*- coding: utf-8 -*-
# from jaxmarl.environments.hanabi.hanabi import HanabiEnv
# import numpy as np
# from textwrap import dedent
# from pprint import pprint
# from typing import Any, Optional, Dict
# import chex
# from agents.prompt_builder import PromptBuilder
#
# from agents.base_llm_agent import BaseLLMAgent
# from agents.mappings import (
#     ID_TO_ACTION,
#     ID_TO_COLOR,
# )
# from persistence import GameRecorder
# from utils.llm_model_wrapper import LLMMode
#
# import logging # Use standard logging
# logger = logging.getLogger(__name__)
#
# class LLMAgent(BaseLLMAgent):
#     def __init__(
#         self,
#         env: HanabiEnv,
#         player_idx: int,
#         agent_name: str = "LLMAgent",
#         h_group: int = 0,
#         llm_params: Dict[str, Any]={},
#     ):
#         """Initializes the LLMAgent."""
#         self._prompt_builder = PromptBuilder(env)
#         super().__init__(
#             env=env,
#             player_idx=player_idx,
#             agent_name=agent_name, # Pass specific name
#             h_group=h_group,
#             llm_params=llm_params
#         )
#         logger.debug(f"{self._agent_name} (Player {player_idx}) initialized.")


    # def _system_message(self) -> str:
    #     inflect_engine = inflect.engine()
    #     num_to_words = inflect_engine.number_to_words
    #     s_str = "s" if self._env.num_agents > 1 else ""
    #     system_message = dedent(
    #         f"You are playing the card game Hanabi, the {num_to_words(self._env.num_agents)} player variant. "
    #         f"Every turn I will give you the state of the game, the action{s_str} that your teammate{s_str} just took, your teammates hand{s_str}, and your hand. "
    #         "You will then need to choose an action to take based on the state of the game."
    #     )
    #     system_message += "\n\n[Start of Hanabi Game Rules]\n\n"
    #     system_message += self._prompt_builder.hanabi_rules()
    #     system_message += self._all_possible_actions()
    #     system_message += "\n[End of Hanabi Game Rules]\n"
    #     if self._h_group:
    #         system_message += self._prompt_builder.conventions()
    #     return system_message
    #
    # def _all_possible_actions(self):
    #     prompt = dedent(
    #         "\n## Possible Actions:\n"
    #         "When you take an action, here are all of the possible actions you make take:\n"
    #     )
    #     prompt += self._action_list_prompt()
    #     return prompt
    #
    # def _action_list_prompt(self, obs=None, legal_only=False) -> str:
    #     allowed_actions = list(range(self._env.num_actions))
    #
    #     if legal_only:
    #         if obs is None:
    #             raise ValueError("obs must be provided when legal_only is True")
    #         allowed_actions = list(np.where(obs.legal_moves == 1)[0])
    #
    #     lines: list[str] = []
    #     action_id = 0
    #
    #     for slot in range(self._env.hand_size):
    #         if action_id in allowed_actions:
    #             lines.append(f"- Discard card in slot {slot} from your hand")
    #         action_id += 1
    #     for slot in range(self._env.hand_size):
    #         if action_id in allowed_actions:
    #             lines.append(f"- Play card in slot {slot} from your hand")
    #         action_id += 1
    #     for relative_player_idx in range(self._env.num_agents - 1):
    #         teammate_index = f" {relative_player_idx}" if self._env.num_agents > 2 else ""
    #         for color in range(self._env.num_colors):
    #             if action_id in allowed_actions:
    #                 lines.append(f"- Clue {ID_TO_COLOR[color].lower()} to teammate{teammate_index}")
    #             action_id += 1
    #         for rank in range(1, self._env.num_ranks + 1):
    #             if action_id in allowed_actions:
    #                 lines.append(f"- Clue rank {rank} to teammate{teammate_index}")
    #             action_id += 1
    #
    #     return "\n".join(lines) + "\n"
    #
    # def _observation_prompt(self, obs):
    #     prompt = ""
    #     prompt += self._build_header(obs)
    #     prompt += self._build_fireworks_section(obs)
    #     prompt += self._build_discards_section(obs)
    #     prompt += self._build_last_action_section(obs)
    #     prompt += self._build_hands_section(obs)
    #     prompt += self._build_valid_actions_section(obs)
    #     prompt += self._build_last_action_section(obs)
    #     return prompt
    #
    # def _build_header(self, obs):
    #     lines = []
    #     lines.append("# Hanabi Game State\n")
    #     lines.append("## General Info")
    #     lines.append(f"- Game Turn: {obs.game_turn}")
    #     lines.append(f"- Score: {obs.score}")
    #     lines.append(f"- Life Tokens: {obs.lives}")
    #     lines.append(f"- Clue Tokens: {obs.information_tokens}")
    #     lines.append(f"- Deck Size: {obs.cards_in_deck}")
    #     lines.append("\n")
    #     return "\n".join(lines)
    #
    # def _build_fireworks_section(self, obs):
    #     lines = []
    #     lines.append("## Fireworks")
    #     lines.append("*(Last card played on each stack, 0 means no card has been played on that stack yet)*")
    #
    #     fw_str = ", ".join([f"{ID_TO_COLOR[i]}:{rank}" for i, rank in enumerate(obs.fireworks)])
    #     lines.append(f"- Current Stacks: {fw_str}")
    #     lines.append("\n")
    #     return "\n".join(lines)
    #
    # def _build_discards_section(self, obs):
    #     lines = []
    #     lines.append("## Discard Pile")
    #     lines.append(f"- cards: {', '.join(obs.discards) if obs.discards else 'No cards have been discarded yet'}")
    #     lines.append("\n")
    #     return "\n".join(lines)
    #
    # def _build_last_action_section(self, obs):
    #     if obs.game_turn == 0:
    #         return ""
    #
    #     lines = []
    #     lines.append("## Teammate's Last Action On Previous Turn")
    #     last_action = obs.last_action
    #     last_action_type = last_action.get('move_type', 'Unknown')
    #     details = f"Type: {last_action_type}"
    #     if last_action_type == "Play":
    #         details += f", Slot: {last_action['pos_played_discarded']}, Card: {last_action['played_discarded_card']}, Success: {last_action['card_played_score']}"
    #     elif last_action_type == "Discard":
    #         details += f", Slot: {last_action['pos_played_discarded']}, Card: {last_action['played_discarded_card']}, Clue Tokens Gained: {last_action['added_info_tokens']}"
    #     elif last_action_type == "Clue Colour":
    #         details += f", Clue: {last_action['color_revealed']}, Affected Slots In Your Hand: {last_action['reveal_outcome_indices']}"
    #     elif last_action_type == "Clue Rank":
    #         details += f", Clue: {last_action['rank_revealed']}, Affected Slots In Your Hand: {last_action['reveal_outcome_indices']}"
    #     lines.append(f"- {details}")
    #     lines.append("\n")
    #     return "\n".join(lines)
    #
    # def _build_hands_section(self, obs):
    #     lines = []
    #
    #     lines.append(f"## Your Hand")
    #     lines.append("*(Card identities unknown to you)*")
    #     for slot, card in enumerate(obs.hand_info[self._player_idx]):
    #         self._append_card_line(lines, slot, card)
    #     lines.append("")
    #
    #     for offset in range(1, self._env.num_agents):
    #         idx = (self._player_idx + offset) % self._env.num_agents
    #         lines.append(f"## Teammate {idx - 1}'s Hand")
    #         lines.append("*(Card identities known to you)*")
    #         for slot, card in enumerate(obs.hand_info[idx]):
    #             self. _append_card_line(lines, slot, card)
    #         lines.append("")
    #
    #     lines.append("\n")
    #     return "\n".join(lines)
    #
    # def _append_card_line(self, lines, slot, card):
    #     colours_str = f"[{', '.join(card['possible_colors'])}]"
    #     identity    = f" Card: *{card.get('card_identity', '')}*," if 'card_identity' in card else ""
    #     lines.append(
    #         f"- Slot {slot}:{identity} "
    #         f"Clues(Color:{card['color_clue']}, Rank:{card['rank_clue']}), "
    #         f"Possible Colors: {colours_str}, Possible Ranks: {card['possible_ranks']}"
    #     )
    # def _build_valid_actions_section(self, obs):
    #     lines = []
    #     lines.append("## Valid Actions")
    #     lines.append("*(Choose one action exactly as written)*")
    #     lines.append(self._action_list_prompt(obs, legal_only=True))
    #     return "\n".join(lines)
    #
    # def _instruction_prompt(self):
    #     prompt = dedent(
    #         f"\n# Your Instruction:\n"
    #         "Please consider all of the Rules and the current Game State, and decide on the best action to take from the \"Valid Actions\" list."
    #     )
    #     return prompt
