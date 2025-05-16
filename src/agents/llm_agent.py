# -*- coding: utf-8 -*-
from jax import numpy as jnp
import numpy as np
import chex
from easydict import EasyDict as edict
from rapidfuzz import process, fuzz
from typing import Any, Tuple, Optional, List, Dict # Added Optional, List, Dict
import logging
from pprint import pprint

from agents.prompt_builder import PromptBuilder
logger = logging.getLogger(__name__)

from agents.agent import Agent
from utils.llm_model_wrapper import LLMModelWrapper, LLMMode
from utils.obs_vector_to_obs import obs_vector_to_obs
from persistence import GameRecorder # Allow Optional recorder

from agents.mappings import ACTION_TO_ID


class LLMAgent(Agent):
    def __init__(
        self,
        env,
        player_idx: int,
        agent_name: str = "BaseLLMAgent",
        h_group: int = 0,
        llm_params: Dict[str, Any]={},
    ):
        """Initializes the BaseLLMAgent."""
        super().__init__(env, player_idx) # Use super() for cleaner inheritance
        # --- Store recorder and agent_name ---
        self._agent_name = agent_name

        # Store LLM params to pass to wrapper
        self._h_group = h_group
        self._llm_params = llm_params
        self._prompt_builder = PromptBuilder(env, player_idx)

        # Initialize chat agent (which now takes recorder and agent_name)
        self._chat_agent = self._initialise_chat_agent()
        logger.info(f"Initialized {self._agent_name} (Player {self._player_idx})")

    def _initialise_chat_agent(self) -> LLMModelWrapper:
        """Initializes the LLMModelWrapper with schema, system message, and recorder."""
        def answer_validator_callback(
            response: Any,
            kwargs: Dict[str, Any],
        ) -> Tuple[bool, Any, str]:
            value_threshold = 80
            ambiguous_margin = 1

            action_value = response
            if not isinstance(action_value, str):
                return False, None, "The action value is not a string."

            action_value_lower = action_value.lower()
            value_options = kwargs["legal_action_strings"]

            # Fuzzy match the action value against the provided options.
            results = process.extract(
                action_value_lower, value_options, scorer=fuzz.ratio
            )
            results.sort(key=lambda x: x[1], reverse=True)

            if not results:
                return False, None, f"No value closely matches '{action_value}'."
            elif results[0][1] < value_threshold:
                best_value, best_score, _ = results[0]
                return (
                    False,
                    None,
                    f"No value closely matches '{action_value}'. Closest match: "
                    f"'{best_value}' with score {best_score:.2f}.",
                )

            best_value, best_score, _ = results[0]
            # Check for ambiguity between the top two matching values.
            if len(results) > 1:
                second_value, second_score, _ = results[1]
                if best_score - second_score <= ambiguous_margin:
                    diff = best_score - second_score
                    return (
                        False,
                        None,
                        f"Ambiguous match: top option '{best_value}' (score "
                        f"{best_score:.2f}), second '{second_value}' (score "
                        f"{second_score:.2f}), diff {diff:.2f}.",
                    )
            return True, best_value, ""

        response_schema = {
            "game_state": {
                "type": str,
                "content_instruction": (
                    "Provide a summary of the current game state. Include teammate "
                    "actions, your previous actions, and incorporate any outstanding key "
                    "reminders from earlier actions, if available, and any important "
                    "things to taken into account when choosing an action to take. How "
                    "do you interpret the meaning of the other players preious actions?"
                ),
                "validate": False,
            },
            "action_options": {
                "type": str,
                "content_instruction": (
                    "List the most promising action options from the "
                    "Valid Actions list, along with why each "
                    "of them are promising actions. Say the actions exactly as they "
                    "are written in the Valid Actions list."
                ),
                "validate": False,
            },
            "best_action": {
                "type": str,
                "content_instruction": (
                    "Select the best action to play right now. "
                    "Say the action exactly as it is written in the "
                    "Valid Actions list."
                ),
                "validator_callback": answer_validator_callback,
            },
            "rationale": {
                "type": str,
                "content_instruction": (
                    "Provide an explanation for why the selected action is the best "
                    "choice compared to the other options."
                ),
                "validate": False,
            },
            "key_reminders": {
                "type": str,
                "content_instruction": (
                    "Take into account the history of the game, all past actions, all "
                    "critical state observations, the best_action that you will play "
                    "on this turn, and provide a dot point list description of the "
                    "most important things that you need to remember for future turns."
                ),
                "validate": False,
            },
        }

        return LLMModelWrapper(
            response_schema=response_schema,
            system_message=self._prompt_builder.system_prompt(self._h_group),
            agent_name=self._agent_name,
            **self._llm_params,
        )

    def act(
        self,
        obs_vector: chex.Array,
        last_obs_vector: chex.Array,
        curr_player: int,
        turn: int,
        score: int,
        legal_moves: chex.Array,
        game_id: str,
        second_last_action: Optional[int] = None,
    ) -> int:
        valid_actions = np.where(legal_moves == 1)[0]
        if curr_player != self._player_idx:
            return valid_actions[0]

        obs = obs_vector_to_obs(
            self._env,
            self._player_idx,
            obs_vector,
            last_obs_vector,
            legal_moves,
            turn,
            score,
        )
        observation_prompt = self._prompt_builder.observation_prompt(obs)

        prompt = observation_prompt
        prompt += self._prompt_builder.instruction_prompt()
        legal_action_strings = self._prompt_builder.get_action_str_list(obs)

        try:
            result = self._chat_agent.step(
                prompt,
                game_id=game_id,
                turn_number=turn,
                player_index=self._player_idx,
                extra_kwargs={
                    "legal_action_strings": legal_action_strings,
                },
            )
        except ValueError as e:
            logger.error(f"[{self._agent_name}] LLM step failed after retries: {e}")
            return -1
        except Exception as e:
            logger.error(f"[{self._agent_name}] Unexpected error during LLM step: {e}", exc_info=True)
            return -1

        action_str = result["best_action"].lower()

        action_strings = self._prompt_builder.get_action_str_list()
        action_str_to_id = {
            action.lower(): id for id, action in enumerate(action_strings)
        }

        action_id = action_str_to_id[action_str]

        return action_id
