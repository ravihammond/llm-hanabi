# -*- coding: utf-8 -*-
"""Builds agent instances for the Hanabi simulation."""

import logging
from typing import Any, Optional

# --- Agent Implementations ---
# Import base class and specific agent types
from .agent import Agent # Assuming this is your base abstract class
from .manual_agent import ManualAgent
from .simple_llm_agent import SimpleLLMAgent
# from .verbose_llm_agent import VerboseLLMAgent # Uncomment if you have this class
from .stub_agents import Play0Agent # Assuming this exists from original code
# Import other agent types as needed...

# --- Persistence ---
# Import for type hinting and passing to agents
from persistence import GameRecorder

# --- Type Hinting ---
# Use a more specific type for the environment if available from jaxmarl
# from jaxmarl.environments.hanabi.hanabi import HanabiGame # Example

logger = logging.getLogger(__name__)

class AgentBuilder:
    """Factory class to build and configure different Hanabi agent instances."""

    def __init__(
        self,
        env: Any, # Replace Any with specific HanabiGame type hint if possible
        player_idx: int,
        model_name: Optional[str], # Model name only relevant for LLM agents
        verbose: int,
        self_verif_level: int, # Use the consistent name from run_game args
        recorder: Optional[GameRecorder], # Recorder instance, optional for non-LLM agents
        agent_name_base: str = "agent", # Base name (e.g., "llm_simple")
        # --- Optional: Add common LLM params if configurable here ---
        # temperature: float = 0.7,
        # max_tokens: Optional[int] = 512,
    ) -> None:
        """Initializes the AgentBuilder.

        Args:
            env: The Hanabi environment instance.
            player_idx: The index (0, 1, ...) of the player this agent represents.
            model_name: The identifier for the LLM model (if applicable).
            verbose: Verbosity level for agents that support it.
            self_verif_level: Level of self-verification (used by specific agents).
            recorder: The GameRecorder instance for logging (required by LLM agents).
            agent_name_base: The base name for the agent (e.g., "llm_simple").
                               The player index will be appended by the agent itself.
        """
        self._env = env
        self._player_idx = player_idx
        self._model_name = model_name
        self._verbose = verbose
        self._self_verif_level = self_verif_level
        self._recorder = recorder
        self._agent_name_base = agent_name_base # Store the base name
        # Store other params if added:
        # self._temperature = temperature
        # self._max_tokens = max_tokens

        logger.debug(
            "AgentBuilder initialized for Player %d (Base Name: %s, Model: %s)",
            player_idx, agent_name_base, model_name
        )

    def build(self, agent_type: str) -> Agent:
        """Builds and returns an agent instance based on the specified type.

        Args:
            agent_type: The string identifier for the desired agent type
                       (e.g., "manual", "llm_simple").

        Returns:
            An initialized instance of the requested Agent subclass.

        Raises:
            ValueError: If the agent_type is unknown or if required parameters
                        (like recorder for LLM agents) are missing.
        """
        logger.info(
            "Building agent type '%s' for player %d (Base Name: %s)",
            agent_type, self._player_idx, self._agent_name_base
        )

        # Common parameters for most agents
        base_params = {
            "env": self._env,
            "player_idx": self._player_idx,
            "verbose": self._verbose,
        }

        # Parameters specific to LLM-based agents
        llm_params = {
            **base_params, # Inherit base parameters
            "model_name": self._model_name,
            "recorder": self._recorder, # Pass the recorder
            "agent_name": self._agent_name_base, # Pass the base name
            # Note: Agents themselves append player_idx to agent_name now
            # Add other LLM params if passed via __init__
            # "temperature": self._temperature,
            # "max_tokens": self._max_tokens,
        }

        # --- Agent Instantiation Logic ---

        if agent_type == "manual":
            # Manual agent likely doesn't need recorder, model, etc.
            return ManualAgent(**base_params)

        elif agent_type == "llm_simple":
            if not self._recorder:
                raise ValueError(f"GameRecorder instance is required for LLM agent type '{agent_type}'")
            if not self._model_name:
                 raise ValueError(f"Model name is required for LLM agent type '{agent_type}'")
            # SimpleLLMAgent doesn't use self_verif_level in its current __init__
            return SimpleLLMAgent(**llm_params)

        # Example: Assuming you have a VerboseLLMAgent that uses self_verif_level
        # elif agent_type == "llm_verbose":
        #     if not self._recorder:
        #         raise ValueError(f"GameRecorder instance is required for LLM agent type '{agent_type}'")
        #     if not self._model_name:
        #         raise ValueError(f"Model name is required for LLM agent type '{agent_type}'")
        #     # Add parameters specific to this agent if needed
        #     verbose_llm_params = {**llm_params, "self_verif_level": self._self_verif_level}
        #     # return VerboseLLMAgent(**verbose_llm_params) # Uncomment if class exists
        #     logger.warning("VerboseLLMAgent class not found or commented out.")
        #     raise ValueError(f"Agent type '{agent_type}' specified but implementation missing/commented.")


        elif agent_type == "play_0":
            # Stub agent likely doesn't need recorder, model, etc.
            # Ensure Play0Agent constructor matches base_params
            return Play0Agent(**base_params)

        # Add elif blocks for other agent types here...

        else:
            # Handle unknown agent types gracefully
            logger.error("Unknown agent type specified: '%s'", agent_type)
            raise ValueError(f"Unknown agent type: {agent_type}")
