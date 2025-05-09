# -*- coding: utf-8 -*-
"""Builds agent instances for the Hanabi simulation."""

import logging
from typing import Any, Optional

from .agent import Agent
from .manual_agent import ManualAgent
from .simple_llm_agent import SimpleLLMAgent
from .stub_agents import Play0Agent

from persistence import GameRecorder
from utils.llm_model_wrapper import LLMMode

logger = logging.getLogger(__name__)

class AgentBuilder:
    """Factory class to build and configure different Hanabi agent instances."""

    def __init__(
        self,
        env: Any,
        player_idx: int,
        model_name: Optional[str],
        recorder: Optional[GameRecorder],
        agent_name: str = "agent",
        llm_mode: Optional[LLMMode] = "full_chat",
        h_group: int = 0,
    ) -> None:
        """Initializes the AgentBuilder.

        Args:
            env: The Hanabi environment instance.
            player_idx: The index (0, 1, ...) of the player this agent represents.
            model_name: The identifier for the LLM model (if applicable).
            recorder: The GameRecorder instance for logging (required by LLM agents).
            agent_name_base: The base name for the agent (e.g., "llm").
                               The player index will be appended by the agent itself.
            llm_mode: The history mode ('full_chat' or 'single_turn') for LLM agents.
        """
        self._env = env
        self._player_idx = player_idx
        self._model_name = model_name
        self._recorder = recorder
        self._agent_name = agent_name
        self._llm_mode = llm_mode
        self._h_group = h_group

        logger.debug(
            "AgentBuilder initialized for Player %d (Name: %s, Model: %s, Mode: %s, H-Group: %s)",
            player_idx, agent_name, model_name, llm_mode, h_group
        )

    def build(self, agent_type: str) -> Agent:
        """Builds and returns an agent instance based on the specified type.

        Args:
            agent_type: The string identifier for the desired agent type
                       (e.g., "manual", "llm").

        Returns:
            An initialized instance of the requested Agent subclass.

        Raises:
            ValueError: If the agent_type is unknown or if required parameters
                        (like recorder for LLM agents) are missing.
        """
        logger.info(
            "Building agent type '%s' for player %d (Name: %s)",
            agent_type, self._player_idx, self._agent_name
        )

        # Common parameters for most agents
        base_params = {
            "env": self._env,
            "player_idx": self._player_idx,
        }

        # Parameters specific to LLM-based agents
        llm_params = {
            **base_params,
            "model_name": self._model_name,
            "recorder": self._recorder,
            "agent_name": self._agent_name,
            "llm_mode": self._llm_mode,
            "h_group": self._h_group,
        }

        if agent_type == "manual":
            return ManualAgent(**base_params)

        elif agent_type == "llm":
            if not self._recorder:
                raise ValueError(f"GameRecorder instance is required for LLM agent type '{agent_type}'")
            if not self._model_name:
                 raise ValueError(f"Model name is required for LLM agent type '{agent_type}'")
            if self._llm_mode not in ["full_chat", "single_turn"]:
                 raise ValueError(f"Invalid llm_mode '{self._llm_mode}' for agent type '{agent_type}'.")
            if self._h_group not in [0, 1]:
                 raise ValueError(f"Invalid h_group '{self._h_group}' for agent type '{agent_type}'.")
            return SimpleLLMAgent(**llm_params)

        elif agent_type == "play_0":
            return Play0Agent(**base_params)

        else:
            logger.error("Unknown agent type specified: '%s'", agent_type)
            raise ValueError(f"Unknown agent type: {agent_type}")
