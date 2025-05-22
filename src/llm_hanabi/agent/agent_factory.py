# -*- coding: utf-8 -*-
"""Builds agent instances for the Hanabi simulation."""

import argparse
import logging
from typing import Any, Optional, Dict

from jaxmarl.environments.hanabi.hanabi import HanabiEnv
from llm_hanabi.persistence.recorder import GameRecorder

from .agent import Agent
from .manual_agent import ManualAgent
from .llm_agent import LLMAgent
from .stub_agents import RandomAgent, Play0Agent

logger = logging.getLogger(__name__)

class AgentFactory:
    @staticmethod
    def create(
        args: argparse.Namespace,
        agent_type: str,
        env: HanabiEnv,
        recorder: GameRecorder,
        player_idx: int,
        agent_name: str = "agent",
        h_group: int = 0,
    ) -> Agent:
        logger.info(
            "Building agent type '%s' for player %d (Name: %s, H-Group: %s)",
            agent_type, player_idx, agent_name, h_group
        )

        # Common parameters for most agents
        base_params = {
            "env": env,
            "player_idx": player_idx,
        }

        if agent_type == "manual":
            return ManualAgent(**base_params)

        elif agent_type == "llm":
            llm_params: Dict[str, Any] = {
                "model": args.model[player_idx],
                "recorder": recorder,
                "llm_mode": args.llm_mode[player_idx],
                "stub": int(args.llm_stub[player_idx]),
                "max_retries": args.max_retries,
            }
            llm_agent_params = {
                **base_params,
                "agent_name": agent_name,
                "h_group": h_group,
                "llm_params": llm_params,
            }
            if h_group not in [0, 1]:
                 raise ValueError(f"Invalid h_group '{h_group}' for agent type '{agent_type}'.")
            return LLMAgent(**llm_agent_params)

        elif agent_type == "random":
            return RandomAgent(**base_params)

        elif agent_type == "play_0":
            return Play0Agent(**base_params)

        else:
            logger.error("Unknown agent type specified: '%s'", agent_type)
            raise ValueError(f"Unknown agent type: {agent_type}")
