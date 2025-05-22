from abc import ABC, abstractmethod
from typing import cast

import jax.numpy as jnp
from jaxmarl import make
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

JaxDict = dict[str, jnp.ndarray]

class Environment(ABC):
    def __init__(
        self,
        num_agents: int=2,
        num_colors: int=5,
        num_ranks: int=5,
        hand_size: int=5,
        max_info_tokens: int=8,
        max_life_tokens: int=3,
        num_cards_of_rank: list[int]=[5, 2, 2, 2, 1],
    ) -> None:
        self._hanabi_env: HanabiEnv = cast(HanabiEnv, make(
            "hanabi",
            num_agents=num_agents,
            num_colors=num_colors,
            num_ranks=num_ranks,
            hand_size=hand_size,
            max_info_tokens=max_info_tokens,
            max_life_tokens=max_life_tokens,
            num_cards_of_rank=num_cards_of_rank
        ))

        self._controlling_agents: list[str] = [
            f"agent_{agent_idx}" for agent_idx in range(num_agents)
        ]

        self._game_id: int = -1

        self._obs: JaxDict = {}
        self._legal_moves: JaxDict = {}

    @property
    def hanabi_env(self) -> HanabiEnv:
        return self._hanabi_env

    @property
    def controlling_agents(self) -> list[str]:
        return self._controlling_agents

    @property
    def game_id(self) -> int:
        return self._game_id

    def initial_obs(self) -> tuple[JaxDict, JaxDict]:
        if not self._obs or not self._legal_moves:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self._obs, self._legal_moves

    @abstractmethod
    def step(self, action: dict[str, int]) -> tuple[JaxDict, float, bool, JaxDict]:
        raise NotImplementedError("Subclasses must implement this method.")

