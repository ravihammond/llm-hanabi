from abc import ABC
import numpy as np
import sys
from jax import numpy as jnp
from pprint import pprint

class Agent(ABC):
    def __init__(self, env, player_idx):
        self._env = env
        self._player_idx = player_idx

    def act(self, obs, curr_player, turn, score, legal_moves, game_id):
        if curr_player != self._player_idx:
            return len(legal_moves) - 1

        action = self._act(obs, curr_player, turn, score, legal_moves, game_id)
 
        print("from agent, returning action:", action)

        return action

    def _act(self, obs, curr_player, turn, score, legal_moves, game_id):
        return NotImplementedError

