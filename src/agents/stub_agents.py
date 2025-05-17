import numpy as np
import random

from agents.agent import Agent


class RandomAgent(Agent):
    def __init__(self, env, player_idx):
        Agent.__init__(self, env, player_idx)

    def act(
        self,
        obs_vector,
        last_obs_vector,
        curr_player,
        turn, score,
        legal_moves,
        game_id,
    ) -> int:
        valid_actions = np.where(legal_moves == 1)[0]
        if len(valid_actions) == 1:
            return valid_actions[0]
        return random.choice(valid_actions)


class Play0Agent(Agent):
    def __init__(self, env, player_idx):
        Agent.__init__(self, env, player_idx)

    def act(
        self,
        obs_vector,
        last_obs_vector,
        curr_player,
        turn, score,
        legal_moves,
        game_id,
    ) -> int:
        valid_actions = np.where(legal_moves == 1)[0]
        if len(valid_actions) == 1:
            return valid_actions[0]
        if self._env.num_agents <= 3:
            return 5
        return 4

