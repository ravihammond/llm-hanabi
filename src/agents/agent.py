from abc import ABC

class Agent(ABC):
    def __init__(self, env, player_idx):
        self._env = env
        self._player_idx = player_idx

    def act(
        self,
        obs_vector,
        last_obs_vector,
        curr_player,
        turn, score,
        legal_moves,
        game_id,
    ) -> int:
        raise NotImplementedError

