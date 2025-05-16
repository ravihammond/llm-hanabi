from agents.agent import Agent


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
        if curr_player != self._player_idx:
            return len(legal_moves[curr_player]) - 1
        if self._env.num_agents <= 3:
            return 5
        return 4
