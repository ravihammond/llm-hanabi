from agents.agent import Agent


class Play0Agent(Agent):
    def __init__(self, env, player_idx):
        Agent.__init__(self, env, player_idx)

    def _act( self, obs, curr_player, turn, score, legal_moves, game_id):
        if curr_player != self._player_idx:
            return len(legal_moves[curr_player]) - 1
        if self._env.num_agents <= 3:
            return 5
        return 4
