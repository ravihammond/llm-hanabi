import numpy as np
import sys
import logging

from agents.agent import Agent
from agents.mappings import ID_TO_ACTION

logger = logging.getLogger(__name__)


class ManualAgent(Agent):
    def __init__(self, env, player_idx):
        Agent.__init__(self, env, player_idx)
        logger.info(f"ManualAgent initialized for player {player_idx}.")

    def act(
        self,
        obs_vector,
        last_obs_vector,
        curr_player,
        turn, score,
        legal_moves,
        game_id,
    ) -> int:
        valid_actions_str = [
            (a, self._env.action_encoding.get(a, f"ID:{a}")) 
            for a in np.where(legal_moves[curr_player] == 1)[0]
        ]
        logger.debug("Valid actions for player %d: %s", self._player_idx, valid_actions_str)

        if curr_player != self._player_idx:
            return len(legal_moves[curr_player]) - 1

        # Take action input from user
        while True:
            try:
                action_str = input(f"--- Player {self._player_idx}, Turn {turn} "
                    "--- Insert manual action ID: ")
                action = int(action_str)

                # Validate the chosen action
                if (
                    action >= 0
                    and action < len(legal_moves[curr_player])
                    and legal_moves[curr_player][action] == 1
                ):
                    logger.info(
                        f"Player {self._player_idx} "
                        f"chose manual action: {action} "
                        f"({self._env.action_encoding.get(action, f'ID:{action}')})"
                    )
                    break
                else:
                    logger.warning(f"Invalid or illegal action chosen: {action}. "
                        "Please choose from valid action IDs shown above.")

            except KeyboardInterrupt:
                logger.warning("KeyboardInterrupt detected. Exiting.")
                sys.exit(0)
            except ValueError:
                logger.warning("Invalid input format. Please enter a whole "
                    "number (action ID).", exc_info=False)
            except Exception as e:
                logger.error(f"An unexpected error occurred during manual "
                    "action input: {e}. Retrying.", exc_info=True)

        return action
