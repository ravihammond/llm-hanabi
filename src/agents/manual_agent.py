import numpy as np
import sys
import logging
from utils import utils
from pprint import pprint

from agents.agent import Agent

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
        valid_actions = np.where(legal_moves == 1)[0]
        if len(valid_actions) == 1:
            return legal_moves[0]

        valid_action_strings = {
            action_id: self._env.action_encoding.get(action_id, f"ID:{action_id}") 
            for action_id, i in enumerate(legal_moves) if i == 1
        }
        logger.debug("Valid actions for player %d: %s", self._player_idx, valid_action_strings)

        # Take action input from user
        while True:
            try:
                action_str = input(f"--- Player {self._player_idx}, Turn {turn} "
                    "--- Insert manual action ID: ")
                action = int(action_str)

                # Validate the chosen action
                if (
                    action >= 0
                    and action < len(legal_moves)
                    and legal_moves[action] == 1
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
