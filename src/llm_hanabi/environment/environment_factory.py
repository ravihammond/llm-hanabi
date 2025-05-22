import argparse
import logging
import numpy as np

from llm_hanabi.environment.environment import Environment
from llm_hanabi.environment.local_environment import LocalEnvironment
from llm_hanabi.environment.ah2ac2_environment import AH2AC2Environment

logger = logging.getLogger(__name__)

class EnvironmentFactory:
    @staticmethod
    def create(
        args: argparse.Namespace,
        game_idx: int,
    ) -> Environment:
        environment_type = args.environment_type
        logger.info("Building environment type '%s'", environment_type)

        num_cards_of_rank = [int(x) for x in args.num_cards_of_rank.split(",")]
        hand_size = int(args.hand_size) if args.hand_size != "None" else None
        base_params = {
            "num_agents": args.num_agents,
            "num_colors": args.num_colors,
            "num_ranks": args.num_ranks,
            "hand_size": hand_size,
            "max_info_tokens": args.max_info_tokens,
            "max_life_tokens": args.max_life_tokens,
            "num_cards_of_rank": np.array(num_cards_of_rank),
        }

        if environment_type == "local":
            local_params = {
                **base_params,
                "game_idx": game_idx,
            }
            return LocalEnvironment(**local_params)
        elif environment_type == "ah2ac2":
            ah2ac2_params = {
                **base_params,
                "test_mode": args.ah2ac2_test,
            }
            return AH2AC2Environment(**ah2ac2_params)
        else:
            logger.error("Unknown environment type specified: '%s'", environment_type)
            raise ValueError(f"Unknown environment type: {environment_type}")

