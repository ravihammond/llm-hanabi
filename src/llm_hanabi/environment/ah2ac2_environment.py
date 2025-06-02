import argparse
import logging
import os
import requests
import jax.numpy as jnp

from dotenv import load_dotenv
from enum import Enum
from typing import Union, Optional, cast
from pydantic import BaseModel
from dotenv import find_dotenv, load_dotenv

from llm_hanabi.environment.environment import Environment
from llm_hanabi.ah2ac2_client.evaluation_environment import EvaluationEnvironment
from llm_hanabi.game_runner.run_game import LegalMovesArray

logger = logging.getLogger(__name__)

load_dotenv(find_dotenv())

JaxDict = dict[str, jnp.ndarray]


class AH2AC2Environment(Environment):
    def __init__(
        self,
        test_mode: bool=True,
        num_agents: int=2,
        **kwargs
    ):
        super().__init__(num_agents=num_agents, **kwargs)
        # submission_key = os.getenv("AH2AC2_TEST_API_KEY", "None")

        # test submission key 1
        # submission_key="9fe7f5024be689793c3782a85467793768061eb49cec4322bc7f9d9aaf1aecf8"

        # test dev API key
        # submission_key = "c5ff14decfe6495caff79fe7395839dc9dc6d1c8399911f0977b0242ac170003886a941dc2254e3b91e080c64b31a124"
        
        # Prod Deepseek 2p No conventions API Key
        # submission_key = "6ee4651891a64397b936f6213870a5caa3235cbc367f11f0b71b0242ac1800037ca7e9d7d8f743c58abe916fd75f1f22"
        
        # Prod Deepseek 2p with Hgroup conventions API Key
        # submission_key = "0b7fbcdf87484b2ab3cecba2123f2a1edb66681c367f11f0b71b0242ac180003ebc31f51cd6f4b25a76873db0c5de42d"

        # Prod Deepseek 3p No conventions API Key
        # submission_key = "34bcae9928cd4d3aa41253a8a93cc965bf3eea60367f11f0b71b0242ac1800033301cfa7d91f4f9eba24f576d008cfb2"

        # Prod Deepseek 3p with Hgroup conventions API Key
        submission_key = "c8f9008936f84cbea09238aa234969e0ee8d8916367f11f0b71b0242ac180003b12f9d03bbb24552a32a2e320fdb487b"

        env_space = EvaluationSpace(submission_key)

        if test_mode:
            self._agent_positions: list[int] = [0]
            self._ah2ac2_env = env_space.new_test_environment(
                num_agents, self._agent_positions
            )
        else:
            self._ah2ac2_env: EvaluationEnvironment = cast(
                EvaluationEnvironment, env_space.next_environment()
            )

        self._obs, self._legal_moves = self._ah2ac2_env.reset()

        self._controlling_agents: list[str] = \
            self._ah2ac2_env.info.candidate_controlling

        self._game_id: int = self._ah2ac2_env.info.game_id

        logger.info(f"Initialized {num_agents} Player AH2AC2 Environment Client (Test Mode: {test_mode})")

    def step(self, action: dict[str, int]) -> tuple[JaxDict, float, bool, JaxDict]:
        return self._ah2ac2_env.step(action)


class EnvironmentStatus(str, Enum):
    TODO = "TODO"
    ACTIVE = "ACTIVE"
    DONE = "DONE"


class EvaluationEnvironmentInfo(BaseModel):
    status: EnvironmentStatus
    score: Union[int, None]
    num_players: Union[int, None]
    candidate_controlling: list[str]


class EvaluationInfo(BaseModel):
    current_env: Union[EvaluationEnvironmentInfo, None] = None
    all_envs: list[EvaluationEnvironmentInfo] = []
    human_ai_eval_done: bool | None = False


class EvaluationSpace:
    # Only annotation for this attribute:
    # DEFAULT_BASE_URL = "proxy.ah2ac2.com"
    DEFAULT_BASE_URL = "prod-proxy.ah2ac2.com"
    # DEFAULT_BASE_URL = "dev-proxy.ah2ac2.com"
    BASE_URL_ENV_VAR = "AH2AC2_EVALUATION_BASE_URL"
    evaluation_environment: Optional[EvaluationEnvironment] = None

    def __init__(self, submission_key: str) -> None:
        self.submission_key = submission_key
        # Just an assignment here, no annotation
        self.evaluation_environment = None
        self.__base_url: str = os.getenv(self.BASE_URL_ENV_VAR, self.DEFAULT_BASE_URL)

    def next_environment(self) -> EvaluationEnvironment:
        if self.evaluation_environment is not None and not self.evaluation_environment.done:
            raise Exception("Previous environment is still active.")
        url = f"{self.__base_url}/play-next?submission_key={self.submission_key}"
        # No annotation here either:
        self.evaluation_environment = EvaluationEnvironment(url)
        return self.evaluation_environment

    def new_test_environment(
            self, num_players: int, candidate_positions: list[int]
    ) -> EvaluationEnvironment:
        url = f"{self.__base_url}/play-random-agent?num_players={num_players}"
        for candidate_position in candidate_positions:
            url += f"&candidate_positions={candidate_position}"
        url += f"&test_submission_key={self.submission_key}"

        self.evaluation_environment = EvaluationEnvironment(url)
        return self.evaluation_environment

    @property
    def info(self) -> EvaluationInfo:
        """
        Get information about the evaluation process based on the submission key.
        """
        url = f"https://{self.__base_url}/evaluation-info/{self.submission_key}"
        return EvaluationInfo(**requests.get(url).json())
