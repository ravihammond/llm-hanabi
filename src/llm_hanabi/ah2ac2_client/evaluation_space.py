import logging
import os
import requests

from dotenv import load_dotenv
from enum import Enum
from typing import Union
from pydantic import BaseModel
from llm_hanabi.ah2ac2_client.evaluation_environment import EvaluationEnvironment

logging.basicConfig(level=logging.INFO)


load_dotenv()  # take environment variables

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
    DEFAULT_BASE_URL = "proxy.ah2ac2.com"
    BASE_URL_ENV_VAR = "AH2AC2_EVALUATION_BASE_URL"

    def __init__(self, submission_key: str) -> None:
        self.submission_key: str = submission_key
        self.evaluation_environment: Union[EvaluationEnvironment, None] = None

        self.__base_url: str = os.getenv(self.BASE_URL_ENV_VAR, self.DEFAULT_BASE_URL)

    def next_environment(self) -> EvaluationEnvironment:
        if self.evaluation_environment is not None and not self.evaluation_environment.done:
            raise Exception("Previous environment is still active.")

        url = f"{self.__base_url}/play-next?submission_key={self.submission_key}"
        self.evaluation_environment: EvaluationEnvironment = EvaluationEnvironment(url)
        return self.evaluation_environment

    def new_test_environment(self, num_players: int, candidate_position: list[int]) -> EvaluationEnvironment:
        url = f"{self.__base_url}/play-random-agent?num_players={num_players}"
        for candidate_position in candidate_position:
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
