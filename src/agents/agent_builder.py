from agents.manual_agent import ManualAgent
from agents.verbose_llm_agent import VerboseLLMAgent
from agents.simple_llm_agent import SimpleLLMAgent
from agents.stub_agents import Play0Agent

class AgentBuilder():
    def __init__(
        self,
        env,
        player_idx,
        model_name,
        verbose=1,
        self_verification=0
    ) -> None:
        self._env = env
        self._player_idx = player_idx
        self._model_name = model_name
        self._verbose = verbose
        self._self_verification = self_verification

    def build(self, version):
        if version == "manual":
            return ManualAgent(
                self._env,
                self._player_idx,
            )
        elif version == "llm_verbose":
            return VerboseLLMAgent(
                self._env,
                self._player_idx,
                self._model_name,
                self._verbose,
                self._self_verification,
            )
        elif version == "llm_simple":
            return SimpleLLMAgent(
                self._env,
                self._player_idx,
                self._model_name,
                self._verbose,
            )
        elif version == "play_0":
            return Play0Agent(
                self._env,
                self._player_idx,
            )
        else:
            print("Error: unknown agent version:", version)
            exit()
