import random, types, json
from typing import Protocol, List, Dict, Any
import os
os.environ["LITELLM_LOG"] = "ERROR"
import litellm
import logging
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
from litellm.cost_calculator import completion_cost

logger = logging.getLogger(__name__)

class CompletionProvider(Protocol):
    def completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Any: ...

    def cost(self, completion_response: Any, **kwargs: Any) -> float: ...


class LiteLLMProvider(CompletionProvider):
    def completion(self, model: str, messages: List[Dict[str, str]], **kwargs):
        return litellm.completion(model=model, messages=messages, **kwargs)

    def cost(self, completion_response: Any, **kwargs) -> float:
        try:
            return completion_cost(completion_response=completion_response, **kwargs)
        except Exception:
            logger.warning("No calculating cost available")
            return 0.0


class StubProvider(CompletionProvider):
    def completion(self, model: str, messages: List[Dict[str, str]], **kwargs):
        legal_action_strings = kwargs["legal_action_strings"]
        random_action_str = random.choice(legal_action_strings)

        response_dict = {
            "game_state": "stub",
            "action_options": "stub",
            "best_action": random_action_str,
            "rationale": "stub",
            "key_reminders": "stub"
        }

        content = json.dumps(response_dict)

        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content=content),
                finish_reason="stop"
            )],
            usage=types.SimpleNamespace(prompt_tokens=0, completion_tokens=0),
        )

    def cost(self, completion_response: Any, **kwargs) -> float:
        return 1.0

