import random, types, json
from typing import Protocol, List, Dict, Any
import litellm
from pprint import pprint
import numpy as np

from agents.mappings import ACTION_TO_ID


class CompletionProvider(Protocol):
    def completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> Any: ...


class LiteLLMProvider(CompletionProvider):
    def completion(self, model: str, messages: List[Dict[str, str]], **params):
        return litellm.completion(model=model, messages=messages, **params)


class StubProvider(CompletionProvider):
    def completion(self, model: str, messages: List[Dict[str, str]], **params):
        legal_action_strings = params["legal_action_strings"]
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

