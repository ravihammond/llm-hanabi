import os
import json
import traceback  # <-- New import for stacktrace output
from typing import Any, List, Optional, Tuple, Callable
from dotenv import load_dotenv, find_dotenv
from httpx import Response
from litellm import completion
from rapidfuzz import process, fuzz
import pprint

from utils.json_validator import JsonValidator, SchemaDefinition
from utils.utils import bcolors

# Load environment variables from a .env file.
load_dotenv(find_dotenv())
os.environ["OPENROUTER_API_KEY"] = str(os.getenv("OPENROUTER_API_KEY"))


class LLMModelWrapper:
    def __init__(
        self,
        response_schema: SchemaDefinition,
        system_message: str,
        model: str = "google/palm-2-chat-bison",
        verbose: int = 1,
        agent_name: str = "",
        max_retries: int = 3,
    ) -> None:
        self._model = model
        self._response_validator = JsonValidator(response_schema)
        self._messages = [{"role": "system", "content": system_message}]
        self._verbose = verbose
        self._agent_name = agent_name
        self._max_retries = max_retries

        if verbose >= 1:
            print(f"LLM Model Created. Name: {agent_name}, Model: {model}")

        if self._verbose >= 2:
            print(
                f"\n{bcolors.OKBLUE}<{self._agent_name} System Prompt>{bcolors.ENDC}"
            )
            print(system_message)

    def _chat_completion(self, messages: List[dict]) -> Any:
        return completion(model=f"openrouter/{self._model}", messages=messages)

    def step(self, prompt: str, value_options: List[str]) -> Optional[str]:
        json_instructions = self._create_json_instructions()

        # Append the JSON instructions to the original prompt.
        full_prompt = prompt + json_instructions

        if self._verbose >= 2:
            print(
                f"\n{bcolors.OKBLUE}<{self._agent_name} Prompt>{bcolors.ENDC}"
            )
            print(full_prompt)

        # Create a temporary message list without altering the main history.
        temp_messages = self._messages + [{"role": "user", "content": full_prompt}]

        for attempt in range(1, self._max_retries + 1):
            try:
                # Uncomment below to invoke the actual LLM service.
                # completion_response = self._chat_completion(temp_messages)
                # llM_response = (
                #     completion_response.choices[0].message.content.strip()
                # )

                llm_response = '{"axction": "Hint rank 1x to teammate", "reason": "Teammate has two White 1s playable for initial fireworks; hinting rank 1 allows them to play these key cards immediately."}'

                if self._verbose >= 1:
                    print(
                        f"\n{bcolors.OKBLUE}<{self._agent_name} Response>{bcolors.ENDC}"
                    )
                    print(f"{bcolors.OKGREEN}{llm_response}{bcolors.ENDC}")
                is_valid, result, error_msg = self._response_validator.validate(
                    llm_response
                )
                if is_valid:
                    # Append valid interaction to the main message history.
                    self._messages.append({"role": "user", "content": full_prompt})
                    self._messages.append(
                        {"role": "assistant", "content": llm_response}
                    )
                    return result
                else:
                    if self._verbose >= 1:
                        print(
                            f"{bcolors.WARNING}Attempt {attempt}: Invalid response: "
                            f"{error_msg}{bcolors.ENDC}"
                        )
            except Exception as e:
                if self._verbose >= 1:
                    print(f"{bcolors.FAIL}Attempt {attempt}: Error: {e}{bcolors.ENDC}")
                    if self._verbose == 3:
                        print(f"{bcolors.FAIL}{traceback.format_exc()}{bcolors.ENDC}")

            if attempt < self._max_retries:
                if self._verbose >= 1:
                    print(
                        f"{bcolors.WARNING}Retrying... (Attempt {attempt + 1} of "
                        f"{self._max_retries}){bcolors.ENDC}"
                    )
            else:
                if self._verbose >= 1:
                    print(
                        f"{bcolors.FAIL}Max retries reached. No valid response "
                        f"obtained.{bcolors.ENDC}"
                    )
                return None

    def _create_json_instructions(self):
        json_instructions = (
            "# Response Format\n\n"
            "You must output responses strictly in JSON format. "
            "Follow the JSON schema and instructions exactly as specified below.\n\n"
            f"JSON Schema:\n{self._response_validator.get_schema_string(pretty=True)}\n\n"
            "Content Requirements:\n"
            f"{self._response_validator.get_content_requirements_string()}\n\n"
            "Instructions:\n"
            "1. Output only one JSON object that strictly adheres to the schema above.\n"
            "2. Do not include any extra text, markdown formatting, or additional keys beyond those specified.\n"
        )
        return json_instructions

