import os
import json
import traceback  # For stacktrace output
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
    """A wrapper for LLM model interactions with JSON schema validation.

    This class handles communication with a language model, applies JSON
    response validation using a provided schema, and manages prompt and response
    history. It also retries requests in case of JSON validation errors.

    Attributes:
        _model: The identifier of the LLM model to use.
        _response_validator: An instance of JsonValidator for validating responses.
        _messages: A list of messages forming the conversation history.
        _verbose: Verbosity level for logging (1: basic, 2: detailed, 3: debug).
        _agent_name: The name of the agent for logging purposes.
        _max_retries: Maximum number of attempts for obtaining a valid response.
    """

    def __init__(
        self,
        response_schema: SchemaDefinition,
        system_message: str,
        model: str = "google/palm-2-chat-bison",
        verbose: int = 1,
        agent_name: str = "",
        max_retries: int = 3,
    ) -> None:
        """Initializes the LLMModelWrapper instance.

        Args:
            response_schema: The JSON schema definition for responses.
            system_message: The system prompt message.
            model: The identifier of the LLM model to use.
            verbose: Verbosity level (1: basic, 2: detailed, 3: debug).
            agent_name: The name of the agent for logging purposes.
            max_retries: Maximum number of attempts for obtaining a valid response.
        """
        self._model = model
        self._response_validator = JsonValidator(response_schema)
        self._messages = [{"role": "system", "content": system_message}]
        self._verbose = verbose
        self._agent_name = agent_name
        self._max_retries = max_retries

        if verbose >= 1:
            print(f"LLM Model Created. Name: {agent_name}, Model: {model}")

        if self._verbose >= 2:
            print(f"\n{bcolors.OKBLUE}<{self._agent_name} System Prompt>"
                  f"{bcolors.ENDC}")
            print(system_message)

    def _chat_completion(self, messages: List[dict]) -> Any:
        """Sends a chat completion request to the LLM service.

        Args:
            messages: A list of message dictionaries forming the prompt.

        Returns:
            The response from the LLM model.
        """
        return completion(model=f"openrouter/{self._model}", messages=messages)

    def step(self, prompt: str) -> Optional[Any]:
        """Executes a single step by appending JSON instructions to the prompt,
        sending it to the LLM model, and validating the JSON response.

        In case of JSON validation errors (ValueError), the method retries until
        a valid response is obtained or maximum retries are reached. If all
        attempts fail, a ValueError is raised.

        Args:
            prompt: The user prompt string.

        Returns:
            The validated JSON response if successful.

        Raises:
            ValueError: If maximum retries are reached without a valid response.
        """
        json_instructions = self._create_json_instructions()
        full_prompt = prompt + json_instructions

        if self._verbose >= 2:
            print(f"\n{bcolors.OKBLUE}<{self._agent_name} Prompt>"
                  f"{bcolors.ENDC}")
            print(full_prompt)

        # Create a temporary message list without altering main history.
        temp_messages = self._messages + [{"role": "user", "content": full_prompt}]

        for attempt in range(1, self._max_retries + 1):
            try:
                # For demonstration, a dummy LLM response is used.
                # Uncomment the following lines to use the actual LLM service.
                completion_response = self._chat_completion(temp_messages)
                llm_response = (
                    completion_response.choices[0]
                    .message.content.strip()
                )

                # llm_response = (
                #     '{"axction": "Hint rank 1x to teammate", "reason": '
                #     '"Teammate has two White 1s playable for initial fireworks; '
                #     'hinting rank 1 allows them to play these key cards immediately."}'
                # )

                if self._verbose >= 1:
                    print(f"\n{bcolors.OKBLUE}<{self._agent_name} Response>"
                          f"{bcolors.ENDC}")
                    print(f"{bcolors.OKGREEN}{llm_response}{bcolors.ENDC}")

                # Validate response. This call may raise a ValueError if invalid.
                result = self._response_validator.validate(llm_response)
                self._messages.append({"role": "user", "content": full_prompt})
                self._messages.append({"role": "assistant",
                                       "content": llm_response})
                return result
            except ValueError as ve:
                if self._verbose >= 1:
                    print(f"{bcolors.WARNING}Attempt {attempt}: Invalid response: "
                          f"{ve}{bcolors.ENDC}")
            except Exception as e:
                if self._verbose >= 1:
                    print(f"{bcolors.FAIL}Attempt {attempt}: Error: {e}"
                          f"{bcolors.ENDC}")
                    if self._verbose == 3:
                        print(f"{bcolors.FAIL}{traceback.format_exc()}"
                              f"{bcolors.ENDC}")
            if attempt < self._max_retries:
                if self._verbose >= 1:
                    print(f"{bcolors.WARNING}Retrying... (Attempt "
                          f"{attempt + 1} of {self._max_retries}){bcolors.ENDC}")
            else:
                if self._verbose >= 1:
                    print(f"{bcolors.FAIL}Max retries reached. No valid response "
                          "obtained."
                          f"{bcolors.ENDC}")
                raise ValueError("Maximum retries reached without valid response.")

    def _create_json_instructions(self) -> str:
        """Generates JSON formatting instructions for the LLM prompt.

        Returns:
            A string containing JSON schema and content requirements instructions.
        """
        json_instructions = (
            "# Response Format\n\n"
            "You must output responses strictly in JSON format. Follow the JSON "
            "schema and instructions exactly as specified below.\n\n"
            f"JSON Schema:\n{self._response_validator.get_schema_string(pretty=True)}"
            "\n\n"
            "Content Requirements:\n"
            f"{self._response_validator.get_content_requirements_string()}\n\n"
            "Instructions:\n"
            "1. Output only one JSON object that strictly adheres to the schema above.\n"
            "2. Do not include any extra text, markdown formatting, or additional keys "
            "beyond those specified.\n"
        )
        return json_instructions

