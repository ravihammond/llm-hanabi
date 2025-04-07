import os
import json
from typing import Any, List, Optional, Tuple, Callable
from dotenv import load_dotenv, find_dotenv
from litellm import completion
from rapidfuzz import process, fuzz
import pprint

# Load environment variables from a .env file.
load_dotenv(find_dotenv())
os.environ["OPENROUTER_API_KEY"] = str(os.getenv("OPENROUTER_API_KEY"))


class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


class LLMModelWrapper:
    def __init__(
        self,
        system_message: str,
        json_schema: str,
        content_requirements: dict,
        validation_callback: Callable[[str, List[str]], Tuple[bool, str]],
        model: str = "google/palm-2-chat-bison",
        verbose: int = 1,
        agent_name: str = "",
        max_retries: int = 3,
    ) -> None:
        self._model = model
        self._verbose = verbose
        self._agent_name = agent_name
        self._max_retries = max_retries
        self._messages = [{"role": "system", "content": system_message}]
        self._json_schema = json_schema
        self._content_requirements = content_requirements
        self._validation_callback = validation_callback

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
            # try:
                # completion_response = self._chat_completion(temp_messages)
                # assistant_reply = (
                #     completion_response.choices[0].message.content.strip()
                # )

            assistant_reply = '{"axction": "Hint rank 1 to teammate", "reason": "Teammate has two White 1s playable for initial fireworks; hinting rank 1 allows them to play these key cards immediately."}'

            if self._verbose >= 1:
                print(
                    f"\n{bcolors.OKBLUE}<{self._agent_name} Response>{bcolors.ENDC}"
                )
                print(f"{bcolors.OKGREEN}{assistant_reply}{bcolors.ENDC}")
            is_valid, result = self._response_is_valid(assistant_reply)
            if is_valid:
                # Append valid interaction to the main message history.
                self._messages.append({"role": "user", "content": full_prompt})
                self._messages.append(
                    {"role": "assistant", "content": assistant_reply}
                )
                return result
            else:
                if self._verbose >= 1:
                    print(
                        f"{bcolors.WARNING}Attempt {attempt}: Invalid response: "
                        f"{result}{bcolors.ENDC}"
                    )
            # except Exception as e:
            #     if self._verbose >= 1:
            #         print( f"{bcolors.FAIL}Attempt {attempt}: Error: {e}{bcolors.ENDC}")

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
            "You must output responses strictly in JSON format. Follow the JSON schema and instructions exactly as specified below.\n\n"
            f"JSON Schema:\n"
        )
        formatted_str = pprint.pformat(self._json_schema, indent=4, width=1)
        if formatted_str.startswith("{") and not formatted_str.startswith("{\n"):
            formatted_str = "{\n " + formatted_str[1:]
        if formatted_str.endswith("}") and formatted_str[-2] != "\n":
            formatted_str = formatted_str[:-1] + "\n}"
        json_instructions += formatted_str

        json_instructions += "\n\nContent Requirements:\n"
        for key, value in self._content_requirements.items():
            json_instructions += f"- {key}: {value}\n"
        json_instructions += (
            "\nInstructions:\n"
            "1. Output only one JSON object that strictly adheres to the schema above.\n"
            "2. Do not include any extra text, markdown formatting, or additional keys beyond those specified.\n"
        )
        return json_instructions

    def _response_is_valid(
        self, response: str, key_match_threshold: int = 80
    ) -> Tuple[bool, str]:
        # Extract JSON content from the response.
        cleaned_response = self._extract_json_content(response)
        if not cleaned_response:
            return False, "No JSON content found in the response."

        try:
            json_response = json.loads(cleaned_response)
        except json.JSONDecodeError:
            return False, "Invalid JSON format."

        # Load the expected schema.
        try:
            schema_dict = json.loads(self._json_schema)
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON schema format: {e}"

        # For each expected key in the schema, find the best matching key in the response.
        # If a match is found with a score below the threshold, return an error.
        for expected_key in schema_dict.keys():
            if expected_key not in json_response:
                best_match = process.extractOne(
                    expected_key, list(json_response.keys()), scorer=fuzz.ratio
                )
                if best_match is None:
                    return (
                        False,
                        f"No key found in response for expected key '{expected_key}'.",
                    )
                best_key, best_score, _ = best_match
                if best_score < key_match_threshold:
                    return (
                        False,
                        f"No key closely matches expected key '{expected_key}'. "
                        f"Best match '{best_key}' with score {best_score}.",
                    )
                # Rename the key in the response to the expected key.
                json_response[expected_key] = json_response.pop(best_key)

        print("new json response:")
        pprint.pprint(json_response)

        # Call the validation callback with the updated JSON response.
        return self._validation_callback(json_response)

    def _extract_json_content(self, input_string: str) -> Optional[str]:
        start = input_string.find("{")
        if start == -1:
            return None

        # Use a counter to track balanced curly braces.
        count = 0
        for i in range(start, len(input_string)):
            if input_string[i] == "{":
                count += 1
            elif input_string[i] == "}":
                count -= 1
                if count == 0:
                    return input_string[start : i + 1]
        return None
