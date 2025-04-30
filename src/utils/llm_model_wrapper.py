# import os
# import json
# import traceback  # For stacktrace output
# from typing import Any, List, Optional, Tuple, Callable
# from dotenv import load_dotenv, find_dotenv
# from httpx import Response
# from litellm import completion
# from rapidfuzz import process, fuzz
# import pprint
#
# from utils.json_validator import JsonValidator, SchemaDefinition
# from utils.utils import bcolors
#
# # Load environment variables from a .env file.
# load_dotenv(find_dotenv())
# os.environ["OPENROUTER_API_KEY"] = str(os.getenv("OPENROUTER_API_KEY"))
#
#
# class LLMModelWrapper:
#     """A wrapper for LLM model interactions with JSON schema validation.
#
#     This class handles communication with a language model, applies JSON
#     response validation using a provided schema, and manages prompt and response
#     history. It also retries requests in case of JSON validation errors.
#
#     Attributes:
#         _model: The identifier of the LLM model to use.
#         _response_validator: An instance of JsonValidator for validating responses.
#         _messages: A list of messages forming the conversation history.
#         _verbose: Verbosity level for logging (1: basic, 2: detailed, 3: debug).
#         _agent_name: The name of the agent for logging purposes.
#         _max_retries: Maximum number of attempts for obtaining a valid response.
#     """
#
#     def __init__(
#         self,
#         response_schema: SchemaDefinition,
#         system_message: str,
#         model: str = "google/palm-2-chat-bison",
#         verbose: int = 1,
#         agent_name: str = "",
#         max_retries: int = 3,
#     ) -> None:
#         """Initializes the LLMModelWrapper instance.
#
#         Args:
#             response_schema: The JSON schema definition for responses.
#             system_message: The system prompt message.
#             model: The identifier of the LLM model to use.
#             verbose: Verbosity level (1: basic, 2: detailed, 3: debug).
#             agent_name: The name of the agent for logging purposes.
#             max_retries: Maximum number of attempts for obtaining a valid response.
#         """
#         self._model = model
#         self._response_validator = JsonValidator(response_schema)
#         self._messages = [{"role": "system", "content": system_message}]
#         self._verbose = verbose
#         self._agent_name = agent_name
#         self._max_retries = max_retries
#
#         if verbose >= 1:
#             print(f"LLM Model Created. Name: {agent_name}, Model: {model}")
#
#         if self._verbose >= 2:
#             print(f"\n{bcolors.OKBLUE}<{self._agent_name} System Prompt>"
#                   f"{bcolors.ENDC}")
#             print(system_message)
#
#     def _chat_completion(self, messages: List[dict]) -> Any:
#         """Sends a chat completion request to the LLM service.
#
#         Args:
#             messages: A list of message dictionaries forming the prompt.
#
#         Returns:
#             The response from the LLM model.
#         """
#         return completion(model=f"openrouter/{self._model}", messages=messages)
#
#     def step(self, prompt: str) -> Optional[Any]:
#         """Executes a single step by appending JSON instructions to the prompt,
#         sending it to the LLM model, and validating the JSON response.
#
#         In case of JSON validation errors (ValueError), the method retries until
#         a valid response is obtained or maximum retries are reached. If all
#         attempts fail, a ValueError is raised.
#
#         Args:
#             prompt: The user prompt string.
#
#         Returns:
#             The validated JSON response if successful.
#
#         Raises:
#             ValueError: If maximum retries are reached without a valid response.
#         """
#         json_instructions = self._create_json_instructions()
#         full_prompt = prompt + json_instructions
#
#         if self._verbose >= 2:
#             print(f"\n{bcolors.OKBLUE}<{self._agent_name} Prompt>"
#                   f"{bcolors.ENDC}")
#             print(full_prompt)
#
#         # Create a temporary message list without altering main history.
#         temp_messages = self._messages + [{"role": "user", "content": full_prompt}]
#
#         for attempt in range(1, self._max_retries + 1):
#             try:
#                 # For demonstration, a dummy LLM response is used.
#                 # Uncomment the following lines to use the actual LLM service.
#                 completion_response = self._chat_completion(temp_messages)
#                 llm_response = (
#                     completion_response.choices[0]
#                     .message.content.strip()
#                 )
#
#                 # llm_response = (
#                 #     '{"axction": "Hint rank 1x to teammate", "reason": '
#                 #     '"Teammate has two White 1s playable for initial fireworks; '
#                 #     'hinting rank 1 allows them to play these key cards immediately."}'
#                 # )
#
#                 if self._verbose >= 1:
#                     print(f"\n{bcolors.OKBLUE}<{self._agent_name} Response>"
#                           f"{bcolors.ENDC}")
#                     print(f"{bcolors.OKGREEN}{llm_response}{bcolors.ENDC}")
#
#                 # Validate response. This call may raise a ValueError if invalid.
#                 result = self._response_validator.validate(llm_response)
#                 self._messages.append({"role": "user", "content": full_prompt})
#                 self._messages.append({"role": "assistant",
#                                        "content": llm_response})
#                 return result
#             except ValueError as ve:
#                 if self._verbose >= 1:
#                     print(f"{bcolors.WARNING}Attempt {attempt}: Invalid response: "
#                           f"{ve}{bcolors.ENDC}")
#             except Exception as e:
#                 if self._verbose >= 1:
#                     print(f"{bcolors.FAIL}Attempt {attempt}: Error: {e}"
#                           f"{bcolors.ENDC}")
#                     if self._verbose == 3:
#                         print(f"{bcolors.FAIL}{traceback.format_exc()}"
#                               f"{bcolors.ENDC}")
#             if attempt < self._max_retries:
#                 if self._verbose >= 1:
#                     print(f"{bcolors.WARNING}Retrying... (Attempt "
#                           f"{attempt + 1} of {self._max_retries}){bcolors.ENDC}")
#             else:
#                 if self._verbose >= 1:
#                     print(f"{bcolors.FAIL}Max retries reached. No valid response "
#                           "obtained."
#                           f"{bcolors.ENDC}")
#                 raise ValueError("Maximum retries reached without valid response.")
#
#     def _create_json_instructions(self) -> str:
#         """Generates JSON formatting instructions for the LLM prompt.
#
#         Returns:
#             A string containing JSON schema and content requirements instructions.
#         """
#         json_instructions = (
#             "# Response Format\n\n"
#             "You must output responses strictly in JSON format. Follow the JSON "
#             "schema and instructions exactly as specified below.\n\n"
#             f"JSON Schema:\n{self._response_validator.get_schema_string(pretty=True)}"
#             "\n\n"
#             "Content Requirements:\n"
#             f"{self._response_validator.get_content_requirements_string()}\n\n"
#             "Instructions:\n"
#             "1. Output only one JSON object that strictly adheres to the schema above.\n"
#             "2. Do not include any extra text, markdown formatting, or additional keys "
#             "beyond those specified.\n"
#         )
#         return json_instructions

# -*- coding: utf-8 -*-
import os
import json
import traceback
import time # For latency measurement
import datetime # For timestamps in logs
from typing import Any, List, Optional, Tuple, Callable, Dict # Added Dict
from dotenv import load_dotenv, find_dotenv
# from httpx import Response # Not used directly it seems
# Use litellm's exception types if needed for specific error handling
from litellm import completion, BudgetManager, completion_cost # Import BudgetManager if using cost tracking
# Removed rapidfuzz imports as they aren't used in this class directly
# import pprint # Not used

from utils.json_validator import JsonValidator, SchemaDefinition
from utils.utils import bcolors
# --- Import Persistence Schemas ---
from persistence import GameRecorder, LLMLogEntry, LLMMetadata

import logging # Use standard logging
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv(find_dotenv())
# Consider moving API key loading/setting closer to where 'completion' is called
# or handle it via litellm's config/environment variables directly.
# os.environ["OPENROUTER_API_KEY"] = str(os.getenv("OPENROUTER_API_KEY"))

# Optional: Configure litellm budget manager if tracking costs across runs/projects
# budget_manager = BudgetManager(project_name="hanabi_simulations")

class LLMModelWrapper:
    """A wrapper for LLM model interactions with JSON validation and persistence logging."""

    def __init__(
        self,
        response_schema: SchemaDefinition,
        system_message: str,
        model: str = "google/palm-2-chat-bison",
        # --- Add recorder ---
        recorder: Optional[GameRecorder] = None,
        # --- Agent Name ---
        agent_name: str = "LLMAgent", # Use provided agent name
        verbose: int = 1,
        max_retries: int = 3,
        # --- Optional: Add LLM params ---
        temperature: float = 0.7,
        max_tokens: Optional[int] = 512, # Sensible default?
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        # Add other common params as needed
    ) -> None:
        """Initializes the LLMModelWrapper."""
        self._model = model
        self._response_validator = JsonValidator(response_schema)
        self._messages = [{"role": "system", "content": system_message}]
        # --- Store recorder ---
        self._recorder = recorder
        self._agent_name = agent_name # Use the specific agent's name
        self._verbose = verbose
        self._max_retries = max_retries

        # Store LLM parameters for logging/use
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._top_p = top_p
        self._top_k = top_k

        # Log initialization (consider using logger instead of print)
        if verbose >= 1:
            logger.info(f"LLM Wrapper Created for Agent: {self._agent_name}, Model: {model}")
        if self._verbose >= 2:
            logger.info(f"\n<{self._agent_name} System Prompt>\n{system_message}")

    def _construct_llm_params(self) -> Dict[str, Any]:
        """Constructs the parameter dictionary for the litellm call."""
        params = {
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "top_p": self._top_p,
            "top_k": self._top_k,
        }
        # Filter out None values
        return {k: v for k, v in params.items() if v is not None}

    def _log_llm_event(self, **kwargs):
        """Helper to safely log LLM events via the recorder."""
        if self._recorder:
            try:
                log_entry = LLMLogEntry(**kwargs)
                self._recorder.record_llm_interaction(log_entry)
            except Exception as e:
                logger.error(f"[{self._agent_name}] Failed to record LLM interaction: {e}", exc_info=True)
        else:
            logger.debug(f"[{self._agent_name}] Recorder not configured, skipping LLM log.")


    def step(
        self,
        prompt: str,
        # --- Add context needed for logging ---
        game_id: str,
        turn_number: int,
        player_index: int,
        # agent_name is already stored in self._agent_name
    ) -> Optional[Dict[str, Any]]: # Return type is parsed dictionary
        """Executes LLM call, validates, and logs."""

        json_instructions = self._create_json_instructions()
        full_prompt = prompt + json_instructions

        if self._verbose >= 2:
             logger.info(f"\n<{self._agent_name} Prompt Turn {turn_number}>\n{full_prompt}")

        # Use current message history + new prompt
        current_messages = self._messages + [{"role": "user", "content": full_prompt}]
        llm_params = self._construct_llm_params()

        for attempt in range(1, self._max_retries + 1):
            call_timestamp = datetime.datetime.utcnow()
            call_metadata = LLMMetadata(
                temperature=llm_params.get("temperature"),
                max_output_tokens=llm_params.get("max_tokens"),
                top_p=llm_params.get("top_p"),
                top_k=llm_params.get("top_k"),
            )

            # --- Log LLM Call ---
            self._log_llm_event(
                game_id=game_id,
                turn_number=turn_number,
                player_index=player_index,
                agent_name=self._agent_name,
                timestamp=call_timestamp,
                event_type="llm_call",
                model_name=self._model,
                prompt=full_prompt, # Log the full prompt sent
                metadata=call_metadata,
            )

            response_metadata = LLMMetadata() # Initialize for response
            start_time = time.time()
            completion_response = None
            llm_response_content = None
            error_message = None
            parsed_result = None

            try:
                # Set API Key if needed (better to use environment variables or litellm config)
                # os.environ["OPENROUTER_API_KEY"] = str(os.getenv("OPENROUTER_API_KEY"))
                completion_response = completion(
                    model=f"openrouter/{self._model}", # Assuming OpenRouter prefix
                    messages=current_messages,
                    **llm_params
                    # Optional: stream=True ?
                    # Optional: api_base, api_key if not using env vars
                )
                end_time = time.time()

                # --- Extract Response Details ---
                if completion_response:
                    llm_response_content = completion_response.choices[0].message.content.strip()
                    response_metadata.latency_ms = (end_time - start_time) * 1000
                    # --- Safely access usage data (structure varies by model!) ---
                    usage = getattr(completion_response, 'usage', None)
                    if usage:
                         # Ensure these attributes exist before accessing
                         response_metadata.input_token_count = getattr(usage, 'prompt_tokens', None)
                         response_metadata.output_token_count = getattr(usage, 'completion_tokens', None)
                         response_metadata.raw_usage_data = usage.dict() # Store raw usage if needed
                    response_metadata.finish_reason = getattr(completion_response.choices[0], 'finish_reason', None)
                    # --- Calculate Cost (Example) ---
                    try:
                        # Ensure completion_response has the necessary structure for cost calculation
                        cost = completion_cost(completion_response=completion_response)
                        response_metadata.cost_usd = cost
                        if self._recorder and cost is not None and cost > 0:
                            self._recorder.update_total_cost(cost)
                    except Exception as cost_e:
                        logger.warning(f"[{self._agent_name}] Could not calculate cost: {cost_e}")

                if self._verbose >= 1:
                    logger.info(f"\n<{self._agent_name} Response Turn {turn_number} Attempt {attempt}>")
                    logger.info(f"{bcolors.OKGREEN}{llm_response_content}{bcolors.ENDC}")
                if self._verbose >= 2 and response_metadata:
                    logger.debug(f"Response Metadata: {response_metadata.model_dump_json(indent=2)}")

                # --- Validate JSON Response ---
                if not llm_response_content:
                     raise ValueError("Received empty response content.")
                parsed_result = self._response_validator.validate(llm_response_content)

                # --- Log Successful Response ---
                self._log_llm_event(
                    game_id=game_id,
                    turn_number=turn_number,
                    player_index=player_index,
                    agent_name=self._agent_name,
                    timestamp=datetime.datetime.utcnow(), # Timestamp of successful processing
                    event_type="llm_response",
                    model_name=self._model,
                    response=llm_response_content,
                    parsed_result=parsed_result, # Log the validated dict
                    metadata=response_metadata, # Include extracted metadata
                 )

                # --- Update message history on success ---
                self._messages.append({"role": "user", "content": full_prompt})
                # Store the validated/parsed content? Or raw response? Storing raw for now.
                self._messages.append({"role": "assistant", "content": llm_response_content})
                return parsed_result # Return the validated dictionary

            except json.JSONDecodeError as jde:
                error_message = f"JSON Decode Error: {jde}. Response was: {llm_response_content}"
                event_type = "json_decode_error"
            except ValueError as ve: # Catch validation errors from JsonValidator
                error_message = f"Validation Error: {ve}. Response was: {llm_response_content}"
                event_type = "validation_error"
            except Exception as e: # Catch API errors, connection errors etc. from litellm
                error_message = f"API/Network Error: {e.__class__.__name__}: {e}"
                event_type = "llm_error"
                if self._verbose >= 3:
                    logger.error(f"{bcolors.FAIL}{traceback.format_exc()}{bcolors.ENDC}")

            # --- Error Handling & Logging ---
            if error_message:
                 if self._verbose >= 1:
                      logger.warning(f"{bcolors.WARNING}[{self._agent_name}] Attempt {attempt} failed: {error_message}{bcolors.ENDC}")
                 # Log Error Event
                 self._log_llm_event(
                    game_id=game_id,
                    turn_number=turn_number,
                    player_index=player_index,
                    agent_name=self._agent_name,
                    timestamp=datetime.datetime.utcnow(),
                    event_type=event_type,
                    model_name=self._model,
                    error_message=error_message,
                    prompt=full_prompt, # Include prompt that led to error
                    response=llm_response_content, # Include raw response if available
                    metadata=response_metadata, # Include any partial metadata collected
                 )

            if attempt < self._max_retries:
                 if self._verbose >= 1:
                    logger.warning(f"{bcolors.WARNING}[{self._agent_name}] Retrying... (Attempt {attempt + 1}/{self._max_retries}){bcolors.ENDC}")
                 # Optional: Add a small delay before retrying? time.sleep(0.5)
            else:
                 if self._verbose >= 1:
                    logger.error(f"{bcolors.FAIL}[{self._agent_name}] Max retries ({self._max_retries}) reached. No valid response obtained.{bcolors.ENDC}")
                 # Raise the last error encountered or a generic one
                 raise ValueError(f"LLM failed after {self._max_retries} attempts. Last error: {error_message}")

        return None # Should not be reached if exception is raised


    def _create_json_instructions(self) -> str:
        """Generates JSON formatting instructions for the LLM prompt."""
        # ... (keep this method as it was)
        json_instructions = (
            "\n\n# Response Format\n\n" # Added newline for spacing
            "You must output responses strictly in JSON format. Follow the JSON "
            "schema and instructions exactly as specified below.\n\n"
            f"JSON Schema:\n```json\n{self._response_validator.get_schema_string(pretty=True)}\n```" # Use markdown code block
            "\n\n"
            "Content Requirements:\n"
            f"{self._response_validator.get_content_requirements_string()}\n\n"
            "Instructions:\n"
            "1. Output only one JSON object that strictly adheres to the schema above.\n"
            "2. Do not include any extra text, markdown formatting, commentary, or keys "
            "beyond those specified in the schema.\n"
            "3. Ensure the JSON is valid and parsable.\n"
        )
        return json_instructions
