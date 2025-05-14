# -*- coding: utf-8 -*-
"""LLM model interaction wrapper with JSON validation, persistence logging,
exponential back-off retry logic, and configurable chat history modes.

This module provides the LLMModelWrapper class, which facilitates interactions
with Large Language Models (LLMs) via the LiteLLM library. It includes features
such as:
- Structured JSON response validation based on a provided schema.
- Persistence of LLM interactions (calls, responses, errors, metadata) using
  an optional GameRecorder.
- Automatic retries with exponential back-off for handling transient API errors.
- Configurable chat history modes:
    - 'full_chat': Sends the complete conversation history (system prompt + all
      user/assistant turns) to the LLM.
    - 'single_turn': Sends only the system prompt and the latest user prompt,
      ignoring previous turns in the context provided to the LLM.
- Adherence to the Google Python Style Guide.
"""

from __future__ import annotations

import datetime as _dt
import json as _json
import logging as _logging
import os as _os
import time as _time
import traceback as _tb
from typing import Any, Dict, List, Literal, Optional
from pprint import pprint

from dotenv import find_dotenv as _find_dotenv
from dotenv import load_dotenv as _load_dotenv
from litellm import BudgetManager as _BudgetManager  # noqa: F401 – kept for parity
from litellm import completion_cost as _completion_cost   # ← keep

from utils.completion_providers import (
    LiteLLMProvider,
    StubProvider,
)
from utils.json_validator import JsonValidator, SchemaDefinition
from utils.utils import bcolors
from persistence import GameRecorder, LLMLogEntry, LLMMetadata

_logger = _logging.getLogger(__name__)

# Load environment variables once on module import.
_load_dotenv(_find_dotenv())

# Type alias for the supported LLM modes
LLMMode = Literal["full_chat", "single_turn"]


class LLMModelWrapper:
    """Wraps LiteLLM client adding validation, retries, recording, and modes.

    Manages interaction with an LLM, enforcing a response schema, handling
    retries, logging interactions, and allowing different modes for including
    chat history in the context sent to the model.

    Attributes:
        _model: Full provider/model string (e.g., "google/palm-2-chat-bison").
        _response_validator: JsonValidator instance for the response schema.
        _messages: Internal chat history (list of role/content dicts).
        _recorder: Optional GameRecorder for structured logging.
        _agent_name: Human-readable agent identifier for logs.
        _verbose: Verbosity level (0-2).
        _max_retries: Maximum number of attempts for each API call.
        _llm_mode: Controls how chat history is sent ('full_chat' or
            'single_turn').
        _temperature: LLM sampling temperature.
        _max_tokens: LLM maximum output tokens.
        _top_p: LLM nucleus sampling parameter.
        _top_k: LLM top-k sampling parameter.
    """

    # --- Constants ---
    _BACKOFF_INITIAL_S: float = 1.0  # Starting delay for first retry (seconds).
    _BACKOFF_MULTIPLIER: float = 2.0  # Growth factor applied per attempt.
    _BACKOFF_MAX_S: float = 30.0  # Upper cap for the delay (seconds).
    _VALID_LLM_MODES: List[LLMMode] = ["full_chat", "single_turn"]

    def __init__(
        self,
        response_schema: SchemaDefinition,
        system_message: str,
        *,
        model: str = "google/palm-2-chat-bison",
        recorder: Optional[GameRecorder] = None,
        agent_name: str = "LLMAgent",
        verbose: int = 1,
        max_retries: int = 10,
        llm_mode: LLMMode = "full_chat",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stub: bool = False,
    ) -> None:
        """Initializes the LLMModelWrapper.

        Args:
            response_schema: A schema definition compatible with JsonValidator
                to validate the LLM's JSON output.
            system_message: The initial system prompt provided to the chat model.
            model: The provider/model identifier string understood by LiteLLM
                (e.g., "openai/gpt-3.5-turbo", "google/palm-2-chat-bison").
            recorder: An optional GameRecorder instance for persisting LLM
                interaction logs.
            agent_name: A descriptive name for the agent using this wrapper,
                used in logging.
            verbose: Verbosity level (0: silent, 1: info, 2: debug).
            max_retries: The maximum number of times to retry an LLM API call
                upon failure.
            llm_mode: The mode for sending chat history. Must be one of
                'full_chat' or 'single_turn'. Defaults to 'full_chat'.
            temperature: The sampling temperature for the LLM (0.0 to ~1.0+).
                Controls randomness. Lower values are more deterministic.
            max_tokens: The maximum number of tokens to generate in the
                response. If None, uses the model's default.
            top_p: The nucleus sampling parameter (0.0 to 1.0). Considers only
                tokens comprising the top `top_p` probability mass.
            top_k: The top-k sampling parameter. Considers only the `top_k` most
                likely tokens at each step.

        Raises:
            ValueError: If `llm_mode` is not one of the valid modes.
        """
        if llm_mode not in self._VALID_LLM_MODES:
            raise ValueError(
                f"Invalid llm_mode '{llm_mode}'. Must be one of "
                f"{self._VALID_LLM_MODES}"
            )

        self._model = model
        self._response_validator = JsonValidator(response_schema)
        # Initialize messages list ONLY with the system message
        self._messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_message}
        ]
        self._recorder = recorder
        self._agent_name = agent_name
        self._verbose = verbose # Consider using this for conditional logging
        self._max_retries = max_retries
        self._llm_mode = llm_mode

        # Store generation parameters
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._top_p = top_p
        self._top_k = top_k

        self._completion_provider = StubProvider() if stub else LiteLLMProvider()
        self._using_stub = stub

        _logger.info(
            "LLM Wrapper created for agent '%s' using model '%s' in '%s' mode.",
            self._agent_name,
            self._model,
            self._llm_mode,
        )
        _logger.debug(
            "%s<%s System Prompt>%s\n%s",
            bcolors.OKBLUE,
            self._agent_name,
            bcolors.ENDC,
            system_message,
        )

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------
    def step(
        self,
        prompt: str,
        *,
        game_id: str,
        turn_number: int,
        player_index: int,
        extra_kwargs: Dict[str, Any] = {},
    ) -> Optional[Dict[str, Any]]:
        """Generates a validated JSON response from the LLM for a single turn.

        Constructs the appropriate context based on the configured `llm_mode`,
        calls the LLM API with retry logic, validates the response against the
        schema, logs the interaction, and updates the internal chat history
        if in 'full_chat' mode.

        Args:
            prompt: The user's prompt for the current turn (without system
                message or JSON formatting instructions).
            game_id: The unique identifier for the current game context.
            turn_number: The current turn number within the game (0-based).
            player_index: The absolute index of the player making this call.

        Returns:
            A dictionary representing the validated JSON response from the LLM,
            or None if the call failed after all retries.

        Raises:
            ValueError: If the LLM fails to produce a schema-valid response
                after the configured number of retries.
            RuntimeError: If an invalid internal state (e.g., unknown llm_mode)
                is encountered.
        """
        full_prompt = prompt + self._create_json_instructions()
        _logger.debug(
            "%s<%s User Prompt (Turn %d)>%s\n%s",
            bcolors.OKBLUE,
            self._agent_name,
            turn_number,
            bcolors.ENDC,
            full_prompt, # Log the prompt including JSON instructions
        )

        messages_to_send = self._prepare_messages_for_mode(full_prompt)
        llm_params = self._construct_llm_params()
        delay_s = self._BACKOFF_INITIAL_S

        for attempt in range(1, self._max_retries + 1):
            call_ts = _dt.datetime.utcnow()
            # Prepare metadata known before the call
            call_meta = LLMMetadata(
                temperature=llm_params.get("temperature"),
                max_output_tokens=llm_params.get("max_tokens"),
                top_p=llm_params.get("top_p"),
                top_k=llm_params.get("top_k"),
            )

            # --- Log call attempt ---
            self._log_llm_event(
                game_id=game_id,
                turn_number=turn_number,
                player_index=player_index,
                agent_name=self._agent_name,
                timestamp=call_ts,
                event_type="llm_call",
                llm_model_name=self._model,
                # Log the specific messages being sent in this attempt
                prompt=f"Messages sent: {_json.dumps(messages_to_send)}",
                metadata=call_meta,
            )

            try:
                # --- Attempt the LLM completion ---
                parsed_result = self._attempt_completion(
                    messages_to_send=messages_to_send,
                    llm_params=llm_params,
                    call_meta=call_meta,  # Pass mutable metadata to be updated
                    game_id=game_id,
                    turn_number=turn_number,
                    player_index=player_index,
                    extra_kwargs=extra_kwargs,
                )
                # --- Success ---
                # Update history ONLY if in full_chat mode and successful
                if self._llm_mode == "full_chat":
                    # Ensure the user prompt added corresponds to what was sent
                    user_message_sent = messages_to_send[-1]
                    assistant_response = parsed_result.get('_raw_response', '') # Use raw if available
                    self._messages.extend([
                        user_message_sent,
                        {"role": "assistant", "content": assistant_response}
                    ])
                    _logger.debug(
                       "Extended chat history in full_chat mode."
                    )
                elif self._llm_mode == "single_turn":
                    _logger.debug(
                       "Skipped chat history update in single_turn mode."
                    )

                # Remove temporary raw response before returning
                if '_raw_response' in parsed_result:
                    del parsed_result['_raw_response']

                return parsed_result

            except Exception as exc:
                # --- Handle Failure ---
                is_final_attempt = (attempt == self._max_retries)
                self._handle_attempt_failure(
                    exc=exc,
                    attempt=attempt,
                    is_final=is_final_attempt,
                    # Log the messages that *failed*
                    prompt_context=f"Failed messages: {_json.dumps(messages_to_send)}",
                    game_id=game_id,
                    turn_number=turn_number,
                    player_index=player_index,
                    metadata=call_meta, # Log metadata from the failed call
                )

                if is_final_attempt:
                    raise ValueError(
                        f"LLM call failed for agent '{self._agent_name}' after "
                        f"{self._max_retries} attempts. Last error: {exc}"
                    ) from exc

                # --- Prepare for Retry ---
                _logger.warning(
                    "%s[%s] Retrying in %.1fs (attempt %d/%d)%s",
                    bcolors.WARNING,
                    self._agent_name,
                    delay_s,
                    attempt + 1,
                    self._max_retries,
                    bcolors.ENDC,
                )
                _time.sleep(delay_s)
                delay_s = min(
                    delay_s * self._BACKOFF_MULTIPLIER, self._BACKOFF_MAX_S
                )

        # Should be unreachable if loop logic is correct (returns or raises)
        _logger.error("Exited retry loop unexpectedly in step method.")
        return None

    # --------------------------------------------------------------------------
    # Internal Helper Methods
    # --------------------------------------------------------------------------
    def _prepare_messages_for_mode(
        self, current_user_prompt: str
    ) -> List[Dict[str, str]]:
        """Constructs the list of messages to send based on llm_mode."""
        if self._llm_mode == "full_chat":
            # Send system message + all previous turns + current user prompt
            return self._messages + [{"role": "user", "content": current_user_prompt}]

        elif self._llm_mode == "single_turn":
            # Send only system message + current user prompt
            system_message = self._get_system_message()
            if not system_message:
                 _logger.warning(
                     "System message is missing or empty in single_turn mode!"
                 )
                 # Decide whether to proceed without it or raise an error
                 # Proceeding, but logging the warning.
                 return [{"role": "user", "content": current_user_prompt}]
            return [
                system_message,
                {"role": "user", "content": current_user_prompt}
            ]
        else:
            # This case should be prevented by __init__ validation
            raise RuntimeError(f"Invalid llm_mode '{self._llm_mode}' encountered.")

    def _get_system_message(self) -> Optional[Dict[str, str]]:
        """Retrieves the system message from the internal history."""
        if self._messages and self._messages[0]["role"] == "system":
            return self._messages[0]
        return None

    def _attempt_completion(
        self,
        messages_to_send: list[dict[str, str]],
        llm_params: dict[str, Any],
        call_meta: LLMMetadata,           # <- will be populated in-place
        game_id: str,
        turn_number: int,
        player_index: int,
        extra_kwargs: Dict[str, Any],
    ) -> dict[str, Any]:
        """
        Perform **one** completion attempt, parse + validate the response,
        update `call_meta`, and return the parsed JSON.

        A caller higher up handles retries; this method is “one shot”.
        """
        t0 = _time.monotonic()
        completion_response = self._completion_provider.completion(
            model=f"openrouter/{self._model}",
            messages=messages_to_send,
            **llm_params,
            **extra_kwargs
        )
        call_meta.latency_ms = (_time.monotonic() - t0) * 1000.0

        try:
            choice = completion_response.choices[0]
            llm_response_content = choice.message.content.strip()
            call_meta.finish_reason = getattr(choice, "finish_reason", None)
        except Exception as e:  # malformed provider response
            raise ValueError(f"Could not parse completion response: {e}") from e

        if not llm_response_content:
            raise ValueError("LLM returned empty content.")

        if not self._using_stub:
            usage = getattr(completion_response, "usage", None)
            if usage:
                call_meta.input_token_count = getattr(usage, "prompt_tokens", None)
                call_meta.output_token_count = getattr(usage, "completion_tokens", None)
                try:
                    call_meta.raw_usage_data = usage.dict()
                except AttributeError:
                    call_meta.raw_usage_data = getattr(usage, "__dict__", None)

            try:
                cost = _completion_cost(completion_response=completion_response)
                call_meta.cost_usd = cost
                if self._recorder and cost:
                    self._recorder.update_total_cost(cost)
            except Exception:
                call_meta.cost_usd = None
        else:  # stub mode – free, zero tokens
            call_meta.input_token_count = 0
            call_meta.output_token_count = 0
            call_meta.cost_usd = 0.0

        _logger.info(
            "%s<%s Raw LLM Response (Turn %d)>%s\n%s",
            bcolors.OKBLUE,
            self._agent_name,
            turn_number,
            bcolors.ENDC,
            bcolors.OKGREEN + llm_response_content + bcolors.ENDC,
        )

        parsed_result = self._response_validator.validate(
            llm_response_content, kwargs=extra_kwargs
        )

        self._log_llm_event(
            game_id=game_id,
            turn_number=turn_number,
            player_index=player_index,
            agent_name=self._agent_name,
            timestamp=_dt.datetime.utcnow(),
            event_type="llm_response",
            llm_model_name=self._model,
            response=llm_response_content,
            parsed_result=parsed_result.copy(),
            metadata=call_meta,
        )

        # Include raw response temporarily for history stitching in caller
        parsed_result["_raw_response"] = llm_response_content
        return parsed_result

    # def _attempt_completion(
    #     self,
    #     messages_to_send: List[Dict[str, str]],
    #     llm_params: Dict[str, Any],
    #     call_meta: LLMMetadata, # Pass in to be updated
    #     game_id: str,
    #     turn_number: int,
    #     player_index: int,
    # ) -> Dict[str, Any]:
    #     """Executes one LLM API call attempt and handles response parsing.
    #
    #     Updates the passed `call_meta` object with details from the response.
    #
    #     Args:
    #         messages_to_send: The list of message dicts for this API call.
    #         llm_params: Dictionary of parameters for the LiteLLM call.
    #         call_meta: The LLMMetadata object for this call (will be updated).
    #         game_id: Current game ID.
    #         turn_number: Current turn number.
    #         player_index: Current player index.
    #
    #     Returns:
    #         The validated JSON dictionary parsed from the LLM response. Includes
    #         a temporary '_raw_response' key.
    #
    #     Raises:
    #         Various exceptions from LiteLLM, JSON decoding, or validation if
    #         the attempt fails at any stage.
    #     """
    #     start_time = _time.monotonic()
    #     # Use the specific model string required by the API
    #     # Note: LiteLLM might require provider prefix like "openai/" or "google/"
    #     # Ensure self._model is correctly formatted (e.g., using litellm.model_cost)
    #     # Using openrouter prefix as seen in original snippet; adjust if needed.
    #     completion_response = _completion(
    #         model=f"openrouter/{self._model}", # Adapt prefix if necessary
    #         messages=messages_to_send,
    #         **llm_params
    #     )
    #     latency_ms = (_time.monotonic() - start_time) * 1000
    #
    #     # --- Update metadata from response ---
    #     call_meta.latency_ms = latency_ms
    #     # Safely access nested attributes
    #     try:
    #         choice = completion_response.choices[0]
    #         call_meta.finish_reason = getattr(choice, "finish_reason", None)
    #         message = getattr(choice, "message", None)
    #         llm_response_content = getattr(message, "content", "").strip()
    #     except (AttributeError, IndexError, TypeError) as e:
    #          _logger.error(f"Error parsing completion response structure: {e}")
    #          llm_response_content = "" # Ensure it's a string
    #
    #     usage = getattr(completion_response, "usage", None)
    #     if usage:
    #         call_meta.input_token_count = getattr(usage, "prompt_tokens", None)
    #         call_meta.output_token_count = getattr(usage, "completion_tokens", None)
    #         try:
    #             call_meta.raw_usage_data = usage.dict() # Pydantic V2+
    #         except AttributeError:
    #             try:
    #                 call_meta.raw_usage_data = usage.__dict__ # Fallback
    #             except AttributeError:
    #                 call_meta.raw_usage_data = None # Can't get dict
    #
    #     # Attempt to calculate cost
    #     try:
    #         cost = _completion_cost(completion_response=completion_response)
    #         call_meta.cost_usd = cost
    #         if self._recorder and cost is not None and cost > 0:
    #             self._recorder.update_total_cost(cost)
    #     except Exception as cost_exc:
    #         # Non-fatal, just log warning
    #         _logger.warning(
    #             "[%s] Could not calculate LLM cost: %s", self._agent_name, cost_exc
    #         )
    #         call_meta.cost_usd = None # Ensure cost is None if calculation failed
    #
    #
    #     # --- Log Raw Response ---
    #     _logger.info(
    #         "\n%s<%s Raw LLM Response (Turn %d)>\n%s%s%s%s",
    #         bcolors.OKBLUE, # Header color
    #         self._agent_name,
    #         turn_number,
    #         bcolors.ENDC, # End header color
    #         bcolors.OKGREEN, # Response color
    #         llm_response_content,
    #         bcolors.ENDC, # End response color
    #     )
    #     _logger.debug("Response Metadata: %s", call_meta.model_dump_json(indent=2)) # Pydantic v2
    #
    #     if not llm_response_content:
    #         raise ValueError("Received empty response content from LLM.")
    #
    #     # --- Validate JSON and Content ---
    #     parsed_result = self._response_validator.validate(llm_response_content)
    #
    #     # --- Log successful response event ---
    #     # Note: Metadata (call_meta) is already updated by this point
    #     self._log_llm_event(
    #         game_id=game_id,
    #         turn_number=turn_number,
    #         player_index=player_index,
    #         agent_name=self._agent_name,
    #         timestamp=_dt.datetime.utcnow(), # Timestamp of successful processing
    #         event_type="llm_response",
    #         llm_model_name=self._model,
    #         response=llm_response_content, # Log the raw response string
    #         parsed_result=parsed_result.copy(), # Log the validated structure
    #         metadata=call_meta, # Log the rich metadata collected
    #     )
    #
    #     # Add raw response temporarily for history update in step()
    #     parsed_result['_raw_response'] = llm_response_content
    #
    #     return parsed_result # Return the validated dictionary

    def _handle_attempt_failure(
        self,
        *,
        exc: Exception,
        attempt: int,
        is_final: bool,
        prompt_context: str, # Changed from 'prompt' to reflect it's the context
        game_id: str,
        turn_number: int,
        player_index: int,
        metadata: LLMMetadata, # Metadata from the failed attempt
    ) -> None:
        """Logs details of a failed LLM call attempt."""
        error_name = exc.__class__.__name__
        error_message = f"{error_name}: {exc}"

        # Map specific exceptions to event types for structured logging
        event_type_map = {
            _json.JSONDecodeError: "json_decode_error",
            # Assuming JsonValidator raises ValidationError from Pydantic/jsonschema
            ValueError: "validation_error", # Catch validation value errors
        }
        # Use specific type if mapped, otherwise a general error type
        # Check by type, not just name string, for robustness
        event_type = "llm_error" # Default
        for exc_type, mapped_event in event_type_map.items():
             if isinstance(exc, exc_type):
                 event_type = mapped_event
                 break

        log_level = _logger.error if is_final else _logger.warning
        log_level(
            "%s[%s] Attempt %d failed: %s%s",
            bcolors.FAIL if is_final else bcolors.WARNING,
            self._agent_name,
            attempt,
            error_message,
            bcolors.ENDC,
        )

        # Log full traceback for unexpected errors or if debugging
        if not isinstance(exc, (_json.JSONDecodeError, ValueError)) or _logger.isEnabledFor(_logging.DEBUG):
             # Use FAIL color for traceback for visibility
             _logger.error(
                 "%s%s%s", bcolors.FAIL, _tb.format_exc(), bcolors.ENDC
            )

        # --- Log failure event ---
        self._log_llm_event(
            game_id=game_id,
            turn_number=turn_number,
            player_index=player_index,
            agent_name=self._agent_name,
            timestamp=_dt.datetime.utcnow(), # Timestamp of failure detection
            event_type=event_type,
            llm_model_name=self._model,
            error_message=error_message,
            prompt=prompt_context, # Log the context that led to the error
            response=None, # No valid response received
            metadata=metadata, # Log metadata associated with the failed call
        )

    def _construct_llm_params(self) -> Dict[str, Any]:
        """Builds the parameter dictionary for the LiteLLM API call.

        Filters out any parameters that are None.
        """
        params = {
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "top_p": self._top_p,
            "top_k": self._top_k,
            # Add any other standard parameters here if needed
        }
        # Return only non-None parameters
        return {k: v for k, v in params.items() if v is not None}

    def _create_json_instructions(self) -> str:
        """Generates the static instructions appended to the user prompt
        regarding JSON output format and schema.
        """
        # Use f-strings for cleaner formatting
        schema_str = self._response_validator.get_schema_string(pretty=True)
        content_reqs_str = self._response_validator.get_content_requirements_string()

        return (
            "\n\n# Response Format\n\n"
            "You MUST output responses strictly in JSON format. Adhere EXACTLY "
            "to the JSON schema and content requirements provided below.\n\n"
            f"## JSON Schema:\n```json\n{schema_str}\n```\n\n"
            f"## Content Requirements:\n{content_reqs_str}\n\n"
            "## Instructions:\n"
            "1. Generate ONLY a single JSON object matching the schema.\n"
            "2. Do NOT include any text outside the JSON object (e.g., explanations, "
            "markdown formatting like ```json, apologies, or status messages).\n"
            "3. Ensure all required fields from the schema are present in the JSON.\n"
        )

    def _log_llm_event(self, **kwargs: Any) -> None:
        """Safely creates and persists an LLMLogEntry if a recorder is configured.

        Logs an error if recording fails but does not raise an exception.

        Args:
            **kwargs: Keyword arguments matching the fields of LLMLogEntry.
        """
        if not self._recorder:
            # Log only if debugging, as this can be noisy otherwise
            _logger.debug(
                "[%s] Recorder not configured, skipping LLM log persistence.",
                self._agent_name
            )
            return

        try:
            log_entry = LLMLogEntry(**kwargs)
            self._recorder.record_llm_interaction(log_entry)
        except Exception as log_exc:
            # Log recording errors but don't let them stop the main flow
            _logger.error(
                "[%s] Failed to record LLM interaction event: %s. Data: %s",
                self._agent_name,
                log_exc,
                kwargs.get('event_type', 'N/A'),
                exc_info=True # Include traceback for logging errors
            )

