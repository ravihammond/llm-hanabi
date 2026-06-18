import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*distutils package is deprecated.*")

import json
import pytest
from unittest.mock import MagicMock
from llm_hanabi.utils.llm_model_wrapper import LLMModelWrapper

# Dummy valid JSON response matching the dummy schema.
VALID_JSON_RESPONSE = '{"action": "test action", "reason": "test reason"}'
# Dummy invalid JSON response that will cause JSON parsing to fail.
INVALID_JSON_RESPONSE = "invalid json"

# Dummy schema for testing purposes.
DUMMY_SCHEMA = {
    "action": {
        "type": str,
        "content_instruction": "Describe the action to perform."
    },
    "reason": {
        "type": str,
        "content_instruction": "Explain your reasoning."
    }
}
SYSTEM_MESSAGE = "This is a system prompt."
DEFAULT_MODEL = "google/palm-2-chat-bison"


def create_dummy_response(response_str: str):
    """
    Helper function that creates a dummy response object simulating the LLM API response.
    """
    dummy_message = MagicMock()
    dummy_message.content = response_str
    dummy_choice = MagicMock()
    dummy_choice.message = dummy_message
    dummy_response = MagicMock()
    dummy_response.choices = [dummy_choice]
    return dummy_response


# ============================================================================
# Constructor Tests (__init__)
# ============================================================================

def test_constructor_sets_model_attribute():
    """
    Verify that the model attribute is correctly set during initialization.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        model=DEFAULT_MODEL
    )
    assert wrapper._model == DEFAULT_MODEL


def test_constructor_sets_verbose_attribute():
    """
    Verify that the verbose attribute is correctly set during initialization.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=2
    )
    assert wrapper._verbose == 2


def test_constructor_sets_agent_name_and_max_retries():
    """
    Verify that the agent name and max retries are correctly set.
    """
    test_agent = "TestAgent"
    test_max_retries = 5
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        agent_name=test_agent,
        max_retries=test_max_retries
    )
    assert wrapper._agent_name == test_agent
    assert wrapper._max_retries == test_max_retries


def test_constructor_initializes_system_prompt_in_history():
    """
    Verify that the system prompt is correctly added as the first message in the conversation history.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE
    )
    assert wrapper._messages[0] == {"role": "system", "content": SYSTEM_MESSAGE}


# ============================================================================
# JSON Instruction Generation Tests (_create_json_instructions)
# ============================================================================

def test_create_json_instructions_contains_JSON_schema_keyword():
    """
    Verify that the instructions include the "JSON Schema:" keyword.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE
    )
    instructions = wrapper._create_json_instructions()
    assert "JSON Schema:" in instructions


def test_create_json_instructions_contains_Content_Requirements_keyword():
    """
    Verify that the instructions include the "Content Requirements:" keyword.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE
    )
    instructions = wrapper._create_json_instructions()
    assert "Content Requirements:" in instructions


def test_create_json_instructions_contains_Instructions_keyword():
    """
    Verify that the instructions include the "Instructions:" keyword.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE
    )
    instructions = wrapper._create_json_instructions()
    assert "Instructions:" in instructions


def test_create_json_instructions_includes_schema_values():
    """
    Verify that the instructions include keys from the schema such as "action" and "reason".
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE
    )
    instructions = wrapper._create_json_instructions()
    assert "action" in instructions
    assert "reason" in instructions


# ============================================================================
# Step Method Tests (step)
# ============================================================================

def test_step_valid_response_returns_correct_json(monkeypatch):
    """
    Verify that step returns the parsed JSON object when the LLM provides a valid JSON response.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0
    )
    dummy_response = create_dummy_response(VALID_JSON_RESPONSE)
    wrapper._chat_completion = MagicMock(return_value=dummy_response)

    result = wrapper.step("Test prompt")
    expected_result = json.loads(VALID_JSON_RESPONSE)
    assert result == expected_result


def test_step_valid_response_updates_user_message(monkeypatch):
    """
    Verify that step appends a user message (with prompt + JSON instructions) to the conversation history.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0
    )
    dummy_response = create_dummy_response(VALID_JSON_RESPONSE)
    wrapper._chat_completion = MagicMock(return_value=dummy_response)
    prompt = "Test prompt"

    initial_count = len(wrapper._messages)
    wrapper.step(prompt)

    # Confirm that there is an additional user message containing the prompt text.
    user_messages = [msg for msg in wrapper._messages if msg["role"] == "user" and prompt in msg["content"]]
    assert len(user_messages) == 1
    # Two messages should have been added: one user and one assistant.
    assert len(wrapper._messages) == initial_count + 2


def test_step_valid_response_appends_assistant_message(monkeypatch):
    """
    Verify that step appends the assistant's JSON response to the conversation history.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0
    )
    dummy_response = create_dummy_response(VALID_JSON_RESPONSE)
    wrapper._chat_completion = MagicMock(return_value=dummy_response)
    prompt = "Test prompt"

    wrapper.step(prompt)
    # The last message should be from the assistant.
    assistant_message = wrapper._messages[-1]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == VALID_JSON_RESPONSE


def test_step_retries_on_invalid_then_valid_response(monkeypatch):
    """
    Verify that step retries when the first response is invalid, and then returns a valid JSON object after a successful retry.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0,
        max_retries=2
    )
    invalid_dummy = create_dummy_response(INVALID_JSON_RESPONSE)
    valid_dummy = create_dummy_response(VALID_JSON_RESPONSE)
    call_count = {"count": 0}

    def side_effect(_):
        call_count["count"] += 1
        # Return invalid response on first call; valid response on second.
        return valid_dummy if call_count["count"] == 2 else invalid_dummy

    wrapper._chat_completion = MagicMock(side_effect=side_effect)
    result = wrapper.step("Test prompt")
    expected_result = json.loads(VALID_JSON_RESPONSE)
    assert result == expected_result
    assert call_count["count"] == 2


def test_step_raises_error_after_max_retries(monkeypatch):
    """
    Verify that step raises a ValueError after exceeding the maximum number of retries when all responses are invalid.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0,
        max_retries=2
    )
    wrapper._chat_completion = MagicMock(return_value=create_dummy_response(INVALID_JSON_RESPONSE))
    with pytest.raises(ValueError, match="Maximum retries reached"):
        wrapper.step("Test prompt")


def test_step_handles_llm_api_exception_and_retries(monkeypatch):
    """
    Verify that step retries and eventually raises a ValueError when _chat_completion consistently raises an exception.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0,
        max_retries=2
    )

    def always_fail(_):
        raise Exception("Simulated API failure")

    wrapper._chat_completion = MagicMock(side_effect=always_fail)
    with pytest.raises(ValueError, match="Maximum retries reached"):
        wrapper.step("Test prompt")


def test_step_empty_prompt_returns_valid_json(monkeypatch):
    """
    Verify that step correctly processes an empty prompt by appending JSON instructions and returning a valid JSON response.
    """
    wrapper = LLMModelWrapper(
        response_schema=DUMMY_SCHEMA,
        system_message=SYSTEM_MESSAGE,
        verbose=0
    )
    dummy_response = create_dummy_response(VALID_JSON_RESPONSE)
    wrapper._chat_completion = MagicMock(return_value=dummy_response)
    result = wrapper.step("")
    expected_result = json.loads(VALID_JSON_RESPONSE)
    assert result == expected_result
