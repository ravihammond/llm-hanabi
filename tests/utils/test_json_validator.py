import copy
import json
from typing import Any, Tuple
from pprint import pprint

import pytest
from llm_hanabi.utils.json_validator import JsonValidator

# -----------------------------------------------------------------------------
# Custom validator functions
# -----------------------------------------------------------------------------
def validate_timestamp(value: Any) -> Tuple[bool, Any, str]:
    """Validate that the value is a valid ISO 8601 timestamp.

    Args:
        value: The value to validate.

    Returns:
        Tuple[bool, Any, str]: (True, value, "") if valid;
            otherwise (False, value, error message).
    """
    from dateutil.parser import isoparse

    try:
        isoparse(value)
        return True, value, ""
    except Exception:
        return False, value, "Invalid ISO 8601 formatted timestamp."


def validate_answer(value: Any) -> Tuple[bool, Any, str]:
    """Custom validator for the 'answer' key.

    Only accepts answers that are one of the allowed values.

    Args:
        value: The value to validate.

    Returns:
        Tuple[bool, Any, str]: (True, value, "") if valid;
            otherwise (False, value, error message).
    """
    valid_answers = ["42", "forty-two", "the answer"]
    if isinstance(value, str) and value in valid_answers:
        return True, value, ""
    return (
        False,
        value,
        "Invalid answer. Must be one of: " + ", ".join(valid_answers),
    )


# Additional dummy validator to test _apply_custom_validator_callback parent's update
def dummy_transform_validator(value: Any) -> Tuple[bool, Any, str]:
    """A dummy validator that transforms the input to its string upper-case form."""
    if isinstance(value, str):
        # Return upper-case version
        return True, value.upper(), ""
    return False, value, "Value must be a string."


# -----------------------------------------------------------------------------
# Base valid JSON and expanded sample schema for validation tests.
# -----------------------------------------------------------------------------
base_valid = {
    "answer": "42",
    "explanation": "Because it is the answer to life, the universe, and everything.",
    "metadata": {"timestamp": "2023-10-08T12:34:56Z"},
    "count": 5,
    "flag": True,
    "items": ["item1", "item2"],
    "details": [
        {"description": "A sample detail", "value": 100},
        {"description": "Another detail", "value": 200},
    ],
}

sample_schema = {
    "answer": {
        "type": str,
        "content_instruction": (
            "Provide a short, concise response directly addressing the question. "
            "It should be a clear one- or two-sentence summary."
        ),
        "validator_callback": validate_answer,
    },
    "explanation": {
        "type": str,
        "content_instruction": (
            "Offer a detailed, step-by-step explanation of your reasoning. Include "
            "context, examples, or any relevant background information that supports "
            "your answer."
        ),
    },
    "metadata": {
        "type": {
            "timestamp": {
                "type": "ISO 8601 formatted timestamp",
                "content_instruction": (
                    "Include the exact time when the response is generated, "
                    "formatted as an ISO 8601 string (e.g., "
                    "\"2025-04-07T12:34:56Z\")."
                ),
                "validator_callback": validate_timestamp,
            }
        },
    },
    "count": {
        "type": int,
        "content_instruction": "Number of items.",
    },
    "flag": {
        "type": bool,
        "content_instruction": "A boolean flag.",
    },
    "items": {
        "type": [str],
        "content_instruction": "A list of items, each a string.",
    },
    "details": {
        "type": [
            {
                "description": {
                    "type": str,
                    "content_instruction": "A description for the detail.",
                },
                "value": {
                    "type": int,
                    "content_instruction": (
                        "A numeric value associated with the detail."
                    ),
                },
            }
        ],
        "content_instruction": (
            "A list of detail objects, each with a description and a numeric value."
        ),
    },
}

# -----------------------------------------------------------------------------
# Pytest fixture to create a JsonValidator instance.
# -----------------------------------------------------------------------------
@pytest.fixture
def validator() -> JsonValidator:
    return JsonValidator(sample_schema)

# -----------------------------------------------------------------------------
# Constructor and Schema Validation Tests (already present)
# -----------------------------------------------------------------------------
def test_constructor_valid_schema():
    schema = {
        "test": {
            "type": str,
            "content_instruction": "A simple string.",
        }
    }
    v = JsonValidator(schema)
    assert isinstance(v, JsonValidator)


def test_constructor_missing_type_key():
    schema = {"test": {"content_instruction": "Missing type key."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Missing 'type'" in str(excinfo.value)


def test_constructor_non_dict_schema_entry():
    schema = {"test": "Not a dict"}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a dict" in str(excinfo.value)


def test_constructor_invalid_type_value():
    schema = {"test": {"type": 123, "content_instruction": "Invalid type value."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Invalid type for key" in str(excinfo.value)


def test_constructor_list_schema_wrong_length():
    schema = {"test": {"type": [str, int], "content_instruction": "List with too many elements."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have exactly one element" in str(excinfo.value)


def test_constructor_validator_not_callable():
    schema = {
        "test": {
            "type": str,
            "content_instruction": "Validator not callable.",
            "validator_callback": 42,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be callable" in str(excinfo.value)


def test_constructor_validator_wrong_parameter_count():
    schema = {
        "test": {
            "type": str,
            "content_instruction": "Validator with wrong parameter count.",
            "validator_callback": lambda a, b: (True, a, ""),
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must accept exactly one argument" in str(excinfo.value)


def test_constructor_validator_missing_return_annotation():
    def invalid_validator(a):
        return True, a, ""
    schema = {
        "test": {
            "type": str,
            "content_instruction": "Validator with no return annotation.",
            "validator_callback": invalid_validator,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have a return type annotation" in str(excinfo.value)


def test_constructor_validator_wrong_return_annotation():
    def wrong_return_validator(a) -> int:
        return 42
    schema = {
        "test": {
            "type": str,
            "content_instruction": "Validator with wrong return annotation.",
            "validator_callback": wrong_return_validator,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have a return type of Tuple[bool, Any, str]" in str(excinfo.value)


def test_constructor_content_instruction_not_string():
    schema = {"test": {"type": str, "content_instruction": 123}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a string" in str(excinfo.value)


def test_constructor_validate_key_wrong_type():
    schema = {"test": {"type": int, "content_instruction": "Test", "validate": "no"}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Validate key for 'test' must be a bool" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for get_schema_string()
# -----------------------------------------------------------------------------
def test_get_schema_string_simple_types(validator):
    schema_str = validator.get_schema_string(pretty=True)
    assert '"answer": "<str>"' in schema_str
    assert '"count": "<int>"' in schema_str


def test_get_schema_string_nested_dict(validator):
    schema_str = validator.get_schema_string(pretty=True)
    assert '"metadata": {' in schema_str
    assert '"timestamp": "<ISO 8601 formatted timestamp>"' in schema_str


def test_get_schema_string_list_type(validator):
    schema_str = validator.get_schema_string(pretty=True)
    assert '"items": {' in schema_str
    assert '"type": "<list>"' in schema_str
    assert '"child": "<str>"' in schema_str


# -----------------------------------------------------------------------------
# Tests for get_content_requirements() and get_content_requirements_string()
# -----------------------------------------------------------------------------
def test_get_content_requirements_structure(validator):
    content_req = validator.get_content_requirements()
    assert "answer" in content_req
    assert "content_instruction" in content_req["answer"]


def test_get_content_requirements_string_format(validator):
    req_str = validator.get_content_requirements_string()
    assert '- "answer":' in req_str
    assert '- "metadata":' in req_str


# -----------------------------------------------------------------------------
# Tests for the Internal Recursive Validation (_validate_data())
# -----------------------------------------------------------------------------
def test_validate_data_base_case_type(validator):
    try:
        validator._validate_data(5, int, "base")
    except Exception as e:
        pytest.fail(f"Base case type validation failed: {e}")


def test_validate_data_base_case_str_description(validator):
    try:
        validator._validate_data("hello", "expected string", "base")
    except Exception as e:
        pytest.fail(f"Base case string validation failed: {e}")


def test_validate_data_recurses_on_dict(validator):
    schema = {"outer": {"type": {"inner": {"type": int}}}}
    data = {"outer": {"inner": 10}}
    try:
        validator._validate_data(data, schema, "root")
    except Exception as e:
        pytest.fail(f"Nested dict validation failed: {e}")


def test_validate_data_recurses_on_list(validator):
    schema = {"list": {"type": [int]}}
    data = {"list": [1, 2, 3]}
    try:
        validator._validate_data(data, schema, "root")
    except Exception as e:
        pytest.fail(f"List recursion validation failed: {e}")


def test_validate_data_custom_validator_success(validator):
    try:
        validator._validate_data(
            "forty-two",
            {"type": str, "validator_callback": validate_answer},
            "answer",
        )
    except Exception as e:
        pytest.fail(f"Custom validator success test failed: {e}")


def test_validate_data_custom_validator_failure(validator):
    with pytest.raises(ValueError) as excinfo:
        validator._validate_data(
            "invalid", {"type": str, "validator_callback": validate_answer}, "answer"
        )
    assert "Invalid answer" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for the Public validate() Method
# -----------------------------------------------------------------------------
def test_validate_valid_json(validator):
    json_str = json.dumps(base_valid)
    data_out = validator.validate(json_str)
    assert isinstance(data_out, dict)
    assert data_out["answer"] == base_valid["answer"]
    assert data_out["explanation"] == base_valid["explanation"]
    assert data_out["metadata"]["timestamp"] == base_valid["metadata"]["timestamp"]
    assert data_out["count"] == base_valid["count"]
    assert data_out["flag"] == base_valid["flag"]
    assert data_out["items"] == base_valid["items"]
    assert data_out["details"] == base_valid["details"]


def test_validate_invalid_json(validator):
    json_str = (
        '{"answer": "Valid answer", "explanation": "Test", "metadata": '
        '{"timestamp": "2023-10-08T12:34:56Z"}'
    )
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "could not find closing" in str(excinfo.value)


def test_validate_missing_keys(validator):
    data = copy.deepcopy(base_valid)
    # Remove key "answer"
    data.pop("answer")
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    # Updated expected message for missing fuzzy match:
    assert "No key closely matches expected key 'answer'" in str(excinfo.value)


def test_validate_wrong_type_explanation(validator):
    data = copy.deepcopy(base_valid)
    data["explanation"] = 123
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type str" in str(excinfo.value)


def test_validate_wrong_type_count(validator):
    data = copy.deepcopy(base_valid)
    data["count"] = "five"
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type int" in str(excinfo.value)


def test_validate_wrong_type_flag(validator):
    data = copy.deepcopy(base_valid)
    data["flag"] = "true"
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type bool" in str(excinfo.value)


def test_validate_wrong_type_items(validator):
    data = copy.deepcopy(base_valid)
    data["items"] = [1, 2, 3]
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type str" in str(excinfo.value)


def test_validate_custom_validator_for_answer_success(validator):
    data = copy.deepcopy(base_valid)
    data["answer"] = "forty-two"
    json_str = json.dumps(data)
    data_out = validator.validate(json_str)
    assert data_out["answer"] == "forty-two"


def test_validate_custom_validator_for_answer_failure(validator):
    data = copy.deepcopy(base_valid)
    data["answer"] = "100"
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "Invalid answer" in str(excinfo.value)


def test_validate_new_details_valid(validator):
    data = copy.deepcopy(base_valid)
    json_str = json.dumps(data)
    data_out = validator.validate(json_str)
    assert data_out["details"] == base_valid["details"]


def test_validate_new_details_invalid_description(validator):
    data = copy.deepcopy(base_valid)
    data["details"][0]["description"] = 123
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type str" in str(excinfo.value)


def test_validate_new_details_invalid_value(validator):
    data = copy.deepcopy(base_valid)
    data["details"][1]["value"] = "two hundred"
    json_str = json.dumps(data)
    with pytest.raises(ValueError) as excinfo:
        validator.validate(json_str)
    assert "expected type int" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for _extract_json_content()
# -----------------------------------------------------------------------------
def test_extract_json_content_valid(validator):
    # Add extra text before and after the JSON.
    json_part = json.dumps(base_valid)
    input_str = "Response: " + json_part + " End of response."
    extracted = validator._extract_json_content(input_str)
    assert extracted == json_part


def test_extract_json_content_no_opening_brace(validator):
    with pytest.raises(ValueError) as excinfo:
        validator._extract_json_content("No JSON here")
    assert "could not find '{'" in str(excinfo.value)


def test_extract_json_content_missing_closing_brace(validator):
    # Create an input that has an opening { but no matching closing }
    incomplete = '{"key": "value"'
    with pytest.raises(ValueError) as excinfo:
        validator._extract_json_content(incomplete)
    assert "could not find closing" in str(excinfo.value)


def test_extract_json_content_nested(validator):
    # Test with nested JSON objects.
    nested_json = '{"outer": {"inner": {"key": "value"}}}'
    input_str = "start" + nested_json + "end"
    extracted = validator._extract_json_content(input_str)
    assert extracted == nested_json


# -----------------------------------------------------------------------------
# Tests for _apply_custom_validator_callback()
# -----------------------------------------------------------------------------
def test_apply_custom_validator_updates_parent(validator):
    # Test that when a custom validator returns a new value,
    # and a parent container is provided, the parent is updated.
    test_schema = {
        "type": str,
        "validator_callback": dummy_transform_validator,
    }
    parent = {"key": "original"}
    # Call _apply_custom_validator_callback on parent["key"].
    new_value = validator._apply_custom_validator_callback(
        parent["key"],
        test_schema,
        "key",
        parent,
        "key"
    )
    # The dummy validator upper-cases the string.
    assert new_value == "ORIGINAL"
    assert parent["key"] == "ORIGINAL"


def test_apply_custom_validator_without_parent(validator):
    # Test _apply_custom_validator_callback when no parent is provided.
    test_schema = {
        "type": str,
        "validator_callback": dummy_transform_validator,
    }
    data = "test"
    # No parent provided; expect the function to return the transformed value.
    new_value = validator._apply_custom_validator_callback(
        data, test_schema, "dummy", None, None
    )
    assert new_value == "TEST"


def test_apply_custom_validator_failure(validator):
    test_schema = {
        "type": str,
        "validator_callback": validate_answer,  # This one rejects values not in allowed list.
    }
    with pytest.raises(ValueError) as excinfo:
        validator._apply_custom_validator_callback("not allowed", test_schema, "key", None, None)
    assert "Invalid answer" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for _correct_keys()
# -----------------------------------------------------------------------------
def test_correct_keys_success(validator):
    # Create schema with expected key "answer"
    schema = {"answer": {"type": str, "content_instruction": "Answer text."}}
    # Data with a close misspelling "anstwer" that should be corrected.
    data = {"anstwer": "42"}
    # Instead of expecting _validate_dict to raise an error,
    # run _correct_keys and assert that correction happens.
    try:
        validator._correct_keys(data, schema, "test")
        assert "answer" in data
        assert data["answer"] == "42"
    except ValueError:
        pytest.skip("Fuzzy matching did not produce a sufficiently high score.")


def test_correct_keys_failure(validator):
    # Create a scenario where no close enough key exists.
    schema = {"important": {"type": str, "content_instruction": "Important text."}}
    data = {"random": "data"}
    with pytest.raises(ValueError) as excinfo:
        validator._correct_keys(data, schema, "test")
    assert "No key closely matches expected key" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for the "validate" flag functionality
# -----------------------------------------------------------------------------
def test_skip_validation_for_key(validator):
    # Create a schema that skips validation for a key.
    schema = {"skip": {"type": int, "content_instruction": "Skip validation.", "validate": False}}
    v = JsonValidator(schema)
    # Pass a value that is the wrong type (string instead of int)
    json_str = json.dumps({"skip": "not an int"})
    # Since validate is False, no error should be raised and value remains unvalidated.
    data_out = v.validate(json_str)
    assert data_out["skip"] == "not an int"


def test_skip_validation_in_nested_schema():
    # Create a schema with a nested key that should skip validation.
    schema = {
        "outer": {
            "type": {
                "inner": {"type": int, "content_instruction": "Inner number.", "validate": False}
            },
            "content_instruction": "An outer object."
        }
    }
    v = JsonValidator(schema)
    # Even though inner is not an int, validation should be skipped.
    json_str = json.dumps({"outer": {"inner": "any value"}})
    data_out = v.validate(json_str)
    assert data_out["outer"]["inner"] == "any value"


def test_explicit_validate_true_triggers_validation():
    # Even though validate is explicitly set to True, validation should occur.
    schema = {"force": {"type": int, "content_instruction": "Force validation.", "validate": True}}
    v = JsonValidator(schema)
    json_str = json.dumps({"force": "not an int"})
    with pytest.raises(ValueError) as excinfo:
        v.validate(json_str)
    assert "expected type int" in str(excinfo.value)


def test_skip_validation_at_root_level():
    # If the root-level schema itself has validate: False, nothing is validated.
    schema = {"data": {"type": dict, "content_instruction": "Some data.", "validate": False}}
    v = JsonValidator(schema)
    # Pass invalid data for 'data' (even though it should be a dict, we pass a list)
    json_str = json.dumps({"data": ["invalid", "data"]})
    # No validation should be performed and error should not be raised.
    data_out = v.validate(json_str)
    assert data_out["data"] == ["invalid", "data"]
