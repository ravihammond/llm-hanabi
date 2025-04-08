import copy
import json
import inspect
from typing import Any, Tuple

import pytest
from utils.json_validator import JsonValidator

# -----------------------------------------------------------------------------
# Custom validator functions (used only in tests)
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
    # New key: details — a list of dictionaries.
    "details": [
        {"description": "A sample detail", "value": 100},
        {"description": "Another detail", "value": 200},
    ],
}

sample_schema = {
    "answer": {
        "type": str,
        "content_description": (
            "Provide a short, concise response directly addressing the question. "
            "It should be a clear one- or two-sentence summary."
        ),
        "validator": validate_answer,
    },
    "explanation": {
        "type": str,
        "content_description": (
            "Offer a detailed, step-by-step explanation of your reasoning. Include "
            "context, examples, or any relevant background information that supports "
            "your answer."
        ),
    },
    "metadata": {
        "type": {
            "timestamp": {
                "type": "ISO 8601 formatted timestamp",
                "content_description": (
                    "Include the exact time when the response is generated, "
                    "formatted as an ISO 8601 string (e.g., "
                    "\"2025-04-07T12:34:56Z\")."
                ),
                "validator": validate_timestamp,
            }
        },
    },
    "count": {
        "type": int,
        "content_description": "Number of items.",
    },
    "flag": {
        "type": bool,
        "content_description": "A boolean flag.",
    },
    "items": {
        "type": [str],
        "content_description": "A list of items, each a string.",
    },
    "details": {
        "type": [
            {
                "description": {
                    "type": str,
                    "content_description": "A description for the detail.",
                },
                "value": {
                    "type": int,
                    "content_description": (
                        "A numeric value associated with the detail."
                    ),
                },
            }
        ],
        "content_description": (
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
# Tests for the Constructor (__init__) and Schema Format Validation
# -----------------------------------------------------------------------------
def test_constructor_valid_schema():
    """Instantiating JsonValidator with a valid schema should succeed."""
    schema = {
        "test": {
            "type": str,
            "content_description": "A simple string.",
        }
    }
    v = JsonValidator(schema)
    assert isinstance(v, JsonValidator)


def test_constructor_missing_type_key():
    """A schema missing the 'type' key should raise a ValueError."""
    schema = {"test": {"content_description": "Missing type key."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Missing 'type'" in str(excinfo.value)


def test_constructor_non_dict_schema_entry():
    """A non-dict schema entry should raise a ValueError."""
    schema = {"test": "Not a dict"}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a dict" in str(excinfo.value)


def test_constructor_invalid_type_value():
    """A schema with an invalid type value should raise a ValueError."""
    schema = {"test": {"type": 123, "content_description": "Invalid type value."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Invalid type for key" in str(excinfo.value)


def test_constructor_list_schema_wrong_length():
    """A list-type schema with more than one element should raise a ValueError."""
    schema = {"test": {"type": [str, int], "content_description": "List with too many elements."}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have exactly one element" in str(excinfo.value)


def test_constructor_validator_not_callable():
    """A validator that is not callable should raise a ValueError."""
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator not callable.",
            "validator": 42,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be callable" in str(excinfo.value)


def test_constructor_validator_wrong_parameter_count():
    """A validator with a wrong number of parameters should raise a ValueError."""
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator with wrong parameter count.",
            "validator": lambda a, b: (True, a, ""),
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must accept exactly one argument" in str(excinfo.value)


def test_constructor_validator_missing_return_annotation():
    """A validator missing a return annotation should raise a ValueError."""
    def invalid_validator(a):
        return True, a, ""
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator with no return annotation.",
            "validator": invalid_validator,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have a return type annotation" in str(excinfo.value)


def test_constructor_validator_wrong_return_annotation():
    """A validator with a wrong return annotation should raise a ValueError."""
    def wrong_return_validator(a) -> int:
        return 42
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator with wrong return annotation.",
            "validator": wrong_return_validator,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have a return type of Tuple[bool, Any, str]" in str(excinfo.value)


def test_constructor_content_description_not_string():
    """A non-string content_description should raise a ValueError."""
    schema = {"test": {"type": str, "content_description": 123}}
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a string" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for get_schema_string()
# -----------------------------------------------------------------------------
def test_get_schema_string_simple_types(validator):
    """get_schema_string() should return simple types in angle brackets."""
    schema_str = validator.get_schema_string(pretty=True)
    assert '"answer": "<str>"' in schema_str
    assert '"count": "<int>"' in schema_str


def test_get_schema_string_nested_dict(validator):
    """A nested dict in the schema should be serialized correctly by get_schema_string()."""
    schema_str = validator.get_schema_string(pretty=True)
    assert '"metadata": {' in schema_str
    assert '"timestamp": "<ISO 8601 formatted timestamp>"' in schema_str


def test_get_schema_string_list_type(validator):
    """A list-type schema should be represented with a 'child' field showing the element type."""
    schema_str = validator.get_schema_string(pretty=True)
    assert '"items": {' in schema_str
    assert '"type": "<list>"' in schema_str
    assert '"child": "<str>"' in schema_str


# -----------------------------------------------------------------------------
# Tests for get_content_requirements() and get_content_requirements_string()
# -----------------------------------------------------------------------------
def test_get_content_requirements_structure(validator):
    """get_content_requirements() should return all keys with a content_description."""
    content_req = validator.get_content_requirements()
    assert "answer" in content_req
    assert "content_description" in content_req["answer"]


def test_get_content_requirements_string_format(validator):
    """get_content_requirements_string() should return a well-formatted string with bullet points."""
    req_str = validator.get_content_requirements_string()
    assert '- "answer":' in req_str
    assert '- "metadata":' in req_str


# -----------------------------------------------------------------------------
# Tests for the Internal Recursive Validation (_validate_schema())
# -----------------------------------------------------------------------------
def test_validate_schema_base_case_type(validator):
    """_validate_schema() should validate a base type (e.g. int) correctly."""
    try:
        validator._validate_schema(5, int, "base")
    except Exception as e:
        pytest.fail(f"Base case type validation failed: {e}")


def test_validate_schema_base_case_str_description(validator):
    """_validate_schema() should validate a base case string correctly."""
    try:
        validator._validate_schema("hello", "expected string", "base")
    except Exception as e:
        pytest.fail(f"Base case string validation failed: {e}")


def test_validate_schema_recurses_on_dict(validator):
    """_validate_schema() should recurse correctly into nested dictionaries."""
    schema = {"outer": {"type": {"inner": {"type": int}}}}
    data = {"outer": {"inner": 10}}
    try:
        validator._validate_schema(data, schema, "root")
    except Exception as e:
        pytest.fail(f"Nested dict validation failed: {e}")


def test_validate_schema_recurses_on_list(validator):
    """_validate_schema() should validate list elements correctly."""
    schema = {"list": {"type": [int]}}
    data = {"list": [1, 2, 3]}
    try:
        validator._validate_schema(data, schema, "root")
    except Exception as e:
        pytest.fail(f"List recursion validation failed: {e}")


def test_validate_schema_custom_validator_success(validator):
    """If a custom validator returns success, _validate_schema() should pass."""
    try:
        validator._validate_schema(
            "forty-two",
            {"type": str, "validator": validate_answer},
            "answer",
        )
    except Exception as e:
        pytest.fail(f"Custom validator success test failed: {e}")


def test_validate_schema_custom_validator_failure(validator):
    """If a custom validator fails, _validate_schema() should raise a ValueError."""
    with pytest.raises(ValueError) as excinfo:
        validator._validate_schema(
            "invalid", {"type": str, "validator": validate_answer}, "answer"
        )
    assert "Invalid answer" in str(excinfo.value)


# -----------------------------------------------------------------------------
# Tests for the Public validate() Method
# -----------------------------------------------------------------------------
def test_validate_valid_json(validator):
    """validate() should return success for valid JSON conforming to the schema."""
    json_str = json.dumps(base_valid)
    success, data, error = validator.validate(json_str)
    assert success, f"Expected valid JSON but got error: {error}"


def test_validate_invalid_json(validator):
    """Malformed JSON should cause validate() to return failure."""
    json_str = (
        '{"answer": "Valid answer", "explanation": "Test", "metadata": '
        '{"timestamp": "2023-10-08T12:34:56Z"}'
    )
    success, data, error = validator.validate(json_str)
    assert not success
    assert "Invalid JSON" in error


def test_validate_missing_keys(validator):
    """Missing required keys should cause validate() to fail."""
    data = copy.deepcopy(base_valid)
    data.pop("answer")
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "Missing key 'answer'" in error


def test_validate_wrong_type_explanation(validator):
    """Invalid type for 'explanation' should cause validate() to fail."""
    data = copy.deepcopy(base_valid)
    data["explanation"] = 123
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error


def test_validate_wrong_type_count(validator):
    """Invalid type for 'count' should cause validate() to fail."""
    data = copy.deepcopy(base_valid)
    data["count"] = "five"
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type int" in error


def test_validate_wrong_type_flag(validator):
    """Invalid type for 'flag' should cause validate() to fail."""
    data = copy.deepcopy(base_valid)
    data["flag"] = "true"
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type bool" in error


def test_validate_wrong_type_items(validator):
    """Invalid type for 'items' (e.g. list of ints) should cause validate() to fail."""
    data = copy.deepcopy(base_valid)
    data["items"] = [1, 2, 3]
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error


def test_validate_custom_validator_for_answer_success(validator):
    """validate() should pass when the 'answer' custom validator accepts the value."""
    data = copy.deepcopy(base_valid)
    data["answer"] = "forty-two"
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert success

def test_validate_custom_validator_for_answer_failure(validator):
    """validate() should fail when the 'answer' custom validator rejects the value."""
    data = copy.deepcopy(base_valid)
    data["answer"] = "100"
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "Invalid answer" in error


def test_validate_new_details_valid(validator):
    """Valid 'details' data should pass validation."""
    data = copy.deepcopy(base_valid)
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert success

def test_validate_new_details_invalid_description(validator):
    """A non-string 'description' in a detail should fail validation."""
    data = copy.deepcopy(base_valid)
    data["details"][0]["description"] = 123
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error

def test_validate_new_details_invalid_value(validator):
    """A non-int 'value' in a detail should fail validation."""
    data = copy.deepcopy(base_valid)
    data["details"][1]["value"] = "two hundred"
    json_str = json.dumps(data)
    success, data_out, error = validator.validate(json_str)
    assert not success
    assert "expected type int" in error

