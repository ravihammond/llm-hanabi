import copy
import json
import inspect
from typing import Any, Tuple
import pytest
from utils.json_validator import JsonValidator

# Custom validators defined here (moved from production)
def validate_timestamp(value: Any) -> Tuple[bool, Any, str]:
    """Validate that value is a valid ISO 8601 timestamp.
    
    Args:
        value: The value to validate.
    
    Returns:
        (True, value, "") if valid, else (False, value, error message).
    """
    from dateutil.parser import isoparse
    try:
        isoparse(value)
        return True, value, ""
    except Exception:
        return False, value, "Invalid ISO 8601 formatted timestamp."

def validate_answer(value: Any) -> Tuple[bool, Any, str]:
    """Custom validator for the 'answer' key.
    
    Args:
        value: The value to validate.
    
    Returns:
        (True, value, "") if valid; otherwise (False, value, error message).
    """
    valid_answers = ["42", "forty-two", "the answer"]
    if isinstance(value, str) and value in valid_answers:
        return True, value, ""
    return False, value, "Invalid answer. Must be one of: " + ", ".join(valid_answers)

# Base valid JSON dictionary.
base_valid = {
    "answer": "42",
    "explanation": "Because it is the answer to life, the universe, and everything.",
    "metadata": {"timestamp": "2023-10-08T12:34:56Z"},
    "count": 5,
    "flag": True,
    "items": ["item1", "item2"],
    # New key: details – a list of dictionaries.
    "details": [
        {
            "description": "A sample detail",
            "value": 100,
        },
        {
            "description": "Another detail",
            "value": 200,
        }
    ],
}

# Expanded sample schema with the new "details" key and custom validator for "answer".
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
            "context, examples, or any relevant background information that supports your answer."
        ),
    },
    "metadata": {
        "type": {
            "timestamp": {
                "type": "ISO 8601 formatted timestamp",
                "content_description": (
                    "Include the exact time when the response is generated, formatted as an ISO 8601 string "
                    "(e.g., \"2025-04-07T12:34:56Z\")."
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
                    "content_description": "A description for the detail."
                },
                "value": {
                    "type": int,
                    "content_description": "A numeric value associated with the detail."
                },
            }
        ],
        "content_description": "A list of detail objects, each with a description and a numeric value."
    },
}

# Fixture for the validator.
@pytest.fixture
def validator() -> JsonValidator:
    return JsonValidator(sample_schema)

# =================== Tests for validate() ===================

def test_valid_json(validator):
    json_str = json.dumps(base_valid)
    success, data, error = validator.validate(json_str)
    assert success, f"Expected valid JSON but got error: {error}"

def test_invalid_json(validator):
    json_str = '{"answer": "Valid answer", "explanation": "Test", "metadata": {"timestamp": "2023-10-08T12:34:56Z"}'
    success, data, error = validator.validate(json_str)
    assert not success
    assert "Invalid JSON" in error

def test_missing_key(validator):
    data = copy.deepcopy(base_valid)
    data.pop("answer")
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "Missing key 'answer'" in error

def test_unknown_key(validator):
    data = copy.deepcopy(base_valid)
    data["extra"] = "I am extra"
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    # Unknown keys are ignored.
    assert success

# Separate tests for wrong types.
def test_wrong_type_answer(validator):
    data = copy.deepcopy(base_valid)
    data["answer"] = 42  # Wrong type: custom validator for "answer" should fail.
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "Invalid answer" in error

def test_wrong_type_explanation(validator):
    data = copy.deepcopy(base_valid)
    data["explanation"] = 123
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error

def test_wrong_type_metadata_timestamp(validator):
    data = copy.deepcopy(base_valid)
    data["metadata"]["timestamp"] = 12345
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "Invalid ISO 8601 formatted timestamp" in error

def test_wrong_type_count(validator):
    data = copy.deepcopy(base_valid)
    data["count"] = "five"
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type int" in error

def test_wrong_type_flag(validator):
    data = copy.deepcopy(base_valid)
    data["flag"] = "true"
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type bool" in error

def test_wrong_type_items(validator):
    data = copy.deepcopy(base_valid)
    data["items"] = [1, 2, 3]
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error

# Additional tests for the "details" key.
def test_valid_details(validator):
    data = copy.deepcopy(base_valid)
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert success

def test_invalid_details_wrong_desc_type(validator):
    data = copy.deepcopy(base_valid)
    data["details"][0]["description"] = 123
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type str" in error

def test_invalid_details_wrong_value_type(validator):
    data = copy.deepcopy(base_valid)
    data["details"][1]["value"] = "two hundred"
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "expected type int" in error

# Tests for custom validator for "answer".
def test_custom_validator_answer_success(validator):
    data = copy.deepcopy(base_valid)
    data["answer"] = "forty-two"  # Valid answer.
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert success

def test_custom_validator_answer_failure(validator):
    data = copy.deepcopy(base_valid)
    data["answer"] = "100"  # Invalid answer.
    json_str = json.dumps(data)
    success, out, error = validator.validate(json_str)
    assert not success
    assert "Invalid answer" in error

# =================== Tests for Schema Format ===================

def test_schema_valid():
    schema = {
        "test": {
            "type": str,
            "content_description": "A simple string."
        }
    }
    # This should succeed.
    JsonValidator(schema)

def test_schema_missing_type():
    schema = {
        "test": {
            "content_description": "Missing type key."
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Missing 'type' in schema definition" in str(excinfo.value)

def test_schema_non_dict_definition():
    schema = {
        "test": "Not a dict"
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a dict" in str(excinfo.value)

def test_schema_invalid_type_value():
    schema = {
        "test": {
            "type": 123,
            "content_description": "Invalid type value."
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "Invalid type for key" in str(excinfo.value)

def test_schema_list_wrong_length():
    schema = {
        "test": {
            "type": [str, int],
            "content_description": "List with more than one element."
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must have exactly one element" in str(excinfo.value)

def test_schema_validator_not_callable():
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator not callable.",
            "validator": 42
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be callable" in str(excinfo.value)

def test_schema_validator_wrong_param_count():
    schema = {
        "test": {
            "type": str,
            "content_description": "Validator with wrong parameter count.",
            "validator": lambda a, b: (True, a, "")
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must accept exactly one argument" in str(excinfo.value)

def test_schema_validator_lacks_return_annotation():
    # Define a function without return annotation.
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

def test_schema_validator_wrong_return_annotation():
    # Define a function with wrong return annotation.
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

def test_schema_content_description_not_string():
    schema = {
        "test": {
            "type": str,
            "content_description": 123,
        }
    }
    with pytest.raises(ValueError) as excinfo:
        JsonValidator(schema)
    assert "must be a string" in str(excinfo.value)

