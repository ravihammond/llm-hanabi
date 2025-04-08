import argparse
import json
import inspect
from typing import Any, Callable, Dict, List, Tuple
from dateutil.parser import isoparse


# Type alias for custom validator function.
ValidatorFunc = Callable[[Any], Tuple[bool, Any, str]]

# Schema definition type.
SchemaDefinition = Dict[str, Any]

def _validate_timestamp(value: Any) -> Tuple[bool, Any, str]:
    """Validate that value is a valid ISO 8601 timestamp.
    Args:
        value (Any): The value to validate.
    Returns:
        Tuple[bool, Any, str]: (True, value, "") if valid, otherwise (False, value, error message).
    """
    try:
        isoparse(value)
        return True, value, ""
    except Exception:
        return False, value, "Invalid ISO 8601 formatted timestamp."

def _validate_answer(value: Any) -> Tuple[bool, Any, str]:
    """Custom validator for the 'answer' key.
    Args:
        value (Any): The value to validate.
    Returns:
        Tuple[bool, Any, str]: (True, value, "") if valid; otherwise (False, value, error message).
    """
    valid_answers = ["42", "forty-two", "the answer"]
    if isinstance(value, str) and value in valid_answers:
        return True, value, ""
    return False, value, "Invalid answer. Must be one of: " + ", ".join(valid_answers)

class JsonValidator:
    """A flexible JSON validator for LLM responses.
    Attributes:
        schema (Dict[str, SchemaDefinition]): The expected JSON schema.
    """
    def __init__(self, schema: Dict[str, SchemaDefinition]):
        self._validate_schema_format(schema)
        self.schema = schema

    def _validate_schema_format(self, schema: Dict[str, SchemaDefinition], path: str = "") -> None:
        for key, definition in schema.items():
            current_path = f"{path}.{key}" if path else key
            if not isinstance(definition, dict):
                raise ValueError(f"Schema definition for key '{current_path}' must be a dict.")
            if "type" not in definition:
                raise ValueError(f"Missing 'type' in schema definition for key '{current_path}'.")
            type_info = definition["type"]
            if not (isinstance(type_info, dict) or isinstance(type_info, type) or 
                    isinstance(type_info, str) or isinstance(type_info, list)):
                raise ValueError(f"Invalid type for key '{current_path}'. Expected dict, Python type, string, or list, got {type(type_info).__name__}.")
            if isinstance(type_info, list):
                if len(type_info) != 1:
                    raise ValueError(f"List schema for key '{current_path}' must have exactly one element.")
                if isinstance(type_info[0], dict):
                    self._validate_schema_format(type_info[0], path=current_path + "[*]")
            if "validator" in definition:
                validator_func = definition["validator"]
                if not callable(validator_func):
                    raise ValueError(f"Validator for key '{current_path}' must be callable.")
                sig = inspect.signature(validator_func)
                if len(sig.parameters) != 1:
                    raise ValueError(f"Validator for key '{current_path}' must accept exactly one argument.")
                exp_return = Tuple[bool, Any, str]
                if sig.return_annotation is inspect.Signature.empty:
                    raise ValueError(f"Validator for key '{current_path}' must have a return type annotation of Tuple[bool, Any, str].")
                if sig.return_annotation != exp_return:
                    raise ValueError(f"Validator for key '{current_path}' must have a return type of Tuple[bool, Any, str].")
            if "content_description" in definition and not isinstance(definition["content_description"], str):
                raise ValueError(f"Content description for key '{current_path}' must be a string.")
            if isinstance(type_info, dict):
                self._validate_schema_format(type_info, path=current_path)

    def get_schema_string(self, pretty: bool = False) -> str:
        def build_schema(schema: Dict[str, SchemaDefinition]) -> Dict[str, Any]:
            result = {}
            for key, definition in schema.items():
                type_info = definition.get("type")
                if isinstance(type_info, dict):
                    result[key] = build_schema(type_info)
                elif isinstance(type_info, list):
                    elem = type_info[0]
                    if isinstance(elem, dict):
                        child = build_schema(elem)
                    elif isinstance(elem, type):
                        child = f"<{elem.__name__}>"
                    elif isinstance(elem, str):
                        child = f"<{elem}>"
                    else:
                        child = f"<{str(elem)}>"
                    result[key] = {"type": "<list>", "child": child}
                else:
                    if isinstance(type_info, type):
                        result[key] = f"<{type_info.__name__}>"
                    elif isinstance(type_info, str):
                        result[key] = f"<{type_info}>"
                    else:
                        result[key] = f"<{str(type_info)}>"
            return result

        schema_repr = build_schema(self.schema)
        if pretty:
            return json.dumps(schema_repr, indent=2)
        return json.dumps(schema_repr, separators=(",", ":"))

    def get_content_requirements(self) -> Dict[str, Any]:
        def traverse(schema: Dict[str, SchemaDefinition]) -> Dict[str, Any]:
            result = {}
            for key, definition in schema.items():
                type_info = definition.get("type")
                if "content_description" in definition and definition["content_description"]:
                    if isinstance(type_info, type):
                        type_str = f"<{type_info.__name__}>"
                    elif isinstance(type_info, str):
                        type_str = f"<{type_info}>"
                    elif isinstance(type_info, list):
                        type_str = "<list>"
                    else:
                        type_str = f"<{str(type_info)}>"
                    result[key] = {"content_description": definition["content_description"], "value": type_str}
                if isinstance(type_info, dict):
                    nested = traverse(type_info)
                    if nested:
                        result[key] = nested
                if isinstance(type_info, list):
                    if len(type_info) == 1 and isinstance(type_info[0], dict):
                        nested = traverse(type_info[0])
                        result[key] = nested
            return result
        return traverse(self.schema)

    def get_content_requirements_string(self) -> str:
        cr_dict = self.get_content_requirements()
        def format_requirements(d: Dict[str, Any], indent: int = 0) -> str:
            lines = []
            indent_str = "  " * indent
            for key, value in d.items():
                if isinstance(value, dict) and "content_description" in value:
                    line = f'{indent_str}- "{key}": {value["content_description"]}'
                    lines.append(line)
                elif isinstance(value, dict):
                    line = f'{indent_str}- "{key}":'
                    lines.append(line)
                    nested_str = format_requirements(value, indent=indent+1)
                    lines.append(nested_str)
                else:
                    line = f'{indent_str}- "{key}": {value}'
                    lines.append(line)
            return "\n".join(lines)
        return format_requirements(cr_dict)

    def _validate_schema(self, data: Any, schema: Any, path: str = "") -> None:
        if isinstance(schema, dict) and "type" in schema:
            if "validator" in schema and callable(schema["validator"]):
                success, new_value, err_msg = schema["validator"](data)
                if not success:
                    raise ValueError(f"Custom validation failed at {path}: {err_msg}")
                data = new_value
            expected = schema["type"]
            self._validate_schema(data, expected, path)
            return
        if isinstance(schema, dict):
            if not isinstance(data, dict):
                raise ValueError(f"At {path}, expected object/dict but got {type(data).__name__}")
            for key, sub_schema in schema.items():
                current_path = f"{path}.{key}" if path else key
                if key not in data:
                    raise ValueError(f"Missing key '{current_path}'.")
                self._validate_schema(data[key], sub_schema, current_path)
            return
        if isinstance(schema, list):
            if not isinstance(data, list):
                raise ValueError(f"At {path}, expected list but got {type(data).__name__}")
            if len(schema) != 1:
                raise ValueError(f"List schema at {path} must have exactly one element.")
            element_schema = schema[0]
            for idx, elem in enumerate(data):
                self._validate_schema(elem, element_schema, f"{path}[{idx}]")
            return
        if isinstance(schema, type):
            if not isinstance(data, schema):
                raise ValueError(f"At {path}, expected type {schema.__name__} but got {type(data).__name__}")
            return
        if isinstance(schema, str):
            if not isinstance(data, str):
                raise ValueError(f"At {path}, expected string but got {type(data).__name__}")
            return
        raise ValueError(f"At {path}, unknown schema specification: {schema}")

    def validate(self, json_response: str) -> Tuple[bool, Any, str]:
        try:
            data = json.loads(json_response)
        except json.JSONDecodeError as e:
            return False, None, f"Invalid JSON: {e}"
        try:
            self._validate_schema(data, self.schema)
        except ValueError as e:
            return False, data, f"Validation error: {e}"
        return True, data, ""

