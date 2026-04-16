import json
import inspect
from typing import Any, Dict, Optional, Tuple
from rapidfuzz import process, fuzz

# Schema definition type
SchemaDefinition = Dict[str, Any]


class JsonValidator:
    """A flexible JSON validator for LLM responses.

    Attributes:
        schema (Dict[str, SchemaDefinition]): The expected JSON schema.
    """

    def __init__(self, schema: Dict[str, SchemaDefinition]) -> None:
        """Initializes a JsonValidator instance.

        Validates the given schema's format before saving it.

        Args:
            schema: A dictionary representing the JSON schema, where each key
                maps to a SchemaDefinition.

        Raises:
            ValueError: If the schema is not correctly formatted.
        """
        self._validate_schema(schema)
        self.schema = schema

    def _validate_schema(
        self, schema: Dict[str, SchemaDefinition], path: str = ""
    ) -> None:
        """Recursively validates that the schema has a correct format.

        Ensures that each schema definition is a dict with a valid 'type'
        key, and that optional keys like 'content_instruction', 'validator_callback'
        and 'validate' are of the correct type. Also validates that any custom 
        validator_callback is callable and has the correct signature.

        Args:
            schema: The schema (or sub-schema) to validate.
            path: The current path in the schema used for error messages.

        Raises:
            ValueError: If any schema entry does not conform to the expected format.
        """
        for key, definition in schema.items():
            current_path = f"{path}.{key}" if path else key
            if not isinstance(definition, dict):
                raise ValueError(
                    f"Schema definition for key '{current_path}' must be a dict."
                )
            # Check if "validate" is provided and ensure it's a boolean
            if "validate" in definition and not isinstance(definition["validate"], bool):
                raise ValueError(
                    f"Validate key for '{current_path}' must be a bool."
                )
            if "type" not in definition:
                raise ValueError(
                    f"Missing 'type' in schema definition for key '{current_path}'."
                )
            type_info = definition["type"]
            if not (
                isinstance(type_info, dict)
                or isinstance(type_info, type)
                or isinstance(type_info, str)
                or isinstance(type_info, list)
            ):
                raise ValueError(
                    f"Invalid type for key '{current_path}'. Expected dict, Python type, "
                    f"string, or list, got {type(type_info).__name__}."
                )
            if isinstance(type_info, list):
                if len(type_info) != 1:
                    raise ValueError(
                        f"List schema for key '{current_path}' must have exactly "
                        "one element."
                    )
                if isinstance(type_info[0], dict):
                    self._validate_schema(type_info[0], path=current_path + "[*]")
            if "validator_callback" in definition:
                validator_func = definition["validator_callback"]
                if not callable(validator_func):
                    raise ValueError(
                        f"Validator_callback for key '{current_path}' must be callable."
                    )
                sig = inspect.signature(validator_func)
                params = list(sig.parameters.values())
                if len(params) == 1:
                    pass
                elif len(params) == 2 and params[1].name == "kwargs":
                    pass
                else:
                    raise ValueError(
                        f"Validator_callback for key '{current_path}' must accept exactly "
                        "one argument, or a second parameter named 'kwargs'."
                    )
                exp_return = Tuple[bool, Any, str]
                if sig.return_annotation is inspect.Signature.empty:
                    raise ValueError(
                        f"Validator_callback for key '{current_path}' must have a return type "
                        "annotation of Tuple[bool, Any, str]."
                    )
                if sig.return_annotation != exp_return:
                    raise ValueError(
                        f"Validator_callback for key '{current_path}' must have a return type "
                        "of Tuple[bool, Any, str]."
                    )
            if "content_instruction" in definition and not isinstance(
                definition["content_instruction"], str
            ):
                raise ValueError(
                    f"Content description for key '{current_path}' must be a string."
                )
            if isinstance(type_info, dict):
                self._validate_schema(type_info, path=current_path)

    def get_schema_string(self, pretty: bool = False) -> str:
        """Returns a JSON string representing the schema.

        For simple types, the type is shown in angle brackets. For nested dicts,
        the nested schema is recursively built. For list types, the returned
        dictionary includes a "child" key representing the element type.

        Args:
            pretty: If True, the returned JSON string is pretty-printed.

        Returns:
            A JSON string representing the schema.
        """
        schema_repr = self._build_schema(self.schema)
        if pretty:
            return json.dumps(schema_repr, indent=2)
        return json.dumps(schema_repr, separators=(",", ":"))

    def _build_schema(
        self, schema: Dict[str, SchemaDefinition]
    ) -> Dict[str, Any]:
        """Builds a dictionary representation of the schema.

        Args:
            schema: The JSON schema dictionary.

        Returns:
            A dictionary where each key is mapped to a string or nested dict
            representing the expected type.
        """
        result = {}
        for key, definition in schema.items():
            type_info = definition.get("type")
            if isinstance(type_info, dict):
                result[key] = self._build_schema(type_info)
            elif isinstance(type_info, list):
                elem = type_info[0]
                if isinstance(elem, dict):
                    child = self._build_schema(elem)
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

    def get_content_requirements(self) -> Dict[str, Any]:
        """Recursively builds a dictionary of content requirements.

        For each key with a 'content_instruction', the expected type is added.

        Returns:
            A dictionary mapping keys to their content description and type.
        """
        return self._traverse_content_requirements(self.schema)

    def _traverse_content_requirements(
        self, schema: Dict[str, SchemaDefinition]
    ) -> Dict[str, Any]:
        """Helper to recursively traverse the schema and extract content requirements.

        Args:
            schema: The JSON schema dictionary.

        Returns:
            A dictionary of content requirements.
        """
        result = {}
        for key, definition in schema.items():
            type_info = definition.get("type")
            if "content_instruction" in definition and definition["content_instruction"]:
                if isinstance(type_info, type):
                    type_str = f"<{type_info.__name__}>"
                elif isinstance(type_info, str):
                    type_str = f"<{type_info}>"
                elif isinstance(type_info, list):
                    type_str = "<list>"
                else:
                    type_str = f"<{str(type_info)}>"
                result[key] = {
                    "content_instruction": definition["content_instruction"],
                    "value": type_str,
                }
            if isinstance(type_info, dict):
                nested = self._traverse_content_requirements(type_info)
                if nested:
                    result[key] = nested
            if isinstance(type_info, list) and len(type_info) == 1:
                if isinstance(type_info[0], dict):
                    nested = self._traverse_content_requirements(type_info[0])
                    result[key] = nested
        return result

    def get_content_requirements_string(self) -> str:
        """Returns a formatted string of the content requirements.

        Returns:
            A string with bullet points listing each key and its content
            description.
        """
        cr_dict = self.get_content_requirements()

        def format_requirements(d: Dict[str, Any], indent: int = 0) -> str:
            lines = []
            indent_str = "  " * indent
            for key, value in d.items():
                if isinstance(value, dict) and "content_instruction" in value:
                    line = f'{indent_str}- "{key}": {value["content_instruction"]}'
                    lines.append(line)
                elif isinstance(value, dict):
                    line = f'{indent_str}- "{key}":'
                    lines.append(line)
                    nested = format_requirements(value, indent=indent + 1)
                    lines.append(nested)
                else:
                    line = f'{indent_str}- "{key}": {value}'
                    lines.append(line)
            return "\n".join(lines)

        return format_requirements(cr_dict)

    def validate(self, json_response: str, kwargs: Dict[str, Any]={}) -> Any:
        """Validates a JSON response against the stored schema.

        Decodes the JSON string and recursively verifies that all keys exist and
        that their values match the expected types or pass custom validator_callbacks.
        Extra keys not defined in the schema are ignored.

        Args:
            json_response: The JSON string to validate.

        Returns:
            A tuple (success, data, error_message) where 'success' is True if the
            JSON data is valid; otherwise, False.
        """
        cleaned_response = self._extract_json_content(json_response)
        data = json.loads(cleaned_response)
        self._validate_data(data, self.schema, kwargs=kwargs)
        return data

    def _extract_json_content(self, input_string: str) -> str:
        """Extracts the first JSON object found in the input string.

        Args:
            input_string: The string containing JSON.

        Returns:
            The extracted JSON substring if found; otherwise, raises ValueError.
        """
        start = input_string.find("{")
        if start == -1:
            raise ValueError(
                "Invalid JSON string: could not find '{' in json string."
            )

        count = 0
        for i in range(start, len(input_string)):
            if input_string[i] == "{":
                count += 1
            elif input_string[i] == "}":
                count -= 1
                if count == 0:
                    return input_string[start : i + 1]

        raise ValueError(
            "Invalid JSON string: could not find closing '}' in json string."
        )

    def _validate_data(
        self,
        data: Any,
        schema: Any,
        path: str = "",
        parent: Optional[Any] = None,
        key_in_parent: Optional[Any] = None,
        kwargs: Dict[str, Any] = {},
    ) -> None:
        """Recursively validates the given data against the schema.

        This function dispatches validation based on the type of the schema.
        For primitive types or string descriptions, it validates directly. For
        dictionaries and lists, specialized helper methods are used.

        If a custom validator_callback exists in the schema, it is applied and, upon a
        successful return, further recursion into that subtree is halted.

        Args:
            data: The JSON data (or subcomponent) to validate.
            schema: The schema (or sub-schema) to validate against.
            path: The current path for error messages.
            parent: The parent container holding the data.
            key_in_parent: The key or index in the parent corresponding to data.

        Raises:
            ValueError: If data does not conform to the schema.
        """
        if isinstance(schema, dict) and schema.get("validate") is False:
            return

        if isinstance(schema, type) or isinstance(schema, str):
            self._validate_primitive(data, schema, path)
            return

        if isinstance(schema, dict):
            # If a custom validator_callback exists, apply it and do not recurse further.
            if "type" in schema and "validator_callback" in schema and callable(schema["validator_callback"]):
                self._apply_custom_validator_callback(data, schema, path, parent, key_in_parent, kwargs=kwargs)
                return
            # Otherwise, if a "type" key exists, delegate validation using it.
            if "type" in schema:
                expected = schema["type"]
                self._validate_data(
                    data, expected, path, parent, key_in_parent, kwargs=kwargs
                )
                return
            # If no "type" key exists, validate as a dict.
            self._validate_dict(data, schema, path, kwargs=kwargs)
            return

        if isinstance(schema, list):
            self._validate_list(
                data, schema, path, parent, key_in_parent, kwargs=kwargs
            )
            return

        raise ValueError(f"At {path}, unknown schema specification: {schema}")

    def _validate_primitive(self, data: Any, expected: Any, path: str) -> None:
        """Validates that the primitive data matches the expected type.

        Args:
            data: The data to validate.
            expected: The expected primitive type or string identifier.
            path: The current path for error messages.

        Raises:
            ValueError: If data does not match the expected type.
        """
        if isinstance(expected, type):
            if not isinstance(data, expected):
                raise ValueError(
                    f"At {path}, expected type {expected.__name__} but got "
                    f"{type(data).__name__}"
                )
        elif isinstance(expected, str):
            if not isinstance(data, str):
                raise ValueError(
                    f"At {path}, expected string but got {type(data).__name__}"
                )

    def _apply_custom_validator_callback(
        self,
        data: Any,
        schema: Dict[str, Any],
        path: str,
        parent: Optional[Any],
        key_in_parent: Optional[Any],
        kwargs: Dict[str, Any] = {},
    ) -> Any:
        """Applies a custom validator_callback from the schema if available.

        If the validator_callback returns new data, the parent's container is updated.
        Further recursion is halted assuming the custom validator_callback has assured
        the correctness of this subtree.

        Args:
            data: The data to validate.
            schema: The schema containing the custom validator_callback.
            path: The current path for error messages.
            parent: The parent container holding the data.
            key_in_parent: The key or index in the parent corresponding to data.

        Returns:
            The new data returned by the custom validator_callback, or the original data.

        Raises:
            ValueError: If the custom validator_callback fails.
        """
        validator_callback = schema["validator_callback"]
        params = list(inspect.signature(validator_callback).parameters.values())
        if len(params) == 1:
            success, new_data, err_msg = validator_callback(data)
        else:
            success, new_data, err_msg = validator_callback(data, kwargs)
        if not success:
            raise ValueError(f"Custom validation failed at {path}: {err_msg}")
        if parent is not None and key_in_parent is not None:
            parent[key_in_parent] = new_data
        else:
            if isinstance(data, dict) and isinstance(new_data, dict):
                data.clear()
                data.update(new_data)
            else:
                data = new_data
        return new_data

    def _validate_dict(
        self,
        data: Any,
        schema: Dict[str, Any],
        path: str,
        kwargs: Dict[str, Any] = {},
    ) -> None:
        """Recursively validates that a dictionary data matches the schema.

        Args:
            data: The dictionary to validate.
            schema: The schema dict mapping keys to sub-schemas.
            path: The current path for error messages.

        Raises:
            ValueError: If data is not a dict or validation fails.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"At {path}, expected object/dict but got {type(data).__name__}"
            )
        self._correct_keys(data, schema, path)
        for key, sub_schema in schema.items():
            current_path = f"{path}.{key}" if path else key
            if key not in data:
                raise ValueError(f"Missing key '{current_path}'.")
            self._validate_data(
                data[key], sub_schema, current_path, data, key, kwargs=kwargs
            )

    def _validate_list(
        self,
        data: Any,
        schema: list,
        path: str,
        parent: Optional[Any],
        key_in_parent: Optional[Any],
        kwargs: Dict[str, Any] = {},
    ) -> None:
        """Recursively validates that a list's elements match the schema.

        Args:
            data: The list to validate.
            schema: A list with exactly one element defining the expected schema.
            path: The current path for error messages.
            parent: The parent container holding data.
            key_in_parent: The key/index in the parent corresponding to data.

        Raises:
            ValueError: If data is not a list or validation fails.
        """
        if not isinstance(data, list):
            raise ValueError(
                f"At {path}, expected list but got {type(data).__name__}"
            )
        if len(schema) != 1:
            raise ValueError(
                f"List schema at {path} must have exactly one element."
            )
        element_schema = schema[0]
        for idx, elem in enumerate(data):
            self._validate_data(
                elem,
                element_schema,
                f"{path}[{idx}]",
                data,
                idx,
                kwargs=kwargs
            )

    def _correct_keys(
        self,
        data: Dict[str, Any],
        schema: Dict[str, Any],
        path: str = "",
        key_match_threshold: int = 80,
    ) -> None:
        """Corrects misspelled keys in a dictionary using fuzzy matching.

        For each expected key in the schema, if the key is missing from data,
        the best-matching key is found. If the match meets the threshold, the key
        in data is renamed to the expected key.

        Args:
            data: The dictionary from the JSON response.
            schema: The expected schema dict containing correct keys.
            path: The current JSON path for error messages.
            key_match_threshold: The minimum score required to accept a match.

        Raises:
            ValueError: If no sufficiently close match is found.
        """
        for expected_key in schema.keys():
            if expected_key not in data:
                best_match = process.extractOne(
                    expected_key, list(data.keys()), scorer=fuzz.ratio
                )
                if best_match is None:
                    raise ValueError(
                        f"No key found in response for expected key "
                        f"'{path + expected_key}'."
                    )
                best_key, best_score, _ = best_match
                if best_score < key_match_threshold:
                    raise ValueError(
                        f"No key closely matches expected key '{path + expected_key}'. "
                        f"Best match '{best_key}' with score {best_score}."
                    )
                data[expected_key] = data.pop(best_key)
