from typing import Union
from conventions.base import BaseConventionVerifier, UnionConventionVerifier
from conventions.unit import UnitConventionVerifier
from omegaconf import DictConfig

def get_verifier(config: DictConfig) -> Union[BaseConventionVerifier, UnionConventionVerifier]:
    verifier_type = config.get("VERIFIER_TYPE", "unit")
    if verifier_type == "unit":
        conventions = config.get("CONVENTIONS", [])
        assert isinstance(conventions, list), "conventions must be a list"
        assert len(conventions) > 0, "conventions must be a non-empty list"
        verifiers = []
        for convention in conventions:
            verifier = UnitConventionVerifier(convention)
            verifiers.append(verifier)
        return UnionConventionVerifier(verifiers)
    else:
        raise ValueError(f"Invalid verifier type: {verifier_type}")