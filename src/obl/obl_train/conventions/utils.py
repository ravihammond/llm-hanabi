from typing import Union
from conventions.base import BaseConventionVerifier, UnionConventionVerifier
from conventions.unit import UnitConventionVerifier
from conventions.chop import ChopConventionVerifier
from conventions.play import PlayConventionVerifier# , PlayANDGTPVerifier
from conventions.save import CriticalSaveConventionVerifier, FiveSaveConventionVerifier, TwoSaveConventionVerifier
from conventions.gtp import GTPConventionVerifier
from conventions.prompt import PromptConventionVerifier
from omegaconf import DictConfig

def get_convention_str(type, convention) -> str:
    if type == "unit":
        return f"{convention[0]}{convention[1]}{convention[2]}{convention[3]}"
    else:
        raise ValueError(f"Invalid convention type: {type}")

def get_verifier(config: DictConfig) -> Union[BaseConventionVerifier, UnionConventionVerifier]:
    verifier_type = config.get("VERIFIER_TYPE", "unit")
    if verifier_type == "unit":
        conventions = config.get("CONVENTIONS", [])
        assert isinstance(conventions, list), "conventions must be a list"
        assert len(conventions) > 0, "conventions must be a non-empty list"
        verifiers = []
        convention_strs = []
        for convention in conventions:
            verifier = UnitConventionVerifier(convention)
            verifiers.append(verifier)
            convention_strs.append(get_convention_str(verifier_type, convention))
        return UnionConventionVerifier(verifiers), convention_strs
    elif "h-group" in verifier_type:
        conventions = config.get("CONVENTIONS", [])
        assert isinstance(conventions, list), "conventions must be a list"
        assert len(conventions) > 0, "conventions must be a non-empty list"
        verifiers = []
        convention_strs = []
        for convention in conventions:
            if convention == "chop":
                verifier = ChopConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("Chop")
            elif convention == "play":
                verifier = PlayConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("Play")
            # elif convention == "play_gtp":
            #     verifier = PlayANDGTPVerifier()
            #     verifiers.append(verifier)
            #     convention_strs.append("PlayGTP")
            elif convention == "critical_save":
                verifier = CriticalSaveConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("CriticalSave")
            elif convention == "5save":
                verifier = FiveSaveConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("5Save")
            elif convention == "2save":
                verifier = TwoSaveConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("2Save")
            elif convention == "gtp":
                verifier = GTPConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("GTP")
            elif convention == "prompt":
                verifier = PromptConventionVerifier()
                verifiers.append(verifier)
                convention_strs.append("Prompt")
            else:
                raise ValueError(f"Invalid convention: {convention}")

        return UnionConventionVerifier(verifiers), convention_strs
    else:
        raise ValueError(f"Invalid verifier type: {verifier_type}")