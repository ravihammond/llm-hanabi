"""Resolve reproduction-only legacy flat convention verifiers.

The public ``get_verifier`` factory returns unit or legacy H-Group-flat
verifiers and their labels. Canonical HSM configuration is deliberately
rejected because selected-action training owns that distinct runtime contract.
"""

from typing import Union

from conventions.base import BaseConventionVerifier, UnionConventionVerifier
from conventions.unit import UnitConventionVerifier
from conventions.chop import ChopConventionVerifier
from conventions.play import PlayConventionVerifier  # , PlayANDGTPVerifier
from conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)
from conventions.gtp import GTPConventionVerifier
from conventions.prompt import PromptConventionVerifier
from omegaconf import DictConfig

LEGACY_H_GROUP_FLAT = "legacy-h-group-flat"
_CANONICAL_H_GROUP = "h-group"

_H_GROUP_FIELDS = frozenset(
    {
        "HSM_ENABLE_MCVP",
    }
)


def _reject_mixed_fields(config, *, forbidden_fields, route: str) -> None:
    """Reject fields owned by a different semantic configuration family."""

    mixed_fields = sorted(field for field in forbidden_fields if field in config)
    if mixed_fields:
        joined = ", ".join(mixed_fields)
        raise ValueError(
            f"{route} cannot be combined with configuration field(s): {joined}"
        )


def get_convention_str(type, convention) -> str:
    if type == "unit":
        return f"{convention[0]}{convention[1]}{convention[2]}{convention[3]}"
    else:
        raise ValueError(f"Invalid convention type: {type}")


def get_verifier(
    config: DictConfig,
) -> tuple[Union[BaseConventionVerifier, UnionConventionVerifier], list[str]]:
    """Resolve a flat verifier route used by reproduction-only callers.

    Canonical ``h-group`` callers use the selected-action training interface
    directly because the HSM is not a flat verifier and evaluation must not
    acquire an HSM import through this legacy resolver.

    Args:
        config: Convention configuration. ``VERIFIER_TYPE`` may select ``unit``
            or ``legacy-h-group-flat``; each route consumes its configured
            ``CONVENTIONS`` list, while the legacy route rejects canonical HSM
            options.

    Returns:
        A tuple containing the resolved union verifier and its display labels.

    Raises:
        ValueError: If the route is canonical ``h-group`` or unknown, the
            legacy route contains a canonical HSM option, or a configured
            legacy convention is unknown.
        AssertionError: If ``CONVENTIONS`` is not a nonempty list.
    """

    verifier_type = config.get("VERIFIER_TYPE", "unit")
    if verifier_type == _CANONICAL_H_GROUP:
        raise ValueError(
            "h-group has no legacy flat verifier; use selected-action training"
        )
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
    elif verifier_type == LEGACY_H_GROUP_FLAT:
        _reject_mixed_fields(
            config,
            forbidden_fields=_H_GROUP_FIELDS,
            route=LEGACY_H_GROUP_FLAT,
        )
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
