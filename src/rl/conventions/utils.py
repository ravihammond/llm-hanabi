"""Resolve reproduction-only legacy flat convention verifiers.

The public ``get_verifier`` factory returns unit or legacy H-Group-flat
verifiers and their labels. Canonical HSM configuration is deliberately
rejected because selected-action training owns that distinct runtime contract.
"""

from typing import Union

from rl.conventions.base import BaseConventionVerifier, UnionConventionVerifier
from rl.conventions.unit import UnitConventionVerifier
from rl.conventions.chop import ChopConventionVerifier
from rl.conventions.play import PlayConventionVerifier  # , PlayANDGTPVerifier
from rl.conventions.save import (
    CriticalSaveConventionVerifier,
    FiveSaveConventionVerifier,
    TwoSaveConventionVerifier,
)
from rl.conventions.gtp import GTPConventionVerifier
from rl.conventions.prompt import PromptConventionVerifier
from omegaconf import DictConfig

LEGACY_H_GROUP_FLAT = "legacy-h-group-flat"
_CANONICAL_H_GROUP = "h-group"


def get_convention_str(type, convention) -> str:
    """Format the existing label for one unit convention.

    Args:
        type: Configured convention family.
        convention: Ordered clue type, clue slot, action type, and action slot.

    Returns:
        Compact four-field unit-convention label.
    """
    # Preserve the compact label and reject families without this encoding.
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
            ``CONVENTIONS`` list.

    Returns:
        A tuple containing the resolved union verifier and its display labels.

    Raises:
        ValueError: If the route is canonical ``h-group`` or unknown, or a
            configured legacy convention is unknown.
        AssertionError: If ``CONVENTIONS`` is not a nonempty list.
    """

    # Keep canonical HSM callers outside the legacy flat-verifier factory.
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
        conventions = config.get("CONVENTIONS", [])
        assert isinstance(conventions, list), "conventions must be a list"
        assert len(conventions) > 0, "conventions must be a non-empty list"
        verifiers = []
        convention_strs = []
        for convention in conventions:
            verifier, label = _legacy_verifier(convention)
            verifiers.append(verifier)
            convention_strs.append(label)
        return UnionConventionVerifier(verifiers), convention_strs
    else:
        raise ValueError(f"Invalid verifier type: {verifier_type}")


def _legacy_verifier(convention):
    """Construct one existing flat verifier and its established display label.

    Args:
        convention: Legacy convention name from the ordered configuration list.

    Returns:
        Verifier instance and its unchanged display label.
    """
    # Keep the supported names and invalid-name diagnostic in one place.
    if convention == "chop":
        return ChopConventionVerifier(), "Chop"
    elif convention == "play":
        return PlayConventionVerifier(), "Play"
    elif convention == "critical_save":
        return CriticalSaveConventionVerifier(), "CriticalSave"
    elif convention == "5save":
        return FiveSaveConventionVerifier(), "5Save"
    elif convention == "2save":
        return TwoSaveConventionVerifier(), "2Save"
    elif convention == "gtp":
        return GTPConventionVerifier(), "GTP"
    elif convention == "prompt":
        return PromptConventionVerifier(), "Prompt"
    else:
        raise ValueError(f"Invalid convention: {convention}")
