"""Resolve configured convention implementations for training workflows."""

from dataclasses import dataclass
from typing import Any, Union

from obl.obl_train.conventions.h_group import HGroupRuntime
from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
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
CANONICAL_H_GROUP = "h-group"

_H_GROUP_FIELDS = frozenset(
    {
        "HSM_SEMANTIC_PROFILE",
        "HSM_ENABLE_MCVP",
    }
)
_REMOVED_H_GROUP_FIELDS = frozenset({"HSM_SEMANTIC_PROFILE"})
_LEGACY_H_GROUP_FIELDS = frozenset(
    {
        "CONVENTIONS",
        "R_MIX",
        "CONV_PI_INJECTION",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_ACTION_LOSS_MASKS",
        "ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
        "CONVENTION_OPPORTUNITY",
        "CONVENTION_NOT_FOLLOWED",
        "RESOLVED_CONVENTION_CLASSIFIER",
    }
)


@dataclass(frozen=True)
class FlatVerifierRuntime:
    """Resolved runtime for unit or legacy flat convention verification."""

    verifier: Union[BaseConventionVerifier, UnionConventionVerifier]
    labels: tuple[str, ...]


def h_group_config(config: Any) -> dict[str, Any]:
    """Project the canonical route and its static MCVP option."""

    if config.get("VERIFIER_TYPE") != CANONICAL_H_GROUP:
        raise ValueError("canonical HSM projection requires VERIFIER_TYPE h-group")
    return {
        "VERIFIER_TYPE": CANONICAL_H_GROUP,
        "HSM_ENABLE_MCVP": config.get("HSM_ENABLE_MCVP", False),
    }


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

    Canonical ``h-group`` callers must consume :func:`get_convention_runtime`
    because the canonical HSM is not a flat verifier and cannot be passed to
    legacy reward or action-masking interfaces.
    """

    runtime = get_convention_runtime(config)
    if isinstance(runtime, HGroupRuntime):
        raise ValueError(
            "h-group uses the canonical HSM runtime, not a flat verifier"
        )
    return runtime.verifier, list(runtime.labels)


def get_convention_runtime(
    config: Any,
) -> FlatVerifierRuntime | HGroupRuntime:
    """Resolve exactly one legacy verifier or canonical HSM runtime."""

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
        return FlatVerifierRuntime(
            verifier=UnionConventionVerifier(verifiers),
            labels=tuple(convention_strs),
        )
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
        return FlatVerifierRuntime(
            verifier=UnionConventionVerifier(verifiers),
            labels=tuple(convention_strs),
        )
    elif verifier_type == CANONICAL_H_GROUP:
        _reject_mixed_fields(
            config,
            forbidden_fields=_REMOVED_H_GROUP_FIELDS,
            route=CANONICAL_H_GROUP,
        )
        _reject_mixed_fields(
            config,
            forbidden_fields=_LEGACY_H_GROUP_FIELDS,
            route=CANONICAL_H_GROUP,
        )
        semantic_profile = semantic_profile_from_config(config)
        return HGroupRuntime(
            _implementation=ArchiveReplaySpine(
                selected_action_num_players=int(
                    config.get("ENV_KWARGS", {}).get("num_agents", 2)
                ),
                semantic_profile=semantic_profile,
            ),
        )
    else:
        raise ValueError(f"Invalid verifier type: {verifier_type}")
