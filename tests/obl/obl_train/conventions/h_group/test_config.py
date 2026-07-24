"""Semantic-profile configuration tests for the canonical HSM contract."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.config import (
    LEVEL1_MCVP_PROFILE_ID,
    LEVEL1_PROFILE_ID,
    SemanticProfile,
    semantic_profile_from_config,
)


def test_level1_profile_defaults_to_mcvp_disabled() -> None:
    """Level-1 meaning and its default-off MCVP option have a stable identity."""

    profile = semantic_profile_from_config({})

    assert int(profile.profile_id) == LEVEL1_PROFILE_ID
    assert not bool(profile.mcvp_enabled)


def test_mcvp_enabled_profile_has_an_independent_stable_identity() -> None:
    """Enabling MCVP must change semantic identity without selecting consumers."""

    profile = semantic_profile_from_config(
        {
            "HSM_SEMANTIC_PROFILE": "level-1",
            "HSM_ENABLE_MCVP": True,
            "REWARD_SHAPING_MODE": "none",
        }
    )

    assert int(profile.profile_id) == LEVEL1_MCVP_PROFILE_ID
    assert bool(profile.mcvp_enabled)
    assert len(jax.tree_util.tree_leaves(profile)) == 1


def test_profile_identity_is_derived_from_the_mcvp_option() -> None:
    """A public profile cannot pair MCVP with a contradictory identity."""

    profile = SemanticProfile(mcvp_enabled=jnp.asarray(True))

    assert int(profile.profile_id) == LEVEL1_MCVP_PROFILE_ID
    assert int(profile.replace(mcvp_enabled=jnp.asarray(False)).profile_id) == (
        LEVEL1_PROFILE_ID
    )


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"HSM_SEMANTIC_PROFILE": "level-2"}, "HSM_SEMANTIC_PROFILE"),
        ({"HSM_ENABLE_MCVP": "true"}, "HSM_ENABLE_MCVP"),
    ],
)
def test_profile_configuration_rejects_ambiguous_values(
    config: dict[str, object], match: str
) -> None:
    """Profile parsing must not guess at unsupported names or boolean strings."""

    with pytest.raises(ValueError, match=match):
        semantic_profile_from_config(config)
