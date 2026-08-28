"""Static semantic-option configuration tests for the canonical HSM."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group.config import mcvp_enabled_from_config


def test_mcvp_defaults_off() -> None:
    """MCVP is the sole semantic option and remains disabled by default."""

    assert mcvp_enabled_from_config({}) is False


def test_mcvp_is_a_static_boolean_option() -> None:
    """The host configuration seam returns a plain compile-time Boolean."""

    assert mcvp_enabled_from_config({"HSM_ENABLE_MCVP": True}) is True


def test_mcvp_rejects_ambiguous_values() -> None:
    """The host seam must not guess at string representations of Booleans."""

    with pytest.raises(ValueError, match="HSM_ENABLE_MCVP"):
        mcvp_enabled_from_config({"HSM_ENABLE_MCVP": "true"})
