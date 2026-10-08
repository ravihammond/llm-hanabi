# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve active actor focus alternatives at the HSM evidence boundary."""


import pytest

from rl.conventions.h_group import profiler_evidence
from tests.src.rl.conventions.h_group.focus_test_support import _completed_focus_work


@pytest.mark.jax
def test_profile_evidence_preserves_only_active_actor_focus_alternatives() -> (
    None
):
    """Keep both actor focus choices without foreign or inactive card IDs."""
    # Project the completed calculation through the same seam as the profiler.
    work = _completed_focus_work()
    evidence = profiler_evidence.profile_evidence(
        work, work.discard.known_trash_by_card
    )

    # Neither choosing the largest ID nor combining foreign views is correct.
    assert evidence.focus_card_ids.tolist() == [[[9, 2, -1, -1]]]
