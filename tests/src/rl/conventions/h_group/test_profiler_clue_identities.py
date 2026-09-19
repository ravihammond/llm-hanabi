# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Exclude foreign and inactive views from HSM clue identity evidence."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import profiler_evidence
from tests.src.rl.conventions.h_group import focus_test_support as test_profiler_focus


@pytest.mark.jax
@pytest.mark.parametrize("has_actor", [True, False], ids=["actor", "no-actor"])
def test_identity_evidence_excludes_foreign_and_inactive_variants(has_actor):
    """Reduce accepted sets using only active interpretations of the actor.

    Args:
        has_actor: Whether the two actor interpretations remain active.
    """
    # Supply distinct accepted identities at the completed-analysis seam. The
    # third row belongs to another observer and the fourth is inactive.
    work = test_profiler_focus._completed_focus_work()
    analysis = work.variants.analysis
    fields = (
        (analysis, "direct_play_lanes", [0, 5, 10, 15]),
        (analysis, "connection_lanes", [1, 6, 11, 16]),
        (analysis.save, "five_save", [4, 9, 14, 19]),
        (analysis.save, "two_save", [1, 6, 11, 16]),
        (analysis.save, "critical_save", [2, 7, 12, 17]),
    )
    for owner, name, identities in fields:
        setattr(owner, name, jax.nn.one_hot(jnp.asarray(identities), 25, dtype=bool))
    active = jnp.asarray([has_actor, has_actor, True, False])
    work.variants.pre.active = active
    work.views.variant_active = active[None]

    # Every class uses the same actor filter, including the empty-actor case.
    evidence = profiler_evidence.profile_evidence(work)
    expected = [33, 66, 528, 66, 132] if has_actor else [0] * 5
    assert [int(mask[0, 0]) for mask in evidence.meaning_identities] == expected
    for name in (
        "play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning"
    ):
        assert getattr(evidence, name).tolist() == [[has_actor]]
