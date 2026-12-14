"""Reuse a witnessed current Finesse without introducing another Prompt."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group.test_connection_chain_policy import (
    _build, _card, _empty_facts, _rank_word,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    original_stage, runtime_for,
)


SEED_TWELVE_PREFIX = (15, 7, 7, 17, 39, 40, 10, 24, 5, 25, 4, 7, 7, 7, 23)


def _seed_twelve_boundary():
    """Replay the real history that leaves Bob's R1 ahead of Donald's R2.

    Returns:
        The public profiler runtime at Alice's original turn fifteen.
    """
    # Keep every returned state so reveals, response windows and draws come
    # from the real engine rather than arranged intermediate knowledge.
    runtime = runtime_for(5)
    runtime.reset(12)
    for action in SEED_TWELVE_PREFIX:
        runtime.advance(action)
    assert runtime.state.unresolved.tolist() == [False]
    assert runtime.state.capacity_overflow.tolist() == [False]
    return runtime


@pytest.mark.jax
def test_seed_twelve_reuses_the_existing_red_finesse_in_clue_categories():
    """Keep red connections Direct while Emily retains her blue Prompt."""
    # These expectations describe the known cards and existing obligations in
    # the reported game. All public facts come from the canonical snapshot.
    snapshot = _seed_twelve_boundary().snapshot()
    actions = {row["action_id"]: row for row in snapshot["actions"]}
    expected = (
        (8, 6, 1, 2, [], ["R3"], False, True),
        (30, 6, 1, 2, [], ["R3"], False, True),
        (34, 10, 2, 2, ["Y2", "B2"], ["R2"], False, True),
        (18, 12, 3, 0, ["R1"], ["R2"], False, True),
        (39, 12, 3, 0, [], ["R2"], False, True),
        (45, 16, 4, 0, [], ["R3", "B3"], True, False),
    )
    for action, card, seat, slot, immediate, delayed, prompt, follows in expected:
        row = actions[action]
        assert row["direct_route"] is True, action
        assert row["prompt_route"] is prompt, action
        assert row["finesse_route"] is False, action
        assert row["focus"] == [{"card_id": card, "seat": seat, "hand_slot": slot}]
        meanings = {"delayed_play": delayed}
        if immediate:
            meanings["immediate_play"] = immediate
        assert row["meaning_identities"] == meanings
        assert row["legal"] is True
        assert row["follows"] is follows
        assert row["violations"] is (not follows)
        assert not row.get("unresolved", False)
        assert not row.get("unresolved_evidence", [])


@pytest.mark.jax
def test_selected_three_retains_the_same_two_original_red_suppliers():
    """Store the existing R1 and R2 duties when Alice actually gives Three."""
    # Preview through the canonical snapshot, then let the real selected step
    # retain the connection rather than constructing a synthetic clue record.
    runtime = _seed_twelve_boundary()
    preview = next(row for row in runtime.snapshot()["actions"] if row["action_id"] == 30)
    assert runtime.advance(30) == {
        name: preview[name] for name in ("follows", "violations")}
    assert runtime.state.unresolved.tolist() == [False]
    assert runtime.state.capacity_overflow.tolist() == [False]
    for required, supplier in ((0, 24), (1, 12)):
        assert original_stage(runtime.state, 0, 6, 2, required) == {
            "role": 1, "candidates": (supplier,), "done": False, "fulfilled_by": -1}


@pytest.mark.jax
def test_seed_five_ordinary_play_keeps_the_duplicate_clues_meanings():
    """Keep an ordinary old One separate from an existing Finesse reservation."""
    # Bob's older One is ordinarily playable but has no Finesse duty. The
    # duplicate Red clue violates Good Touch while still carrying its meanings.
    runtime = runtime_for(5)
    runtime.reset(5)
    for action in (28, 6):
        runtime.advance(action)
    for history, action in (((), 23), ((9,), 18)):
        for played in history:
            runtime.advance(played)
        snapshot = runtime.snapshot()
        clue = next(row for row in snapshot["actions"] if row["action_id"] == action)
        assert clue["meaning_identities"] == {
            "immediate_play": ["R1"], "delayed_play": ["R2", "R3"]}
        assert clue["focus"] == [{"card_id": 20, "seat": 1, "hand_slot": 3}]
        assert clue["direct_route"] and clue["finesse_route"]
        assert not clue["prompt_route"]
        assert not clue["follows"] and clue["violations"]
        assert clue["rules"]["focused_clue"] == {"follows": True, "violations": False}
        assert not clue.get("unresolved", False)
        assert not clue.get("unresolved_evidence", [])


def _existing_finesse(case):
    """Describe a broad old Two duty without granting ordinary play readiness.

    Args:
        case: One independent source, duty or response-condition control.

    Returns:
        Explicit inputs to the shared production connection builder.
    """
    # The board already has R1. Only the named R2 duty can justify reusing
    # this source; its full rank-two support and empty readiness stay intact.
    values = _empty_facts(3)
    supplier = 0 if case == "hidden" else 4
    _card(values, supplier, 1, _rank_word(2), protected=True, prior_role=2)
    values["good"][supplier] = 0
    if case in ("absent", "prompt"):
        values["roles"][supplier] = 0
        if case == "prompt":
            values["roles"][supplier, 1] = 2
    if case == "deferred":
        values["conditions"][supplier] = True
    if case == "wrong":
        for field in ("sources", "conditioned_sources", "visible"):
            values[field][supplier] = 1 << 6
    return values


@pytest.mark.jax
@pytest.mark.parametrize("case, role", (
    ("current", 1), ("absent", 2), ("prompt", 2), ("deferred", 2),
    ("wrong", None), ("hidden", None),
))
def test_existing_finesse_reuse_requires_an_independent_current_duty(case, role):
    """Keep new Prompts and unsupported hidden cards outside old Play reuse.

    Args:
        case: Original source evidence or duty removed from the positive case.
        role: Expected supplier role, or None when no connection is recognized.
    """
    # Preserve the entire input packet to check that connection reuse does
    # not rewrite broad identity support or grant a ready response.
    values = _existing_finesse(case)
    before = {name: np.copy(value) for name, value in values.items()}
    result = _build(values)
    expected = 0 if role is None else 4
    assert int(result.recognized_masks[0, 0]) == expected
    assert int(result.play_masks[0, 0]) == expected
    if role is not None:
        assert result.routes.stage_roles[0, 0, 0].tolist() == [role, 0, 0, 0]
        assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [4, -1, -1, -1, -1]
    else:
        assert not bool(result.routes.alive.any())
    for name, value in before.items():
        np.testing.assert_array_equal(values[name], value)
    assert not values["ready"].any()


@pytest.mark.jax
def test_future_partial_finesse_still_needs_a_prompt():
    """Keep an old R3 possibility unestablished while R2 is still unplayed."""
    # The first stage is already an ordinary R2 Play. Its future completion
    # must not promote the partial R3 Finesse into an established second stage.
    values = _empty_facts(4)
    _card(values, 4, 1, 2, protected=True, prior_role=0)
    _card(values, 8, 2, _rank_word(3), protected=True, prior_role=2)
    values["good"][8] = 0
    result = _build(values)
    assert int(result.recognized_masks[0, 0]) == 8
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 2, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, :2].tolist() == [
        [4, -1, -1, -1, -1], [8, -1, -1, -1, -1]]


@pytest.mark.jax
@pytest.mark.parametrize("source, retouch, expected", (
    ("finesse", False, 4), ("finesse", True, 6),
    ("play", False, 6), ("prompt", False, 4),
    ("play", True, 6), ("prompt", True, 6), ("missing", False, 2),
))
def test_recipient_identity_reservation_tracks_the_original_duty(source, retouch, expected):
    """Keep reused Finesse reservations separate from ordinary Play knowledge.

    Args:
        source: Original Finesse, ordinary Play, Prompt, or absent prerequisite.
        retouch: Whether the original focus already has protected meanings.
        expected: Independently expected surviving Red focus identity word.
    """
    # A real Red clue touches both the older R2 and the new R2/R3 focus.
    # Only a Prompt or a reused Finesse reserves against the lower reading;
    # retouch and ordinary Play knowledge keep their independent alternatives.
    values = _empty_facts(3)
    values["kind"] = np.int32(0)
    values["domain"] = np.uint32(6)
    values["support"][16] = values["conditioned"][16] = 6
    values["restriction"][16:] = 31
    values["gotten"][16] = retouch
    if source != "missing":
        role = {"play": 0, "finesse": 2, "prompt": None}[source]
        _card(values, 17, 1, 2 if source == "play" else _rank_word(2),
              protected=True, prior_role=role)
        values["conditioned"][17] = 2
        values["touched"][17] = True
    result = _build(values)
    assert int(result.play_masks[0, 0]) == expected
    assert int(result.recognized_masks[0, 0]) == expected
    if source != "missing":
        lane = int(np.flatnonzero(np.asarray(result.routes.identities[0, 0]) == 2)[0])
        assert result.routes.candidate_ids[0, 0, lane, 0].tolist() == [17, -1, -1, -1, -1]
        assert int(result.routes.stage_roles[0, 0, lane, 0]) == (2 if source == "prompt" else 1)
