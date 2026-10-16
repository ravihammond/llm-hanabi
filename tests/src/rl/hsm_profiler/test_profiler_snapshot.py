"""Verify canonical semantic facts independently of profiler presentation."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler.profiler_test_support import (
    boundary_config,
)


@pytest.fixture(scope="module")
def opening_runtime() -> BoundaryRuntime:
    """Share one unchanged opening runtime across read-only snapshot checks.

    Returns:
        A two-player seed-zero game with reusable compiled operations.
    """
    # Every test only inspects, so one runtime preserves both isolation and reuse.
    return BoundaryRuntime(boundary_config(num_players=2))


@pytest.mark.jax
def test_formatting_cannot_change_canonical_boundary(opening_runtime) -> None:
    """Keep reviewed semantic values unchanged when presentation is replaced.

    Args:
        opening_runtime: Shared unchanged seeded decision boundary.
    """
    # Inspect one real seeded boundary through the production runtime.
    runtime = opening_runtime
    report = runtime.inspect()
    semantic = report_lib.structured_boundary(report)["result"]["snapshot"]
    expected = json.dumps(semantic, sort_keys=True)

    # Alter only presentation and operational values, then publish again.
    restyled = dataclasses.replace(
        report,
        game_state_rows=("A completely different terminal layout",),
        beliefs=(),
        actions=(),
        timings={"rendering": 123.0},
    )
    actual = report_lib.structured_boundary(restyled)["result"]
    assert json.dumps(actual["snapshot"], sort_keys=True) == expected
    assert "beliefs" not in actual
    assert "actions" not in actual
    assert "game_state_rows" not in actual
    assert semantic["boundary"] == 0
    assert semantic["observer_seat"] == runtime.first_seat


@pytest.mark.jax
def test_snapshot_keeps_the_complete_action_catalogue(opening_runtime) -> None:
    """Keep unavailable actions in data while showing only playable choices.

    Args:
        opening_runtime: Shared unchanged seeded decision boundary.
    """
    # Read the same decision boundary through the canonical and human interfaces.
    runtime = opening_runtime
    snapshot = runtime.snapshot()
    actions = snapshot["actions"]
    assert [row["action_id"] for row in actions] == list(range(21))

    # Opening discards and NOOP are illegal, and no rule endorses them.
    for action_id in (0, 1, 2, 3, 4, 20):
        row = actions[action_id]
        assert row["legal"] is False
        assert row["follows"] is False
        assert row["violations"] is False
        assert all(
            not flag
            for rule in row["rules"].values()
            for flag in rule.values()
        )
    displayed = runtime.inspect().actions
    assert {row["action_id"] for row in displayed} == {
        row["action_id"] for row in actions if row["legal"]
    }


@pytest.mark.jax
@pytest.mark.parametrize(
    "num_players,action_count", [(2, 21), (3, 31), (4, 39), (5, 49)]
)
def test_compiled_catalogue_owns_canonical_actions_and_preserves_evidence(
    num_players, action_count,
):
    """Classify every canonical action from the complete authority legality.

    Args:
        num_players: Supported topology with its original hand geometry.
        action_count: Independently specified number of canonical actions.
    """
    # Callers provide the full authority mask, never an arbitrary action query.
    runtime = BoundaryRuntime(boundary_config(num_players=num_players))
    authority = boundary_inspection.batch(runtime.authority)
    _, _, legal = boundary_inspection.acting_legal(
        runtime.environment, runtime.authority
    )
    executable = compilation.compile_catalogue(
        runtime.topology, runtime.state, authority, legal[None]
    )
    actual = executable(runtime.state, authority, legal[None])

    # Training's public evaluator receives the complete explicit query, while
    # inspection alone retains diagnostic fields beside the same verdicts.
    evaluate = jax.jit(runtime.machine.evaluate_actions)
    expected = evaluate(runtime.state, authority, runtime.action_ids, legal[None])
    assert actual.result.follows.shape == (1, action_count)
    assert not bool(jnp.any(actual.result.follows & ~legal[None]))
    assert not bool(jnp.any(actual.result.violations & ~legal[None]))
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual.result)):
        assert jnp.array_equal(left, right)
    assert actual.evidence.rule_follows.shape == (1, action_count, 8)
    assert actual.evidence.rule_violations.shape == (1, action_count, 8)
    assert actual.evidence.focus_card_ids.shape[:2] == (1, action_count)


@pytest.mark.jax
def test_opening_cards_include_every_empty_meaning(opening_runtime) -> None:
    """Preserve the absence of each meaning as an explicit reviewed fact.

    Args:
        opening_runtime: Shared unchanged seeded decision boundary.
    """
    # No clue has been given, so every hand has all meaning keys and empty sets.
    snapshot = opening_runtime.snapshot()
    for hand in snapshot["hands"]:
        for card in hand["cards"]:
            assert card["meanings"] == {
                "good_touch": [],
                "play": [],
                "prompt": [],
                "finesse": [],
                "five_save": [],
                "two_save": [],
                "critical_save": [],
                "trash": [],
                "duplicated": [],
            }
            assert card["note_identities"] == []
            assert card["ready"] == {"play": [], "prompt": [], "finesse": []}
            assert card["conditions"] == []

    # The schema makes the added diagnostic and compact-note facts explicit.
    document = report_lib.structured_boundary(opening_runtime.inspect())
    assert document["schema"] == "hsm-profiler-boundary-v12"


def test_public_board_and_literal_clues_render_from_canonical_data() -> None:
    """Render public facts from the same values that an approval will preserve."""
    from rl.hsm_profiler import snapshot_display

    # A literal clue and uncertain identities must survive the new display path.
    snapshot = {
        "boundary": 4,
        "observer_seat": 0,
        "board": {
            "score": 1,
            "clue_tokens": 6,
            "life_tokens": 3,
            "deck_remaining": 39,
            "fireworks": {"R": 1, "Y": 0, "G": 0, "W": 0, "B": 0},
            "discards": ["Y2"],
        },
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {
                        "hand_slot": 0,
                        "physical_identity": "R2",
                        "literal_candidates": ["R2", "R3"],
                        "literal_clues": {"colors": ["R"], "ranks": []},
                    }
                ],
            }
        ],
    }
    rows = snapshot_display.game_state_rows(snapshot, ("Alice",), (1,))
    assert rows[:4] == (
        "Turn 4",
        "Board: score 1/25, clues 6/8, lives 3/3, deck 39",
        "Fireworks: R1 Y0 G0 W0 B0",
        "Discards: Y2",
    )
    assert rows[-2:] == (
        "Alice — Player 1 seat 0 <- current player",
        "  0 R2 || RX|R23",
    )


@pytest.mark.jax
def test_snapshot_matches_narrow_classifier_without_advancing(
    opening_runtime,
) -> None:
    """Keep profiler classifications identical to the training-facing result.

    Args:
        opening_runtime: Shared unchanged seeded decision boundary.
    """
    import jax
    import numpy as np

    from rl.hsm_profiler import boundary_inspection

    # Query the public narrow classifier at the same real acting-player boundary.
    runtime = opening_runtime
    before = runtime.state
    _, _, legal = boundary_inspection.acting_legal(
        runtime.environment, runtime.authority
    )
    narrow = runtime.machine.evaluate_actions(
        before,
        boundary_inspection.batch(runtime.authority),
        runtime.action_ids,
        legal[None],
    )
    snapshot = runtime.snapshot()
    assert [row["follows"] for row in snapshot["actions"]] == narrow.follows[
        0
    ].tolist()
    assert [
        row["violations"] for row in snapshot["actions"]
    ] == narrow.violations[0].tolist()

    # A read-only inspection cannot change any convention state leaf or history.
    assert runtime.played_actions == ()
    assert all(
        np.array_equal(left, right)
        for left, right in zip(
            jax.tree.leaves(before), jax.tree.leaves(runtime.state)
        )
    )


@pytest.mark.jax
def test_snapshot_retains_explicit_semantic_explanations(opening_runtime):
    """Preserve absent obligations and card statuses alongside action reasons.

    Args:
        opening_runtime: Shared unchanged seeded decision boundary.
    """
    # The opening has no clues or obligations, so their absence is explicit.
    snapshot = opening_runtime.snapshot()
    assert snapshot["required_finesse_cards"] == []
    assert snapshot["prioritized_finesse_card_id"] is None
    for hand in snapshot["hands"]:
        for card in hand["cards"]:
            assert card["literal_clued"] is False

    # Every action retains independent semantic checks, including false ones.
    for action in snapshot["actions"]:
        for field in (
            "known_playable",
            "focus_good_touch",
            "focus_bad_touch",
            "necessary_save_exception",
        ):
            assert type(action[field]) is bool
        assert isinstance(action["focus_bad_touch_cards"], list)
        assert isinstance(action["side_bad_touch_cards"], list)
