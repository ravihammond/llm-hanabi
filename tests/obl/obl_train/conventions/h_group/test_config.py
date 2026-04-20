"""Contract tests for Milestone 1 H-Group layout configuration."""

from __future__ import annotations

import pytest

from env.hanabi import HanabiEnv
from src.obl.obl_train.conventions.h_group.config import DEFAULT_COLOR_MAP, HanabiGameLayout
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case


@pytest.mark.parametrize(
    ("num_players", "hand_size"),
    [(2, 5), (3, 5), (4, 4), (5, 4)],
)
def test_layout_accepts_supported_player_and_hand_size_matrix(num_players: int, hand_size: int) -> None:
    """Milestone 1 config should encode the supported standard Hanabi topology."""

    layout = HanabiGameLayout(
        num_players=num_players,
        hand_size=hand_size,
        num_colors=5,
        num_ranks=5,
    )

    assert layout.num_players == num_players
    assert layout.hand_size == hand_size


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_players": 1, "hand_size": 5, "num_colors": 5, "num_ranks": 5}, "Expected 2-5 players"),
        ({"num_players": 6, "hand_size": 4, "num_colors": 5, "num_ranks": 5}, "Expected 2-5 players"),
        ({"num_players": 2, "hand_size": 4, "num_colors": 5, "num_ranks": 5}, "Expected hand size 5"),
        ({"num_players": 4, "hand_size": 5, "num_colors": 5, "num_ranks": 5}, "Expected hand size 4"),
        ({"num_players": 2, "hand_size": 5, "num_colors": 0, "num_ranks": 5}, "positive number of colors"),
        ({"num_players": 2, "hand_size": 5, "num_colors": 5, "num_ranks": 0}, "positive number of ranks"),
        (
            {"num_players": 2, "hand_size": 5, "num_colors": 5, "num_ranks": 5, "color_map": ("R", "Y")},
            "Expected color_map to contain 5 labels",
        ),
    ],
)
def test_layout_rejects_invalid_topology_and_label_inputs(kwargs: dict[str, object], match: str) -> None:
    """Milestone 1 config should fail fast on unsupported or malformed layouts."""

    with pytest.raises(ValueError, match=match):
        HanabiGameLayout(**kwargs)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_layout_from_env_matches_real_hanabi_env(num_players: int) -> None:
    """Layout extraction from the real env should preserve the canonical defaults."""

    env = HanabiEnv(num_agents=num_players)
    layout = HanabiGameLayout.from_env(env)

    assert layout.num_players == num_players
    assert layout.hand_size == env.hand_size
    assert layout.num_colors == env.num_colors
    assert layout.num_ranks == env.num_ranks
    assert layout.color_map == tuple(DEFAULT_COLOR_MAP)


@pytest.mark.jax
def test_layout_from_state_matches_from_env_for_standard_env() -> None:
    """State-derived layouts should match env-derived layouts under the default env."""

    case = make_step_case(num_players=5)
    env_layout = HanabiGameLayout.from_env(case.env)
    state_layout = HanabiGameLayout.from_state(case.state)

    assert state_layout == env_layout


@pytest.mark.jax
def test_layout_from_state_allows_explicit_color_map_override() -> None:
    """State-derived layouts should support explicit label overrides when needed."""

    case = make_step_case(num_players=2)
    color_map = ("A", "B", "C", "D", "E")

    layout = HanabiGameLayout.from_state(case.state, color_map=color_map)

    assert layout.color_map == color_map


# ---------------------------------------------------------------------------
# CFG-01 / CFG-02: explicit empty color_map override must fail
# ---------------------------------------------------------------------------


@pytest.mark.jax
def test_layout_from_state_rejects_explicit_empty_color_map_list() -> None:
    """CFG-01: passing color_map=[] must raise, not silently fall back to defaults."""

    case = make_step_case(num_players=2)

    with pytest.raises(ValueError, match="color_map to contain"):
        HanabiGameLayout.from_state(case.state, color_map=[])


@pytest.mark.jax
def test_layout_from_state_rejects_explicit_empty_color_map_tuple() -> None:
    """CFG-02: passing color_map=() must raise, not silently fall back to defaults."""

    case = make_step_case(num_players=2)

    with pytest.raises(ValueError, match="color_map to contain"):
        HanabiGameLayout.from_state(case.state, color_map=())


@pytest.mark.jax
def test_layout_from_state_rejects_short_color_map_override() -> None:
    """Explicit color_map with wrong length must fail even for non-empty sequences."""

    case = make_step_case(num_players=2)

    with pytest.raises(ValueError, match="color_map to contain"):
        HanabiGameLayout.from_state(case.state, color_map=("R", "Y"))


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_layout_num_moves_matches_live_env_across_topology_matrix(num_players: int) -> None:
    """CFG-03: layout.num_moves must equal env.num_moves for all supported player counts."""

    env = HanabiEnv(num_agents=num_players)
    layout = HanabiGameLayout.from_env(env)

    assert layout.num_moves == env.num_moves
