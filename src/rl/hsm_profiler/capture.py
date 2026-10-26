"""Capture seeded game prefixes through the shared semantic runtime."""

from collections.abc import Iterator, Sequence

from rl.game.game_layout import extract_deck_order
from rl.hsm_profiler.configuration import (
    ProfilerConfig,
)
from rl.hsm_profiler.runtime import BoundaryRuntime
from rl.hsm_profiler.snapshot import COLORS


def game_identity(runtime: BoundaryRuntime) -> dict:
    """Read the complete seeded layout before any actions are played.

    Args:
        runtime: Freshly reset single-game runtime.

    Returns:
        Game Seed, player count, complete Deck Order, and Seat Order.

    Raises:
        ValueError: The runtime has already advanced past its initial deal.
    """
    # Rebuild the dealt prefix from initial hands without changing the authority.
    if runtime.played_actions:
        raise ValueError("game identity requires a freshly reset runtime")
    deck = extract_deck_order(
        runtime.authority,
        num_players=runtime.topology.num_players,
        hand_size=runtime.topology.hand_size,
    )
    return {
        "num_players": runtime.topology.num_players,
        "game_seed": runtime.config.seed + runtime.config.game_index,
        "deck_order": [f"{COLORS[color]}{rank + 1}" for color, rank in deck],
        "seat_order": [int(seat) for seat in runtime.authority.seat_order],
    }


def replay_boundaries(
    runtime: BoundaryRuntime,
    action_ids: Sequence[int],
) -> Iterator[tuple[dict, dict | None]]:
    """Visit every decision boundary and retain the preceding selected result.

    Args:
        runtime: Freshly reset shared runtime, with compiled calls reusable.
        action_ids: Exact ordered Canonical Action IDs to complete.

    Yields:
        The canonical snapshot and preceding selected Follow/Violation result.

    Raises:
        ValueError: The runtime is not fresh, an action is illegal, or the
            prefix ends after game-over.
        RuntimeError: A convention calculation cannot complete.
    """
    # Yield as we go so verification keeps earlier diagnostics if replay fails.
    if runtime.played_actions:
        raise ValueError("prefix replay requires a freshly reset runtime")
    selected = None
    for boundary in range(len(action_ids) + 1):
        yield runtime.snapshot(), selected
        if boundary < len(action_ids):
            selected = runtime.advance(action_ids[boundary])


def capture_game(
    config: ProfilerConfig,
    *,
    runtimes: dict[int, BoundaryRuntime] | None = None,
) -> dict:
    """Generate one semantic game document without saving or approving it.

    Args:
        config: Seed, player count, exact action prefix, and reviewed boundary.
        runtimes: Optional command-local compiled runtimes keyed by player count.

    Returns:
        The seeded identity, single action history, and every boundary 0..N.

    Raises:
        ValueError: The requested boundary does not match its action history
            or that history cannot end at a decision boundary.
        RuntimeError: A convention calculation cannot complete.
    """
    # The action history fixes the boundary count; stored layouts never drive reset.
    if config.turn != len(config.preset_actions):
        raise ValueError("--turn must equal the number of --preset-actions")

    # Reuse compiled operations while starting each capture from a fresh game.
    runtime = None if runtimes is None else runtimes.get(config.num_players)
    if runtime is None:
        runtime = BoundaryRuntime(config, measure=False)
        if runtimes is not None:
            runtimes[config.num_players] = runtime
    else:
        runtime.reset(config.seed + config.game_index)

    # Every boundary is regenerated, even when the preceding replay failed.
    return {
        **game_identity(runtime),
        "actions": list(config.preset_actions),
        "boundaries": [
            snapshot
            for snapshot, _ in replay_boundaries(runtime, config.preset_actions)
        ],
    }
