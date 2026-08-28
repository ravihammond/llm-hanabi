"""Offline Preset Game authoring behavior."""

import json
from types import SimpleNamespace

from scripts.preset_game_corpus_authoring import (
    build_trusted_action_sequences,
    canonical_asset_bytes,
    publish_asset_bytes,
)

from willflame_interface.bridge import (
    ACTION_COLOUR,
    ACTION_DISCARD,
    ACTION_PLAY,
    ACTION_RANK,
    HandOrderTracker,
    bot_action_to_jax,
    pairs_to_bot_deck,
)


def test_five_player_actions_use_compacted_hands_and_relative_clue_targets() -> None:
    """Real bot actions map to the five-player canonical action geometry."""

    tracker = HandOrderTracker(num_players=5, hand_size=4)
    play = {"type": ACTION_PLAY, "target": 2, "value": 0}
    assert bot_action_to_jax(play, actor=0, tracker=tracker) == 6
    tracker.apply_bot_action(actor=0, action=play)
    assert tracker.hands[0] == [0, 1, 3, 20]

    discard = {"type": ACTION_DISCARD, "target": 20, "value": 0}
    assert bot_action_to_jax(discard, actor=0, tracker=tracker) == 3
    assert bot_action_to_jax(
        {"type": ACTION_COLOUR, "target": 0, "value": 3},
        actor=2,
        num_players=5,
        hand_size=4,
    ) == 21
    assert bot_action_to_jax(
        {"type": ACTION_RANK, "target": 2, "value": 5},
        actor=3,
        num_players=5,
        hand_size=4,
    ) == 47


def test_native_self_play_uses_supplied_five_player_layout() -> None:
    """Offline native self-play consumes the resolved deck and physical seats."""

    from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
    from willflame_interface.native_self_play import run_native_self_play

    layout = resolve_seeded_initial_layout(0, num_players=5)
    players = [f"Roster Player {roster_index}" for roster_index in layout.seat_order]
    result = run_native_self_play(
        deck=pairs_to_bot_deck(layout.deck_order),
        players=players,
        convention="HGroup",
        level=1,
        variant="No Variant",
    )

    assert result["players"] == players
    assert result["deck"] == pairs_to_bot_deck(layout.deck_order)
    assert result["configuration"] == {
        "variant": "No Variant",
        "convention": "HGroup",
        "level": 1,
    }
    assert result["actions"][-1]["type"] == 4
    assert sum(action["type"] == 4 for action in result["actions"]) == 1


def test_game_seed_zero_generates_one_terminal_dual_authority_candidate() -> None:
    """One public seed yields a natural, terminal, authority-valid candidate."""

    from scripts.preset_game_corpus_authoring import generate_game_candidate

    candidate = generate_game_candidate(0)

    assert candidate.artifact_kind == "temporary_generation_candidate"
    assert candidate.game_seed == 0
    assert candidate.seat_order == (2, 3, 1, 0, 4)
    assert candidate.roster_players_by_seat == (
        "Roster Player 2",
        "Roster Player 3",
        "Roster Player 1",
        "Roster Player 0",
        "Roster Player 4",
    )
    assert len(candidate.deck_order) == 50
    assert 0 < len(candidate.canonical_action_ids) <= 72
    assert all(0 <= action_id <= 47 for action_id in candidate.canonical_action_ids)

    terminal = candidate.terminal_facts
    assert terminal.authority_turn_count == len(candidate.canonical_action_ids)
    assert terminal.canonical_transition_count == len(candidate.canonical_action_ids)
    assert terminal.authority_terminal
    assert terminal.archive_terminal
    assert terminal.physical_fireworks_score == sum(terminal.firework_heights)
    assert terminal.physical_fireworks_score == candidate.native_score
    assert terminal.raw_jaxmarl_score == 23
    assert terminal.physical_fireworks_score == 23
    assert sum(
        (
            terminal.life_exhausted,
            terminal.fireworks_complete,
            terminal.deck_exhausted,
        )
    ) >= 1


def test_offline_authoring_publishes_ordered_sequences_atomically(tmp_path) -> None:
    """Reviewed generation output replaces the trusted asset in one operation."""

    candidates = [
        SimpleNamespace(game_seed=index, canonical_action_ids=(index, index + 1))
        for index in range(10)
    ]
    document = build_trusted_action_sequences(candidates)
    payload = canonical_asset_bytes(document)
    destination = tmp_path / "preset_game_corpus_v1.json"
    destination.write_bytes(b"previous asset\n")

    publish_asset_bytes(payload, destination)

    assert document == [[index, index + 1] for index in range(10)]
    assert json.loads(destination.read_bytes()) == document
    assert destination.read_bytes() == payload
