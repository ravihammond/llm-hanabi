# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Present action explanations from the canonical semantic boundary snapshot."""

from __future__ import annotations

from typing import Any

from rl.conventions.h_group import game_topology
from rl.conventions.h_group import rule_hierarchy
from rl.hsm_profiler import snapshot_display

__all__ = ["action_display_order", "action_rows"]

_COLOR_NAMES = ("Red", "Yellow", "Green", "White", "Blue")


def _action_description(
    action_id: int,
    acting_seat: int,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
) -> str:
    """Name a card action or its clue recipient.

    Args:
        action_id: Legal non-NOOP Canonical Action ID.
        acting_seat: Physical seat choosing the action.
        topology: Fixed hand and action geometry.
        names_by_seat: Reader-facing names indexed by physical seat.

    Returns:
        A compact action label with zero-based card slots.
    """
    # Card actions name their current slot; clues also identify another player.
    if action_id < topology.hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * topology.hand_size:
        return f"Play card {action_id - topology.hand_size}"

    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    is_color = action_id < rank_start
    clue_index = action_id - (color_start if is_color else rank_start)
    clue = (
        _COLOR_NAMES[clue_index % 5] if is_color else str(clue_index % 5 + 1)
    )
    recipient = (acting_seat + clue_index // 5 + 1) % topology.num_players
    return f"Clue {clue} to {names_by_seat[recipient]}"


def _facts(
    source: dict, fields: tuple[tuple[str, str], ...]
) -> tuple[dict, ...]:
    """Pair human labels with the snapshot's established Boolean facts.

    Args:
        source: Canonical facts for an action or boundary.
        fields: Human labels and their canonical field names.

    Returns:
        Fact rows for the existing terminal renderer.
    """
    # Presentation copies each verdict without reinterpreting its meaning.
    return tuple(
        {"label": label, "established": source[field]}
        for label, field in fields
    )


def _discard_explanations(action: dict, snapshot: dict) -> tuple[dict, ...]:
    """Describe a discard's target and independent phase checks.

    Args:
        action: Canonical discard facts.
        snapshot: Current semantic boundary facts.

    Returns:
        Target and Checks groups in the established terminal order.
    """
    # Keep target facts distinct from the phase and available-action checks.
    return (
        {
            "heading": "Target",
            "facts": _facts(
                action, (("Known trash", "known_trash"), ("Chop", "chop"))
            ),
        },
        {
            "heading": "Checks",
            "facts": _facts(
                action, (("Trash discard order", "trash_before_chop"),)
            )
            + _facts(
                snapshot,
                (
                    ("Early game", "early_game_active"),
                    ("Actions available", "actions_available"),
                ),
            ),
        },
    )


def _hand_card(snapshot: dict, seat: int, slot: int) -> dict:
    """Find an occupied card using its current physical seat and slot.

    Args:
        snapshot: Canonical snapshot with separately recorded hands.
        seat: Physical seat owning the card.
        slot: Zero-based current hand slot.

    Returns:
        The card at exactly the recorded position.
    """
    # Explicit coordinates prevent an absent focus from indexing the last card.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    return next(card for card in hand["cards"] if card["hand_slot"] == slot)


def _play_explanations(
    action: dict, snapshot: dict, hand_size: int
) -> tuple[dict, ...]:
    """Describe established readiness independently of final play permission.

    Args:
        action: Canonical play facts.
        snapshot: Current observer's semantic snapshot.
        hand_size: Number of card slots used to decode a play action.

    Returns:
        One Meaning group explaining Play, Prompt, Finesse and Good Touch.
    """
    # Read the card's complete ready sets, then render whether each is nonempty.
    card = _hand_card(
        snapshot, snapshot["observer_seat"], action["action_id"] - hand_size
    )
    readiness = tuple(
        {"label": label, "established": bool(card["ready"][meaning])}
        for label, meaning in (
            ("Direct", "play"),
            ("Prompt", "prompt"),
            ("Finesse", "finesse"),
        )
    )
    return (
        {
            "heading": "Meaning",
            "facts": readiness
            + _facts(action, (("Good Touch", "good_touch_playable"),)),
        },
        {
            "heading": "Checks",
            "facts": _facts(action, (("Known playable", "known_playable"),)),
        },
    )


def _focus_facts(action: dict, snapshot: dict) -> tuple[dict, ...]:
    """Label each paired focus alternative without inventing a unique card.

    Args:
        action: Canonical action carrying complete focus references.
        snapshot: Current hands with their physical identity overlays.

    Returns:
        One label per alternative, or an explicit absent-focus label.
    """
    # Resolve each reference separately so card IDs and slots never get mixed.
    facts = []
    for focus in action["focus"]:
        card = _hand_card(snapshot, focus["seat"], focus["hand_slot"])
        facts.append(
            {
                "label": f"Card {focus['hand_slot']} ({card['physical_identity']})"
            }
        )
    return tuple(facts) or ({"label": "None"},)


def _clue_meaning_facts(action):
    """Attach canonical identity sets to the existing positive clue meanings.

    Args:
        action: Canonical clue record with optional sparse identity sets.

    Returns:
        Existing meaning facts with optional transient parenthetical details.
    """
    # Keep immediate and connected Plays distinct inside their shared label.
    identities = action.get("meaning_identities", {})
    immediate = ",".join(identities.get("immediate_play", ()))
    delayed = ",".join(identities.get("delayed_play", ()))
    play = "; ".join(part for part in (
        immediate, f"delayed {delayed}" if delayed else ""
    ) if part)
    facts = []
    for label, name, detail in (
        ("Play", "play", play),
        ("5 Save", "five_save", ",".join(identities.get("five_save", ()))),
        ("2 Save", "two_save", ",".join(identities.get("two_save", ()))),
        ("Critical Save", "critical_save", ",".join(identities.get("critical_save", ()))),
    ):
        fact = {"label": label, "established": action[f"{name}_meaning"]}
        if fact["established"] and detail:
            fact["detail"] = detail
        facts.append(fact)
    return tuple(facts)


def _clue_explanations(
    action: dict, snapshot: dict
) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Describe a clue's focus, connections, meanings and principle checks.

    Args:
        action: Canonical clue facts and named rule results.
        snapshot: Current semantic snapshot supplying physical overlays.

    Returns:
        Explanation groups and their shared connection fact rows.
    """
    # Build connection labels once and reuse them in the existing display fields.
    relationships = _facts(
        action,
        (
            ("Direct", "direct_route"),
            ("Prompt", "prompt_route"),
            ("Finesse", "finesse_route"),
        ),
    )
    checks = (
        {
            "label": "Good Touch",
            "established": action["rules"]["good_touch"]["follows"],
        },
        *_facts(action, (("Good Touch Focus", "focus_good_touch"),)),
        {
            "label": "Save Principle",
            "established": action["rules"]["save_principle"]["follows"],
        },
        *_facts(action, (("Minimum Value", "minimum_value"),)),
    )
    explanations = (
        {"heading": "Focus", "facts": _focus_facts(action, snapshot)},
        {
            "heading": "Meaning",
            "facts": _clue_meaning_facts(action),
        },
        {"heading": "Play via", "facts": relationships},
        {"heading": "Checks", "facts": checks},
    )
    return explanations, relationships


def _action_explanations(
    action: dict, snapshot: dict, topology: game_topology.Topology
) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Choose the appropriate explanation for an ordinary legal action.

    Args:
        action: Canonical action with its exact classified results.
        snapshot: Current semantic snapshot.
        topology: Fixed geometry distinguishing discards, plays and clues.

    Returns:
        Human explanation groups and any clue connection facts.
    """
    # Each action kind uses the same snapshot through its small display adapter.
    if action["action_id"] < topology.hand_size:
        return _discard_explanations(action, snapshot), ()
    if action["action_id"] < 2 * topology.hand_size:
        return _play_explanations(action, snapshot, topology.hand_size), ()
    return _clue_explanations(action, snapshot)


def _action_row(
    action: dict,
    snapshot: dict,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
) -> dict:
    """Adapt one semantic action to the terminal's familiar presentation fields.

    Args:
        action: Canonical legal non-NOOP action row.
        snapshot: Complete semantic boundary snapshot.
        topology: Fixed action geometry for this game.
        names_by_seat: Display names in physical-seat order.

    Returns:
        A transient display row with labels and reduced rule tuples.
    """
    explanations, relationships = _action_explanations(
        action, snapshot, topology
    )
    blocked = action["rules"]["finesse_response"]["violations"]
    # A competing action keeps its factual meaning while showing finesse priority.
    if blocked:
        explanations += (
            {
                "heading": "Blocked",
                "facts": ({"label": "Finesse", "established": True},),
            },
        )
    focus = action["focus"][0] if len(action["focus"]) == 1 else None
    return {
        **action,
        "description": _action_description(
            action["action_id"],
            snapshot["observer_seat"],
            topology,
            names_by_seat,
        ),
        "early_game_active": snapshot["early_game_active"],
        "actions_available": snapshot["actions_available"],
        "finesse_blocked": blocked,
        "rule_follows": tuple(
            action["rules"][rule.name.lower()]["follows"]
            for rule in rule_hierarchy.RuleKind
        ),
        "rule_violations": tuple(
            action["rules"][rule.name.lower()]["violations"]
            for rule in rule_hierarchy.RuleKind
        ),
        "focus_card_id": focus["card_id"] if focus else -1,
        "focus_slot": focus["hand_slot"] if focus else -1,
        "explanations": explanations,
        "relationships": relationships,
    }


def action_display_order(topology: game_topology.Topology) -> tuple[int, ...]:
    """Order card actions first, then colour and rank clues for each recipient.

    Args:
        topology: Fixed player, hand and action counts.

    Returns:
        Non-NOOP action IDs in actor-relative display order, regardless of legality.
    """
    # Start with discards and plays, then keep each recipient's clues together.
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    action_ids = list(range(color_start))
    for recipient in range(topology.num_players - 1):
        action_ids.extend(
            range(
                color_start + 5 * recipient, color_start + 5 * (recipient + 1)
            )
        )
        action_ids.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    return tuple(action_ids)


def action_rows(
    snapshot: dict[str, Any],
    *,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
) -> tuple[dict[str, Any], ...]:
    """Present legal actions from the complete canonical semantic catalogue.

    Args:
        snapshot: Completed semantic values before terminal formatting.
        topology: Fixed player, hand and action counts.
        names_by_seat: Human display names indexed by physical seat.

    Returns:
        Legal non-NOOP rows, with discards, plays and recipient-grouped clues.
    """
    # Keep the complete snapshot untouched while arranging the reader's catalogue.
    by_id = {action["action_id"]: action for action in snapshot["actions"]}
    return tuple(
        _action_row(by_id[action_id], snapshot, topology, names_by_seat)
        for action_id in action_display_order(topology)
        if action_id in by_id and by_id[action_id]["legal"]
    )
