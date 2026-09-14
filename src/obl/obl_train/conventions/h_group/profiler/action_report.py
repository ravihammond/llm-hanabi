# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build profiler action rows from the shared classifier's retained evidence.

Convert legal catalogue actions into host values, descriptions, and explanation
rows. Formatting reads existing facts without classifying actions again.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group import rule_hierarchy

__all__ = ["action_rows"]

_COLOR_NAMES = ("Red", "Yellow", "Green", "White", "Blue")


def _action_description(
    action_id: int,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Describe an action using card slots and player names.

    Decode a discard or play into its hand slot. For a clue, decode the
    color or rank and relative recipient, translate that recipient to a
    physical seat, and look up the player's display name.

    Args:
        action_id: Discard, play, or clue action from the game layout's
            catalogue.
        acting_seat: Seat ID of the player choosing the action.
        topology: Game layout defining hand size and relative clue
            coordinates.
        player_names_by_seat: Display names indexed by physical Seat ID.

    Returns:
        A reader-facing label naming the hand slot or clue and its
        recipient.
    """
    # Card actions name their slot; clue actions also need a recipient.
    if action_id < topology.hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * topology.hand_size:
        return f"Play card {action_id - topology.hand_size}"
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    clue_index = action_id - (
        color_start if action_id < rank_start else rank_start
    )
    relative_target = clue_index // 5
    clue = (
        _COLOR_NAMES[clue_index % 5]
        if action_id < rank_start
        else str(clue_index % 5 + 1)
    )
    target = (acting_seat + relative_target + 1) % topology.num_players
    return f"Clue {clue} to {player_names_by_seat[target]}"


def _status(label: str, established: bool | None) -> dict[str, Any]:
    """Pair a fact label with its optional Boolean status.

    Build a new dictionary containing label and established. The text
    renderer later turns true, false, or None into the appropriate marker;
    this helper keeps the value as given.

    Args:
        label: Human-readable fact name.
        established: True or false for a resolved fact, or None for an
            unspecified status.

    Returns:
        A Python dictionary with label and established keys.
    """
    # Leave unresolved facts intact so the renderer can distinguish them.
    return {"label": label, "established": established}


def _discard_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
) -> tuple[dict[str, Any], ...]:
    """Build the recorded checks for a discard.

    Read whether the target is known Trash or Chop, whether it respects
    Trash Before Chop, and the independent public phase and action availability
    facts from the same classification.

    Args:
        action_id: Canonical discard ID indexing the full action catalogue.
        evidence: Size-one-batch profiler evidence for that catalogue.

    Returns:
        A tuple of Target and Checks rows, each containing heading and facts.
    """
    # Keep the discard's target facts separate from checks on its timing.
    return (
        {
            "heading": "Target",
            "facts": (
                _status(
                    "Known trash", bool(evidence.known_trash[0, action_id])
                ),
                _status("Chop", bool(evidence.chop[0, action_id])),
            ),
        },
        {
            "heading": "Checks",
            "facts": (
                _status(
                    "Trash before chop",
                    bool(evidence.trash_before_chop[0, action_id]),
                ),
                _status(
                    "Early game",
                    bool(evidence.early_game_active[0]),
                ),
                _status(
                    "Actions available",
                    bool(evidence.actions_available[0]),
                ),
            ),
        },
    )


def _play_explanation(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    acting_seat: int,
    hand_size: int,
) -> dict[str, Any]:
    """Build the recorded reasons for a play.

    Convert the action ID to a hand slot and read that card's ready Play,
    Prompt, and Finesse masks. Add the recorded Good Touch play flag and
    return these statuses under the Meaning heading.

    Args:
        action_id: Canonical play ID in [hand_size, 2 * hand_size).
        evidence: Size-one-batch profiler evidence for the complete
            catalogue.
        acting_seat: Physical Seat ID of the actor whose card is played.
        hand_size: Fixed number of hand slots in this game layout.

    Returns:
        A Meaning row with Direct, Prompt, Finesse, and Good Touch status
        facts.
    """
    # Read the card's meaning even when another obligation blocks this play.
    slot = action_id - hand_size
    ready = evidence.ready_masks[0, acting_seat, slot]
    facts = (
        _status("Direct", bool(ready[0])),
        _status("Prompt", bool(ready[1])),
        _status("Finesse", bool(ready[2])),
        _status(
            "Good Touch", bool(evidence.good_touch_playable[0, action_id])
        ),
    )
    return {"heading": "Meaning", "facts": facts}


def _action_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Choose the explanation builder for this action.

    Use the action ID range to choose discard, play, or clue explanations.
    Discards and plays have no clue-connection rows; clues return those rows
    separately as well as including them in their explanation.

    Args:
        action_id: Non-NOOP action ID in the complete catalogue.
        evidence: Size-one-batch evidence from the same catalogue
            evaluation.
        rule_follows: This action's Boolean Follow facts in RuleKind order.
        acting_seat: Physical Seat ID of the actor.
        topology: Hand size and relative clue-recipient layout.
        authority_hands: Physical-hand display rows from _player_rows,
            indexed by seat.

    Returns:
        A tuple (explanations, relationships) of Python row tuples.
        Relationships contain Direct, Prompt, and Finesse clue facts; plays
        and discards return an empty relationships tuple.
    """
    # Reuse the recorded facts through the builder for this action's kind.
    if action_id < topology.hand_size:
        return (
            _discard_explanations(action_id, evidence),
            (),
        )
    if action_id < 2 * topology.hand_size:
        return (
            (
                _play_explanation(
                    action_id, evidence, acting_seat, topology.hand_size
                ),
            ),
            (),
        )
    return _clue_explanations(
        action_id,
        evidence,
        rule_follows,
        acting_seat,
        topology,
        authority_hands,
    )


def _clue_focus(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, str]:
    """Label a clue's focus card in the displayed hand.

    Decode the clue's relative recipient and find that player's physical
    seat. Use the recorded focus slot to look up the actual card label in
    the display data, then combine its slot and label.

    Args:
        action_id: Legal color or rank clue ID with a valid kept focus slot.
        evidence: Size-one-batch evidence containing that action's
            focus_slot.
        acting_seat: Physical Seat ID of the clue giver.
        topology: Fixed game layout used to decode the clue recipient.
        authority_hands: Physical-hand display rows indexed by recipient
            seat and slot.

    Returns:
        A label dictionary naming the focus slot and its physical card
        identity. The overlay is used only for presentation.
    """
    # Locate the clue's recipient before reading its retained focus slot.
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    base = color_start if action_id < rank_start else rank_start
    recipient = (
        acting_seat + (action_id - base) // 5 + 1
    ) % topology.num_players
    focus_slot = int(evidence.focus_slot[0, action_id])
    physical = authority_hands[recipient]["cards"][focus_slot][
        "physical_identity"
    ]
    return {"label": f"Card {focus_slot} ({physical})"}


def _clue_checks(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
) -> tuple[dict[str, Any], ...]:
    """Build the three recorded clue-check statuses.

    Read the Good Touch and Save Principle Follow bits for this action. Add
    the separately recorded Minimum Value bit and return all three labels in
    the order used by the report.

    Args:
        action_id: Canonical clue ID in the complete catalogue.
        evidence: Size-one-batch evidence containing Minimum Value for the
            clue.
        rule_follows: This action's Boolean Follow facts in RuleKind order.

    Returns:
        A tuple of labeled status dictionaries in Good Touch, Save
        Principle, and Minimum Value order.
    """
    # Present the clue checks in the same order for every recipient.
    return (
        _status(
            "Good Touch",
            rule_follows[int(rule_hierarchy.RuleKind.GOOD_TOUCH)],
        ),
        _status(
            "Save Principle",
            rule_follows[int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)],
        ),
        _status("Minimum Value", bool(evidence.minimum_value[0, action_id])),
    )


def _clue_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Build a clue's focus, meanings, connections, and checks.

    Read the saved Direct, Prompt, and Finesse connection flags and the Play
    and Save meanings. Group them with the focus label and principle checks,
    and also return the connection facts as their own tuple.

    Args:
        action_id: Legal action ID for a color or rank clue.
        evidence: Size-one-batch evidence from the same catalogue
            evaluation.
        rule_follows: This action's Boolean Follow facts in RuleKind order.
        acting_seat: Physical Seat ID of the clue giver.
        topology: Fixed game layout used to decode the clue recipient.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A tuple (explanations, relationships). Explanations contain Focus,
        Meaning, Play via, and Checks rows; relationships are the same
        Direct, Prompt, and Finesse facts included in Play via.
    """
    # Build connection facts once for both the explanation and structured row.
    relationships = tuple(
        _status(label, bool(getattr(evidence, field)[0, action_id]))
        for label, field in (
            ("Direct", "direct_route"),
            ("Prompt", "prompt_route"),
            ("Finesse", "finesse_route"),
        )
    )
    explanations = (
        {
            "heading": "Focus",
            "facts": (
                _clue_focus(
                    action_id, evidence, acting_seat, topology, authority_hands
                ),
            ),
        },
        {
            "heading": "Meaning",
            "facts": tuple(
                _status(label, bool(getattr(evidence, field)[0, action_id]))
                for label, field in (
                    ("Play", "play_meaning"),
                    ("5 Save", "five_save_meaning"),
                    ("2 Save", "two_save_meaning"),
                    ("Critical Save", "critical_save_meaning"),
                )
            ),
        },
        {"heading": "Play via", "facts": relationships},
        {
            "heading": "Checks",
            "facts": _clue_checks(action_id, evidence, rule_follows),
        },
    )
    return explanations, relationships


def action_rows(
    profiled: profiler_evidence.ProfiledClassification,
    legal: jax.Array,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    """Build report rows for the legal non-NOOP actions.

    Read the classification and explanation arrays into Python values, then
    visit discards, plays, and clues grouped by recipient. Skip illegal
    actions and build a Python row for each remaining action from the facts
    already calculated.

    Args:
        profiled: Complete-catalogue classification and evidence with a
            size-one batch.
        legal: Boolean game-engine legality shaped [actions], without a game
            axis.
        acting_seat: Physical Seat ID of the current actor.
        topology: Fixed hand and action counts.
        names_by_seat: Display names indexed by physical Seat ID.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A tuple of legal non-NOOP action dictionaries: discards first, then
        plays, then color and rank clues grouped by relative recipient. The
        existing calculation is copied into Python values without checking
        the actions again.
    """
    # Transfer the saved catalogue once, then arrange its legal rows for readers.
    result = jax.device_get(profiled.result)
    evidence = jax.device_get(profiled.evidence)
    legal_host = np.asarray(legal, dtype=bool)
    rows = []
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    action_ids = [*range(color_start)]
    for recipient in range(topology.num_players - 1):
        action_ids.extend(
            range(
                color_start + 5 * recipient, color_start + 5 * (recipient + 1)
            )
        )
        action_ids.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    for action_id in action_ids:
        if not legal_host[action_id]:
            continue
        rows.append(
            _action_row(
                action_id,
                result,
                evidence,
                acting_seat=acting_seat,
                topology=topology,
                names_by_seat=names_by_seat,
                authority_hands=authority_hands,
            )
        )
    return tuple(rows)


def _action_evidence(
    evidence: profiler_evidence.ProfilerEvidence, action_id: int
) -> dict[str, bool]:
    """Copy one action's saved flags into Python booleans.

    Read the listed overflow, discard, clue, and meaning fields at this
    action ID and include the per-game phase and action availability. Keep the
    field names as dictionary keys so JSON exposes the displayed facts.

    Args:
        evidence: Size-one-batch evidence with complete-catalogue action
            axes.
        action_id: action ID indexing the evidence.

    Returns:
        A dictionary of discard, clue, overflow, and Minimum Value facts for
        the selected action, suitable for the structured Python report.
    """
    # Copy action-specific facts before adding the shared boundary facts.
    flags = {
        field: bool(getattr(evidence, field)[0, action_id])
        for field in (
            "capacity_overflow",
            "known_trash",
            "chop",
            "trash_before_chop",
            "direct_route",
            "prompt_route",
            "finesse_route",
            "good_touch",
            "save_principle",
            "play_meaning",
            "five_save_meaning",
            "two_save_meaning",
            "critical_save_meaning",
            "minimum_value",
        )
    }
    return flags | {
        "early_game_active": bool(evidence.early_game_active[0]),
        "actions_available": bool(evidence.actions_available[0]),
    }


def _action_row(
    action_id: int,
    result: hsm_types.HSMClassification,
    evidence: profiler_evidence.ProfilerEvidence,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    """Build one action's complete report row.

    Read the final Follow and Violation flags, per-rule flags, and focus
    coordinates. Add the action description, saved evidence, and formatted
    explanation groups to one dictionary for the legal-action list.

    Args:
        action_id: Legal non-NOOP action ID in the catalogue.
        result: Host classification arrays shaped [1, actions].
        evidence: Matching profiler facts in Python values from the same
            evaluation.
        acting_seat: Physical Seat ID of the current actor.
        topology: Hand size and relative clue-recipient layout.
        names_by_seat: Display names indexed by physical Seat ID.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A Python dictionary containing the action description,
        classification, rule facts, focus coordinates, explanations, and
        relationship facts.
    """
    rule_follows = tuple(map(bool, evidence.rule_follows[0, action_id]))
    rule_violations = tuple(map(bool, evidence.rule_violations[0, action_id]))
    finesse_blocked = rule_violations[
        int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ]
    explanations, relationships = _action_explanations(
        action_id,
        evidence,
        rule_follows,
        acting_seat=acting_seat,
        topology=topology,
        authority_hands=authority_hands,
    )
    # Preserve the action's meaning, then explain why the finesse takes priority.
    if finesse_blocked:
        explanations += (
            {"heading": "Blocked", "facts": (_status("Finesse", True),)},
        )
    return {
        "action_id": action_id,
        "description": _action_description(
            action_id,
            acting_seat=acting_seat,
            topology=topology,
            player_names_by_seat=names_by_seat,
        ),
        "follows": bool(result.follows[0, action_id]),
        "violations": bool(result.violations[0, action_id]),
        "finesse_blocked": finesse_blocked,
        **_action_evidence(evidence, action_id),
        "rule_follows": rule_follows,
        "rule_violations": rule_violations,
        "focus_card_id": int(evidence.focus_card_id[0, action_id]),
        "focus_slot": int(evidence.focus_slot[0, action_id]),
        "explanations": explanations,
        "relationships": relationships,
    }
