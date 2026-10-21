"""Project one completed HSM calculation into canonical semantic values."""

from typing import Any

import jax
import numpy as np

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import profiler_evidence, rule_hierarchy
from rl.conventions.h_group.inspection_boundary import PredictedNoteKind
from rl.hsm_profiler.snapshot_vocabulary import COLORS, MEANINGS, NOTE_LABELS

ACTION_FACTS = profiler_evidence.ACTION_FACT_NAMES


def _evidence_status(fields):
    """Mark only the requested fields whose proof is incomplete.

    Args:
        fields: Pairs containing a serialized field path and its completeness.

    Returns:
        Sparse unresolved paths, or no extra keys for complete evidence.
    """
    # Keep proved facts in their usual fields while describing exactly where
    # an empty set or false lower bound is not a complete negative answer.
    incomplete = [name for name, complete in fields if not bool(complete)]
    return {"unresolved_evidence": incomplete} if incomplete else {}


def _action_evidence_status(evidence, action_id, is_legal_clue):
    """Describe incomplete action facts without changing complete snapshots.

    Args:
        evidence: Same-call host diagnostics and their consumed proof bounds.
        action_id: Original canonical action column.
        is_legal_clue: Whether clue-identity fields belong to this action.

    Returns:
        Sparse field paths for the requested action evidence.
    """
    # The inspector supplies a certificate for each lower fact, so a missing
    # positive answer is never silently presented as an exact negative.
    complete = evidence.completeness
    fields = list(zip(ACTION_FACTS, complete.facts[0, action_id]))
    fields.extend(zip(("focus", "focus_bad_touch_cards", "side_bad_touch_cards"),
                      complete.references[0, action_id]))
    for rule in rule_hierarchy.RuleKind:
        prefix = f"rules.{rule.name.lower()}"
        fields.append((f"{prefix}.follows", complete.rule_follows[0, action_id, int(rule)]))
        fields.append((f"{prefix}.violations", complete.rule_violations[0, action_id, int(rule)]))
    if is_legal_clue:
        fields.extend((f"meaning_identities.{name}", known) for name, known in zip(
            evidence.meaning_identities._fields, complete.meaning_identities[0, action_id],
        ))
    return _evidence_status(fields)


def _card_evidence_status(evidence, seat, slot):
    """Keep incomplete card meanings distinct from known absent meanings.

    Args:
        evidence: Same-call host card diagnostics and field completeness.
        seat: Original current hand owner.
        slot: Current hand position of the card.

    Returns:
        Sparse paths for incomplete evidence on this occupied card.
    """
    # Each mask lane has its own proof; a proved Play need not hide an unresolved
    # Finesse, and paired conditions remain attached to their original cards.
    complete = evidence.completeness.boundary
    notes = ("grounded",) + tuple(f"meanings.{name}" for name in MEANINGS)
    fields = list(zip(notes, complete.card_notes[0, seat, slot]))
    fields.extend((f"ready.{name}", known) for name, known in zip(
        ("play", "prompt", "finesse"), complete.ready[0, seat, slot],
    ))
    fields.extend((name, getattr(complete, field)[0, seat, slot]) for name, field in (
        ("conditions", "conditions"), ("known_trash", "known_trash"),
        ("observed_finesse", "observations"), ("note_identities", "note_identities"),
    ))
    if int(evidence.predicted_note_masks[0, seat, slot]):
        fields.extend((
            ("predicted_note", complete.note_identities[0, seat, slot]),
            ("observer_sees_trash", complete.card_notes[0, seat, slot, 0]),
        ))
    return _evidence_status(fields)


def _boundary_evidence_status(evidence):
    """Preserve unresolved availability and response evidence at the boundary.

    Args:
        evidence: Completed host report with boundary completeness.

    Returns:
        Sparse boundary field paths, leaving complete v12 records unchanged.
    """
    # The two response fields share the same original priority proof. Neither
    # should appear complete when a possible earlier duty remains unsettled.
    complete = evidence.completeness
    return _evidence_status((
        ("actions_available", complete.actions_available[0]),
        ("required_finesse_cards", complete.boundary.responses[0]),
        ("prioritized_finesse_card_id", complete.boundary.responses[0]),
    ))


def identity_codes(mask: int) -> list[str]:
    """Expand a candidate identity set without using terminal formatting.

    Args:
        mask: Packed color-major identity membership.

    Returns:
        Every member in canonical color-and-rank order.
    """
    # Preserve each possibility once in the shared Hanabi identity order.
    return [
        f"{COLORS[index // 5]}{index % 5 + 1}"
        for index in range(25)
        if int(mask) & (1 << index)
    ]


def physical_identity(card: Any) -> str:
    """Read an occupied physical card as its canonical identity code.

    Args:
        card: One-hot physical color-and-rank identity.

    Returns:
        The card's identity, independently of the observer's knowledge.
    """
    # Physical truth is an overlay and never enters the belief projection.
    index = int(np.argmax(card))
    return f"{COLORS[index // 5]}{index % 5 + 1}"


def card_references(hand_card_ids: Any) -> dict[int, dict[str, int]]:
    """Resolve stable cards to their current occupied hand coordinates.

    Args:
        hand_card_ids: Unbatched stable hand IDs in seat and slot order.

    Returns:
        Complete semantic references indexed by Stable Card ID.
    """
    # Resolve the current hand, so a moved card keeps its original identity.
    return {
        int(card_id): {
            "card_id": int(card_id),
            "seat": seat,
            "hand_slot": slot,
        }
        for seat, hand in enumerate(hand_card_ids)
        for slot, card_id in enumerate(hand)
        if card_id >= 0
    }


def conditional_meanings(conditions: Any, references: dict) -> dict[int, list]:
    """Preserve conditional identities together with their original blockers.

    Args:
        conditions: Host conditional finesse records for one batched game.
        references: Stable cards resolved in current hands.

    Returns:
        Conditional annotations grouped by responding Stable Card ID.
    """
    # Union identities only when both the response and its blocker agree.
    paired = {}
    for card_id, mask, blocker in zip(
        conditions.card_ids[0].flat,
        conditions.identity_masks[0].flat,
        conditions.blocker_card_ids[0].flat,
    ):
        card_id, mask, blocker = int(card_id), int(mask), int(blocker)
        if mask and card_id in references and blocker in references:
            key = card_id, blocker
            paired[key] = paired.get(key, 0) | mask

    # Each separate condition remains attached to exactly its identities.
    result = {}
    for (card_id, blocker), mask in sorted(paired.items()):
        result.setdefault(card_id, []).append(
            {
                "meaning": "finesse",
                "identities": identity_codes(mask),
                "condition": {"kind": "non_response", **references[blocker]},
            }
        )
    return result


def _card(
    card_id: int,
    slot: int,
    physical: Any,
    masks: Any,
    ready: Any,
    known_trash: Any,
    note_identities: Any,
    conditions: list,
) -> dict:
    """Keep physical truth, literal knowledge, and meanings separate per card.

    Args:
        card_id: Stable card reference.
        slot: Current hand position.
        physical: Authority identity overlay.
        masks: Existing authoritative note masks.
        ready: Existing ready Play, Prompt, and Finesse masks.
        known_trash: Established trash result.
        note_identities: Upstream compact-note candidates, without diagnostics.
        conditions: Paired conditional meanings for this card.

    Returns:
        One complete JSON-ready semantic card record.
    """
    # Emit empty meaning sets too; absence of a meaning is reviewed behavior.
    return {
        "card_id": int(card_id),
        "hand_slot": slot,
        "physical_identity": physical_identity(physical),
        "grounded": identity_codes(
            masks[int(hsm_types.CardNoteKind.GROUNDED)]
        ),
        "meanings": {
            name: identity_codes(masks[index + 1])
            for index, name in enumerate(MEANINGS)
        },
        "ready": {
            name: identity_codes(ready[index])
            for index, name in enumerate(("play", "prompt", "finesse"))
        },
        "conditions": conditions,
        "known_trash": bool(known_trash),
        "note_identities": identity_codes(note_identities),
    }


def _observed_finesse_fields(
    masks: Any, seat: int, slot: int
) -> dict[str, list[str]]:
    """Project certified observer evidence for one occupied card.

    Args:
        masks: Certified host observation masks from the same inspection.
        seat: Physical seat containing the card.
        slot: Current hand position of the card.

    Returns:
        The observation field when certified identities exist.
    """
    # Read the completed evidence without adding another interpretation.
    identities = identity_codes(masks[0, seat, slot])

    # Missing fields consistently represent an empty observation set.
    return {"observed_finesse": identities} if identities else {}


def _predicted_note_fields(evidence, seat, slot):
    """Serialize a selected prediction separately from accepted card meanings.

    Args:
        evidence: Same-call diagnostics containing the selected prediction.
        seat: Current owner of the original card.
        slot: Current hand position of that card.

    Returns:
        Sparse predicted-note and visible-trash fields, or an empty mapping.
    """
    # No selected prediction leaves the existing canonical card exactly intact.
    identities = identity_codes(evidence.predicted_note_masks[0, seat, slot])
    if not identities:
        return {}
    kind = PredictedNoteKind(int(evidence.predicted_note_kinds[0, seat, slot]))
    return {
        "predicted_note": {"identities": identities, "kind": kind.name.lower()},
        "observer_sees_trash": bool(evidence.observer_sees_trash[0, seat, slot]),
    }


def _hands(
    authority: Any,
    hand_ids: Any,
    evidence: Any,
    references: dict,
    literal_clued: Any,
) -> list:
    """Collect every occupied hand from the recorded observer's perspective.

    Args:
        authority: Host authority supplying only the physical overlay.
        hand_ids: Unbatched stable hand IDs.
        evidence: Authoritative same-call observer evidence.
        references: Stable card coordinates for conditional annotations.
        literal_clued: Shared authority clue flags already moved to the host.

    Returns:
        Hands in seat order, each containing cards in current slot order.
    """
    # Conditions and notes come from the same observer-filtered calculation.
    conditions = conditional_meanings(
        evidence.conditional_finesses, references
    )
    hands = []
    for seat, hand in enumerate(hand_ids):
        cards = [
            _card(
                int(card_id),
                slot,
                authority.player_hands[seat, slot],
                evidence.card_note_masks[0, seat, slot],
                evidence.ready_masks[0, seat, slot],
                evidence.known_trash_by_card[0, seat, slot],
                evidence.note_identities[0, seat, slot],
                conditions.get(int(card_id), []),
            )
            | _literal_knowledge(authority, seat, slot)
            | _observed_finesse_fields(
                evidence.observed_finesse_masks, seat, slot
            )
            | _predicted_note_fields(evidence, seat, slot)
            | _card_evidence_status(evidence, seat, slot)
            | {
                "literal_clued": bool(literal_clued[seat, slot]),
            }
            for slot, card_id in enumerate(hand)
            if card_id >= 0
        ]
        hands.append({"seat": seat, "cards": cards})
    return hands


def _literal_knowledge(authority: Any, seat: int, slot: int) -> dict:
    """Retain the public clue marks and literal identity possibilities.

    Args:
        authority: Host authority containing each owner's literal clues.
        seat: Physical hand owner.
        slot: Current hand position.

    Returns:
        Literal clue facts, independently of Grounded and convention deductions.
    """
    # These are the authority's clue results, before any copy or convention inference.
    indices = np.flatnonzero(authority.card_knowledge[seat, slot])
    return {
        "literal_candidates": identity_codes(
            sum(1 << int(index) for index in indices)
        ),
        "literal_clues": {
            "colors": [
                COLORS[index]
                for index in np.flatnonzero(
                    authority.colors_revealed[seat, slot]
                )
            ],
            "ranks": [
                int(index) + 1
                for index in np.flatnonzero(
                    authority.ranks_revealed[seat, slot]
                )
            ],
        },
    }


def _clue_identity_fields(evidence, action_id, is_legal_clue):
    """Serialize only nonempty accepted identity sets for a legal clue.

    Args:
        evidence: Host identity masks retained from the shared classifier.
        action_id: Canonical index in the complete action catalogue.
        is_legal_clue: Whether this record is an authority-legal clue.

    Returns:
        One sparse meaning_identities field, or an empty mapping.
    """
    # A missing entry means an empty set. No formatted or internal Route data
    # belongs in this canonical object, and non-clues receive no new fields.
    if not is_legal_clue:
        return {}
    identities = {
        name: identity_codes(int(masks[0, action_id]))
        for name, masks in evidence.meaning_identities._asdict().items()
        if int(masks[0, action_id]) != 0
    }
    return {"meaning_identities": identities} if identities else {}


def _action(
    action_id: int, legal: bool, result: Any, evidence: Any, references: dict,
    clue_actions: range,
) -> dict:
    """Copy final action classifications and all supporting semantic flags.

    Args:
        action_id: Canonical action catalogue index.
        legal: Acting player's authority legality.
        result: Host classification from the production HSM.
        evidence: Explanation evidence from the same call.
        references: Current stable card coordinates.
        clue_actions: Canonical clue range, excluding card actions and NOOP.

    Returns:
        A complete action record without operational or rendering values.
    """
    # Resolve whole focus alternatives rather than combining unrelated coordinates.
    focus_ids = sorted(set(map(int, evidence.focus_card_ids[0, action_id])))
    return {
        "action_id": action_id,
        "legal": bool(legal),
        "follows": bool(result.follows[0, action_id]),
        "violations": bool(result.violations[0, action_id]),
        "rules": {
            rule.name.lower(): {
                "follows": bool(
                    evidence.rule_follows[0, action_id, int(rule)]
                ),
                "violations": bool(
                    evidence.rule_violations[0, action_id, int(rule)]
                ),
            }
            for rule in rule_hierarchy.RuleKind
        },
        "focus": [
            references[card_id]
            for card_id in focus_ids
            if card_id in references
        ],
        "focus_bad_touch_cards": _referenced_cards(
            sorted(set(evidence.focus_bad_touch_card_ids[0, action_id])),
            references,
        ),
        "side_bad_touch_cards": _referenced_cards(
            evidence.side_bad_touch_card_ids[0, action_id], references
        ),
        **{
            name: bool(getattr(evidence, name)[0, action_id])
            for name in ACTION_FACTS
        },
        **_clue_identity_fields(evidence, action_id, legal and action_id in clue_actions),
        **_action_status(result, action_id),
        **_action_evidence_status(evidence, action_id, legal and action_id in clue_actions),
    }


def _action_status(result: Any, action_id: int) -> dict[str, bool]:
    """Retain missing proof without adding fields to complete action records.

    Args:
        result: Completed host classification with shaped unresolved status.
        action_id: Original canonical action column.

    Returns:
        A sparse unresolved flag, or no additional fields for a complete result.
    """
    # Exact neutral results remain distinct from actions whose proof is unfinished.
    return {"unresolved": True} if bool(result.unresolved[0, action_id]) else {}


def _referenced_cards(card_ids: Any, references: dict) -> list[dict]:
    """Resolve retained semantic card IDs without losing their current slots.

    Args:
        card_ids: Stable IDs retained by the completed classifier.
        references: Current hand coordinates indexed by stable card ID.

    Returns:
        Unique complete references, preserving the supplied semantic order.
    """
    # Repeated interpretations can name the same card; keep its first reference.
    return [
        references[card_id]
        for card_id in dict.fromkeys(map(int, card_ids))
        if card_id in references
    ]


def _board(authority: Any) -> dict:
    """Keep public board facts that explain the current convention decisions.

    Args:
        authority: Host authority state at the decision boundary.

    Returns:
        Public stacks, discards, tokens, deck count, score and final-round facts.
    """
    # Preserve actual board values rather than their decorated terminal labels.
    return {
        "fireworks": {
            color: int(authority.fireworks[index].sum())
            for index, color in enumerate(COLORS)
        },
        "discards": [
            physical_identity(card)
            for card in authority.discard_pile[
                : int(authority.num_cards_discarded)
            ]
        ],
        "clue_tokens": int(authority.info_tokens.sum()),
        "life_tokens": int(authority.life_tokens.sum()),
        "deck_remaining": int(authority.deck.sum()),
        "last_round_count": int(authority.last_round_count),
        "score": int(authority.score),
    }


def project_snapshot(
    authority: Any, state: Any, profiled: Any, legal: Any, boundary: int
) -> dict:
    """Project one completed classifier call into canonical semantic data.

    Args:
        authority: Unbatched game authority at a decision boundary.
        state: Size-one batched HSM state.
        profiled: Same-call classification and explanation evidence.
        legal: Unbatched authority legality for the acting player.
        boundary: Number of completed real actions.

    Returns:
        A JSON-ready snapshot independent of terminal formatting.

    Raises:
        ValueError: There is no decision boundary after the game ends.
    """
    # Move completed values to the host once; projection never reevaluates rules.
    authority, hand_ids, profiled, legal, literal_clued = jax.device_get(
        (
            authority,
            state.hand_card_ids[0],
            profiled,
            legal,
            authority_lib.literal_clued_slots(authority),
        )
    )
    if bool(authority.terminal):
        raise ValueError("cannot inspect a decision boundary after game-over")
    references = card_references(hand_ids)
    evidence = profiled.evidence
    clue_actions = range(2 * hand_ids.shape[1], len(legal) - 1)
    return {
        "boundary": boundary,
        "observer_seat": int(np.argmax(authority.cur_player_idx)),
        "board": _board(authority),
        "hands": _hands(
            authority, hand_ids, evidence, references, literal_clued
        ),
        "actions": [
            _action(
                action_id, bool(allowed), profiled.result, evidence, references,
                clue_actions,
            )
            for action_id, allowed in enumerate(legal)
        ],
        "early_game_active": bool(evidence.early_game_active[0]),
        "actions_available": bool(evidence.actions_available[0]),
        "required_finesse_cards": _referenced_cards(
            evidence.required_finesse_card_ids[0], references
        ),
        "prioritized_finesse_card_id": (
            int(evidence.prioritized_finesse_card_id[0])
            if int(evidence.prioritized_finesse_card_id[0]) >= 0
            else None
        ),
        **_boundary_evidence_status(evidence),
    }
