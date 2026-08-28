"""Transfer synchronized semantic results into bounded host facts.

This owner may consume engine results. It does not import report construction,
rendering, protocol, supervision, or process-control behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import jax
import numpy as np

from obl.obl_train.hanabi_render import format_card_identity, format_profiler_game_state

from ..projections.profile_result import HSMProfileTelemetry
from ..rules.meaning import Classifier, EvidenceFlag, FocusedMeaning
from .boundary_catalogue import BoundaryCatalogueInspectionConfig

PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
CARD_ANNOTATIONS = (
    ("Could be intended to play", "play_identity_mask"),
    ("Ready to play", "ready_play_identity_mask"),
    ("Waiting for earlier plays", "waiting_play_identity_mask"),
    ("Could be saved because it may be a 5", "five_save_identity_mask"),
    ("Could be saved because it may be a 2", "two_save_identity_mask"),
    ("Could be saved because it may be critical", "critical_save_identity_mask"),
    ("Could be prompted to play", "prompt_identity_mask"),
    ("Could be indirectly prompted to play", "finesse_identity_mask"),
    ("Supported as a useful clue touch", "good_touch_identity_mask"),
    ("Known to be useless if it is", "trash_identity_mask"),
)
_COLOR_NAMES = ("red", "yellow", "green", "white", "blue")


@dataclass(frozen=True)
class HostRun:
    """One complete worker result before process evidence is attached."""

    success: bool
    payload: dict[str, Any]
    failure_type: str | None = None


def elapsed_seconds(start_ns: int, end_ns: int) -> float:
    """Return a nanosecond interval in fractional seconds."""

    return (end_ns - start_ns) / 1_000_000_000


def base_timings(
    *,
    started: int,
    startup_finished: int,
    preparation_finished: int,
    lowering_started: int,
    lowering_finished: int,
    compilation_started: int,
    compilation_finished: int,
) -> dict[str, float | None]:
    """Return worker timings from monotonic phase boundaries."""

    return {
        "initialization": elapsed_seconds(started, compilation_finished),
        "startup": elapsed_seconds(started, startup_finished),
        "preparation": elapsed_seconds(startup_finished, preparation_finished),
        "lowering": elapsed_seconds(lowering_started, lowering_finished),
        "compilation": elapsed_seconds(compilation_started, compilation_finished),
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
        "replay": None,
        "catalogue_dispatch": None,
        "catalogue_synchronization": None,
        "host_projection": None,
        "rendering": None,
        "materialization": None,
    }


def failed_host_run(
    *,
    code: str,
    message: str,
    timings: dict[str, float | None],
    failure_type: str,
    step_executions: int = 0,
    earlier_hsm_evaluations: int = 0,
    target_hsm_evaluations: int = 0,
) -> HostRun:
    """Return one failure-atomic worker result without semantic rows."""

    return HostRun(
        success=False,
        failure_type=failure_type,
        payload={
            "code": code,
            "message": message,
            "timings": dict(timings),
            "execution": {
                "compiled_action_local_plans": 2,
                "step_executions": step_executions,
                "earlier_hsm_evaluations": earlier_hsm_evaluations,
                "target_hsm_evaluations": target_hsm_evaluations,
            },
        },
    )


def host_snapshot_bytes(value: Any) -> int:
    """Return exact bytes in one synchronized host snapshot."""

    return sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(value))


def _json_value(value: Any) -> Any:
    host = np.asarray(value)
    return host.item() if host.ndim == 0 else host.tolist()


def _json_dataclass_fields(value: Any) -> dict[str, Any]:
    return {
        coordinate.name: _json_value(getattr(value, coordinate.name))
        for coordinate in fields(value)
    }


def _identity_possibilities(identity_mask: int) -> str:
    colors = ("R", "Y", "G", "W", "B")
    return ",".join(
        f"{colors[identity // 5]}{identity % 5 + 1}"
        for identity in range(25)
        if identity_mask & (1 << identity)
    )


def canonical_action_ids(num_players: int) -> tuple[int, ...]:
    """Return canonical actions in the command's recipient-major order."""

    hand_size = 5 if num_players <= 3 else 4
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    action_ids = [*range(hand_size), *range(hand_size, 2 * hand_size)]
    for relative_target in range(num_players - 1):
        action_ids.extend(
            range(
                color_base + relative_target * 5, color_base + (relative_target + 1) * 5
            )
        )
        action_ids.extend(
            range(
                rank_base + relative_target * 5, rank_base + (relative_target + 1) * 5
            )
        )
    return tuple(action_ids)


def action_description(
    action_id: int,
    *,
    acting_seat: int,
    num_players: int,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Translate one Canonical Action ID into its stable reader label."""

    hand_size = 5 if num_players <= 3 else 4
    if action_id < hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * hand_size:
        return f"Play card {action_id - hand_size}"
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    if action_id < rank_base:
        relative_target = (action_id - color_base) // 5
        clue = _COLOR_NAMES[(action_id - color_base) % 5].title()
    else:
        relative_target = (action_id - rank_base) // 5
        clue = str((action_id - rank_base) % 5 + 1)
    target_seat = (acting_seat + relative_target + 1) % num_players
    return f"Clue {clue} to {player_names_by_seat[target_seat]}"


def _status(label: str, established: Any) -> dict[str, Any]:
    return {"label": label, "established": bool(established)}


def _discard_explanations(
    telemetry: HSMProfileTelemetry,
    action_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project same-solve discard evidence into named report facts."""

    classification = telemetry.action_classification
    explanations = [
        {
            "heading": "Target",
            "facts": [
                _status(
                    "Known trash",
                    classification.semantic_evidence_mask[
                        action_id, int(EvidenceFlag.KNOWN_TRASH_DISCARD)
                    ],
                ),
                _status(
                    "Chop",
                    classification.semantic_evidence_mask[
                        action_id, int(EvidenceFlag.CHOP_DISCARD)
                    ],
                ),
            ],
        },
        {
            "heading": "Checks",
            "facts": [
                _status(
                    "Trash before chop",
                    classification.rule_follow_mask[
                        int(Classifier.TRASH_BEFORE_CHOP), action_id
                    ],
                ),
                _status(
                    "Early Game",
                    classification.rule_follow_mask[
                        int(Classifier.EARLY_GAME), action_id
                    ],
                ),
            ],
        },
    ]
    return explanations, []


def _play_explanations(
    telemetry: HSMProfileTelemetry,
    action_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project same-solve play-response evidence into named report facts."""

    classification = telemetry.action_classification
    return [
        {
            "heading": "Responses",
            "facts": [
                _status(
                    label,
                    classification.rule_follow_mask[int(classifier), action_id],
                )
                for label, classifier in (
                    ("Play", Classifier.PLAY_RESPONSE),
                    ("Prompt", Classifier.PROMPT_RESPONSE),
                    ("Finesse", Classifier.FINESSE_RESPONSE),
                )
            ],
        }
    ], []


def _clue_explanations(
    telemetry: HSMProfileTelemetry,
    action_id: int,
    *,
    config: BoundaryCatalogueInspectionConfig,
    acting_seat: int,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project same-solve clue evidence into named report facts."""

    classification = telemetry.action_classification
    hand_size = 5 if config.num_players <= 3 else 4
    color_base = 2 * hand_size
    rank_base = color_base + (config.num_players - 1) * len(_COLOR_NAMES)
    relative_action = action_id - (color_base if action_id < rank_base else rank_base)
    recipient_seat = (acting_seat + relative_action // 5 + 1) % config.num_players
    focus_slot = int(classification.clue_focus_slot[action_id])
    physical_identity = next(
        card["physical_identity"]
        for hand in authority_hands
        if hand["seat"] == recipient_seat
        for card in hand["cards"]
        if card["hand_slot"] == focus_slot
    )
    relationships = [
        _status(
            label,
            classification.semantic_evidence_mask[action_id, int(flag)],
        )
        for label, flag in (
            ("Direct", EvidenceFlag.PLAY_READY),
            ("Prompt", EvidenceFlag.PLAY_PROMPT),
            ("Finesse", EvidenceFlag.PLAY_FINESSE),
        )
    ]
    checks = [
        _status(
            "Good Touch",
            classification.rule_follow_mask[int(Classifier.GOOD_TOUCH), action_id],
        ),
        _status(
            "Save Principle",
            classification.rule_follow_mask[int(Classifier.SAVE_PRINCIPLE), action_id],
        ),
    ]
    mcvp_row = int(Classifier.MCVP)
    if bool(
        telemetry.rule_candidate_mask[mcvp_row, action_id]
        | classification.rule_follow_mask[mcvp_row, action_id]
        | classification.rule_violation_mask[mcvp_row, action_id]
    ):
        checks.append(
            _status("MCVP", classification.rule_follow_mask[mcvp_row, action_id])
        )
    return [
        {
            "heading": "Focus",
            "facts": [
                {
                    "label": f"Card {focus_slot} ({physical_identity})",
                    "established": None,
                }
            ],
        },
        {
            "heading": "Meaning",
            "facts": [
                _status(
                    label,
                    classification.focused_meaning_mask[action_id, int(meaning)],
                )
                for label, meaning in (
                    ("Play", FocusedMeaning.PLAY),
                    ("5 Save", FocusedMeaning.FIVE_SAVE),
                    ("2 Save", FocusedMeaning.TWO_SAVE),
                    ("Critical Save", FocusedMeaning.CRITICAL_SAVE),
                )
            ],
        },
        {"heading": "Play via", "facts": relationships},
        {"heading": "Checks", "facts": checks},
    ], relationships


def _action_explanations(
    telemetry: HSMProfileTelemetry,
    action_id: int,
    *,
    config: BoundaryCatalogueInspectionConfig,
    acting_seat: int,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Dispatch one action to its cohesive same-solve explanation owner."""

    hand_size = 5 if config.num_players <= 3 else 4
    if action_id < hand_size:
        return _discard_explanations(telemetry, action_id)
    if action_id < 2 * hand_size:
        return _play_explanations(telemetry, action_id)
    return _clue_explanations(
        telemetry,
        action_id,
        config=config,
        acting_seat=acting_seat,
        authority_hands=authority_hands,
    )


def _rate_record(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": None if denominator == 0 else numerator / denominator,
    }


def _rate_records(telemetry: HSMProfileTelemetry) -> dict[str, dict[str, Any]]:
    plan = telemetry.plan
    search = telemetry.search
    cache_requests = int(search.completed_state_reuses) + int(search.cache_misses)
    return {
        "pruning": _rate_record(
            int(plan.pruned_decisions), int(plan.represented_decisions)
        ),
        "contradiction": _rate_record(
            int(search.immediately_inconsistent_choices),
            int(search.decision_choice_attempts),
        ),
        "semantic_cell_survival": _rate_record(
            int(search.semantic_cells_verified), int(search.semantic_cells_attempted)
        ),
        "cache_reuse": _rate_record(int(search.completed_state_reuses), cache_requests),
    }


def _host_player_state(
    environment: Any,
    profile_state: Any,
    config: BoundaryCatalogueInspectionConfig,
    telemetry: HSMProfileTelemetry,
) -> tuple[Any, ...]:
    """Materialize player coordinates and the display-only physical overlay."""

    authority_state = profile_state.authority_state
    first_seat = int(telemetry.game_state.first_player)
    names = [""] * config.num_players
    for offset in range(config.num_players):
        names[(first_seat + offset) % config.num_players] = PLAYER_NAMES[offset]
    names_by_seat = tuple(names)
    roster_by_seat = tuple(
        int(authority_state.seat_order[seat]) for seat in range(config.num_players)
    )
    acting_seat = int(telemetry.game_state.current_player)
    observer_seat = int(telemetry.outer_observer_seat)
    hands = np.asarray(authority_state.player_hands)
    authority_hands = tuple(
        {
            "player_name": names_by_seat[seat],
            "seat": seat,
            "cards": [
                {
                    "hand_slot": slot,
                    "physical_identity": format_card_identity(
                        environment, hands[seat, slot]
                    ),
                }
                for slot in range(int(environment.hand_size))
            ],
        }
        for seat in range(config.num_players)
    )
    return (
        authority_state,
        names_by_seat,
        roster_by_seat,
        acting_seat,
        observer_seat,
        authority_hands,
    )


def _belief_rows(
    telemetry: HSMProfileTelemetry,
    acting_seat: int,
    authority_hands: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Project observer-relative beliefs plus display-only physical truth."""

    physical_by_coordinate = {
        (hand["seat"], card["hand_slot"]): card["physical_identity"]
        for hand in authority_hands
        for card in hand["cards"]
    }
    notes = telemetry.card_notes
    beliefs = []
    for slot, valid in enumerate(notes.valid):
        if not bool(valid):
            continue
        masks = [int(getattr(notes, field)[slot]) for _label, field in CARD_ANNOTATIONS]
        specific_play = masks[1] | masks[2]
        if masks[0] & ~specific_play == 0:
            masks[0] = 0
        play_save_coverage = (
            masks[0] | masks[1] | masks[2] | masks[3] | masks[4] | masks[5]
        )
        if masks[8] & ~play_save_coverage == 0:
            masks[8] = 0
        beliefs.append(
            {
                "seat": acting_seat,
                "hand_slot": slot,
                "candidate_identity_mask": int(notes.candidate_identity_mask[slot]),
                "possibilities": _identity_possibilities(
                    int(notes.candidate_identity_mask[slot])
                ),
                "semantic_evidence": {
                    label: int(getattr(notes, field)[slot])
                    for label, field in CARD_ANNOTATIONS
                },
                "explanations": [
                    {"label": label, "possibilities": _identity_possibilities(mask)}
                    for (label, _field), mask in zip(
                        CARD_ANNOTATIONS, masks, strict=True
                    )
                    if mask
                ],
                "physical_truth_overlay": physical_by_coordinate[(acting_seat, slot)],
            }
        )
    return beliefs


def _classification_rows(
    telemetry: HSMProfileTelemetry,
    config: BoundaryCatalogueInspectionConfig,
    *,
    acting_seat: int,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Project every legal action from the same completed catalogue solve."""

    classification = telemetry.action_classification
    actions = []
    for action_id in canonical_action_ids(config.num_players):
        if not bool(telemetry.legal_action_mask[action_id]):
            continue
        explanations, relationships = _action_explanations(
            telemetry,
            action_id,
            config=config,
            acting_seat=acting_seat,
            authority_hands=authority_hands,
        )
        actions.append(
            {
                "action_id": action_id,
                "description": action_description(
                    action_id,
                    acting_seat=acting_seat,
                    num_players=config.num_players,
                    player_names_by_seat=names_by_seat,
                ),
                "follows": bool(classification.final_follow_mask[action_id]),
                "violates": bool(classification.final_violation_mask[action_id]),
                "rule_candidates": _json_value(
                    telemetry.rule_candidate_mask[:, action_id]
                ),
                "rule_follows": _json_value(
                    classification.rule_follow_mask[:, action_id]
                ),
                "rule_violations": _json_value(
                    classification.rule_violation_mask[:, action_id]
                ),
                "semantic_evidence": _json_value(
                    classification.semantic_evidence_mask[action_id]
                ),
                "focused_meanings": _json_value(
                    classification.focused_meaning_mask[action_id]
                ),
                "focus_slot": int(classification.clue_focus_slot[action_id]),
                "explanations": explanations,
                "relationships": relationships,
            }
        )
    return actions


def build_host_success(
    environment: Any,
    profile_state: Any,
    config: BoundaryCatalogueInspectionConfig,
    telemetry: HSMProfileTelemetry,
    *,
    timings: dict[str, float | None],
    replay_device_dispatches: int,
    canonical_transitions: int,
    catalogue_device_dispatches: int,
    host_transfer_bytes: int,
    xla_result_bytes: int,
) -> HostRun:
    """Transfer one completed boundary catalogue into JSON-bounded host facts."""

    (
        authority_state,
        names_by_seat,
        roster_by_seat,
        acting_seat,
        observer_seat,
        authority_hands,
    ) = _host_player_state(environment, profile_state, config, telemetry)
    beliefs = _belief_rows(telemetry, acting_seat, authority_hands)
    actions = _classification_rows(
        telemetry,
        config,
        acting_seat=acting_seat,
        names_by_seat=names_by_seat,
        authority_hands=authority_hands,
    )
    game_rows = format_profiler_game_state(
        environment,
        authority_state,
        turn=int(authority_state.turn),
        player_names=names_by_seat,
    )
    payload: dict[str, Any] = {
        "observer_seat": observer_seat,
        "acting_seat": acting_seat,
        "names_by_seat": list(names_by_seat),
        "roster_player_by_seat": list(roster_by_seat),
        "game_rows": list(game_rows),
        "authority": {
            "game_state": _json_dataclass_fields(telemetry.game_state),
            "hands": list(authority_hands),
        },
        "beliefs": beliefs,
        "classifications": actions,
        "plan": _json_dataclass_fields(telemetry.plan),
        "search": _json_dataclass_fields(telemetry.search),
        "rates": _rate_records(telemetry),
        "capacity": _json_dataclass_fields(telemetry.capacity_diagnostics),
        "search_choices": (
            None
            if not config.include_search_choices or telemetry.decisions is None
            else _json_dataclass_fields(telemetry.decisions)
        ),
        "timings": dict(timings),
        "replay_device_dispatches": replay_device_dispatches,
        "canonical_transitions": canonical_transitions,
        "catalogue_device_dispatches": catalogue_device_dispatches,
        "host_transfer_bytes": host_transfer_bytes,
        "xla_result_bytes": xla_result_bytes,
    }
    return HostRun(success=True, payload=payload)
