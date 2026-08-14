"""Build profiler-owned action, belief, and calculation catalogue rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..contract import (
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMProfileCounter,
    HSMProfileTelemetry,
)
from ..program import DecisionKind

if TYPE_CHECKING:
    from .report import _AuthorityHandSnapshot, _IdentityContext

def _render_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


_COLOR_NAMES = ("red", "yellow", "green", "white", "blue")
_PROFILE_COUNTER_LIMIT_LABELS = {
    HSMProfileCounter.EXACT_SOLVER_INVOCATIONS: ("complete convention calculations"),
    HSMProfileCounter.MISTAKEN_ACTION_FIXED_POINT_PASSES: (
        "passes used to recheck proven past mistakes"
    ),
    HSMProfileCounter.HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS: (
        "grouped past-turn calculations"
    ),
    HSMProfileCounter.HISTORICAL_ROOTS_EVALUATED: ("past decision points checked"),
    HSMProfileCounter.DECISION_CHOICE_ATTEMPTS: "possible values tried",
    HSMProfileCounter.IMMEDIATELY_INCONSISTENT_CHOICES: (
        "values rejected immediately as contradictory"
    ),
    HSMProfileCounter.COMPLETED_RESIDUALS: ("completed remaining search paths"),
    HSMProfileCounter.RETAINED_INTERPRETATIONS: ("possible explanations retained"),
    HSMProfileCounter.SEMANTIC_CELLS_ATTEMPTED: ("rule-and-card combinations tried"),
    HSMProfileCounter.SEMANTIC_CELLS_VERIFIED: (
        "rule-and-card combinations proved possible"
    ),
    HSMProfileCounter.KNOWLEDGE_FRAME_SOLVES: "observer-belief calculations",
    HSMProfileCounter.CARDINALITY_PASSES_EXECUTED: ("card-count constraint passes run"),
    HSMProfileCounter.CARDINALITY_PASSES_AVOIDED: (
        "card-count constraint passes avoided"
    ),
    HSMProfileCounter.MATCHING_REQUESTS: "card-matching questions asked",
    HSMProfileCounter.MATCHING_TRAVERSALS: ("complete card-matching traversals"),
    HSMProfileCounter.COMPLETED_STATE_REUSES: "completed calculations reused",
    HSMProfileCounter.CACHE_MISSES: "reusable-result lookups missed",
    HSMProfileCounter.CACHE_FALLBACKS: ("full recalculations after storage filled"),
}
_CARD_ANNOTATIONS = (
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


def _identity_possibilities(identity_mask: int) -> str:
    """Render exact card possibilities in compact card shorthand."""

    colors = ("R", "Y", "G", "W", "B")
    return ",".join(
        f"{colors[identity // 5]}{identity % 5 + 1}"
        for identity in range(25)
        if identity_mask & (1 << identity)
    )


def _action_description(
    action_id: int,
    *,
    acting_seat: int,
    num_players: int,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Return the named display label for one authority-legal action.

    Canonical Action IDs use zero-based HSM Hand Slots for discards and plays,
    followed by recipient-relative colour blocks and then rank blocks. The
    caller supplies a legal non-NOOP ID for the selected topology and names
    indexed by physical Seat ID.

    Args:
        action_id: Authority action-space ID excluding the final NOOP entry.
        acting_seat: Physical Seat ID of the current actor.
        num_players: Supported standard-Hanabi player count.
        player_names_by_seat: Display names indexed by physical Seat ID.

    Returns:
        A slot-explicit discard/play label or a named clue-recipient label.
    """

    hand_size = 5 if num_players <= 3 else 4
    if action_id < hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * hand_size:
        return f"Play card {action_id - hand_size}"
    # Authority groups clue IDs first by clue kind and then by the recipient's
    # actor-relative offset; convert that offset back to a physical Seat ID.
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


def _action_catalogue_rows(
    telemetry: HSMProfileTelemetry,
    *,
    acting_seat: int,
    num_players: int,
    player_names_by_seat: tuple[str, ...],
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Describe every gameplay action in human reading order."""

    hand_size = 5 if num_players <= 3 else 4
    actions = []
    for action_id in _canonical_action_ids(num_players):
        description = _action_description(
            action_id,
            acting_seat=acting_seat,
            num_players=num_players,
            player_names_by_seat=player_names_by_seat,
        )
        description = f"{description} ({action_id})"
        actions.append((action_id, description))

    classification = telemetry.action_classification
    rows = []
    for action_id, description in actions:
        if not bool(telemetry.legal_action_mask[action_id]):
            continue
        suffixes = []
        if bool(classification.final_follow_mask[action_id]):
            suffixes.append("✓ FOLLOWS")
        elif bool(classification.final_violation_mask[action_id]):
            suffixes.append("✗ VIOLATES")
        rows.append(
            description if not suffixes else f"{description}  {'  '.join(suffixes)}"
        )
        rows.extend(
            _action_calculation_rows(
                telemetry,
                action_id,
                hand_size=hand_size,
                acting_seat=acting_seat,
                num_players=num_players,
                authority_hands=authority_hands,
            )
        )
    return tuple(rows)


def _canonical_action_ids(num_players: int) -> tuple[int, ...]:
    """Return the topology-derived action axis in command presentation order."""

    hand_size = 5 if num_players <= 3 else 4
    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    action_ids = [*range(hand_size), *range(hand_size, 2 * hand_size)]
    # Authority stores all colour clues before all rank clues. Presentation is
    # recipient-major, so each recipient's two disjoint ID blocks are appended
    # together without changing the canonical IDs used for semantic lookup.
    for relative_target in range(num_players - 1):
        action_ids.extend(
            range(
                color_base + relative_target * 5,
                color_base + (relative_target + 1) * 5,
            )
        )
        action_ids.extend(
            range(
                rank_base + relative_target * 5,
                rank_base + (relative_target + 1) * 5,
            )
        )
    return tuple(action_ids)


def _action_calculation_rows(
    telemetry: HSMProfileTelemetry,
    action_id: int,
    *,
    hand_size: int,
    acting_seat: int,
    num_players: int,
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Render the fixed Boolean meanings relevant to one legal action."""

    def glyph(established: Any) -> str:
        return "✓" if bool(established) else "✗"

    classification = telemetry.action_classification
    if action_id < hand_size:
        target_values = (
            ("Known trash", EvidenceFlag.KNOWN_TRASH_DISCARD),
            ("Chop", EvidenceFlag.CHOP_DISCARD),
        )
        check_values = (
            ("Trash before chop", Classifier.TRASH_BEFORE_CHOP),
            ("Early Game", Classifier.EARLY_GAME),
        )
        targets = ", ".join(
            f"{label} "
            f"{glyph(classification.semantic_evidence_mask[action_id, int(flag)])}"
            for label, flag in target_values
        )
        checks = ", ".join(
            f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
            for label, row in check_values
        )
        return (f"  Target: {targets}", f"  Checks: {checks}")

    if hand_size <= action_id < 2 * hand_size:
        response_values = (
            ("Play", Classifier.PLAY_RESPONSE),
            ("Prompt", Classifier.PROMPT_RESPONSE),
            ("Finesse", Classifier.FINESSE_RESPONSE),
        )
        responses = ", ".join(
            f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
            for label, row in response_values
        )
        return (f"  Responses: {responses}",)

    color_base = 2 * hand_size
    rank_base = color_base + (num_players - 1) * len(_COLOR_NAMES)
    relative_action = (
        action_id - color_base if action_id < rank_base else action_id - rank_base
    )
    recipient_seat = (acting_seat + relative_action // 5 + 1) % num_players
    focus_slot = int(classification.clue_focus_slot[action_id])
    recipient_hand = next(
        hand for hand in authority_hands if hand.seat == recipient_seat
    )
    physical_identity = next(
        card.physical_identity
        for card in recipient_hand.cards
        if card.slot == focus_slot
    )
    meaning_values = (
        ("Play", FocusedMeaning.PLAY),
        ("5 Save", FocusedMeaning.FIVE_SAVE),
        ("2 Save", FocusedMeaning.TWO_SAVE),
        ("Critical Save", FocusedMeaning.CRITICAL_SAVE),
    )
    meanings = ", ".join(
        f"{label} "
        f"{glyph(classification.focused_meaning_mask[action_id, int(meaning)])}"
        for label, meaning in meaning_values
    )
    play_connection_values = (
        ("Direct", EvidenceFlag.PLAY_READY),
        ("Prompt", EvidenceFlag.PLAY_PROMPT),
        ("Finesse", EvidenceFlag.PLAY_FINESSE),
    )
    play_connections = ", ".join(
        f"{label} "
        f"{glyph(classification.semantic_evidence_mask[action_id, int(flag)])}"
        for label, flag in play_connection_values
    )
    check_values = [
        ("Good Touch", Classifier.GOOD_TOUCH),
        ("Save Principle", Classifier.SAVE_PRINCIPLE),
    ]
    mcvp_row = int(Classifier.MCVP)
    if bool(
        telemetry.rule_candidate_mask[mcvp_row, action_id]
        | classification.rule_follow_mask[mcvp_row, action_id]
        | classification.rule_violation_mask[mcvp_row, action_id]
    ):
        check_values.append(("MCVP", Classifier.MCVP))
    checks = ", ".join(
        f"{label} {glyph(classification.rule_follow_mask[int(row), action_id])}"
        for label, row in check_values
    )
    return (
        f"  Focus: Card {focus_slot} ({physical_identity})",
        f"  Meaning: {meanings}",
        f"  Play via: {play_connections}",
        f"  Checks: {checks}",
    )


def _format_decision_ledger(
    telemetry: HSMProfileTelemetry,
) -> tuple[str, ...]:
    """Render the bounded per-Decision aggregate ledger."""

    ledger = telemetry.decisions
    if ledger is None:
        return ()
    choice_kinds = {
        DecisionKind.IDENTITY: "which card identity is possible",
        DecisionKind.BRANCH: "which convention explanation applies",
        DecisionKind.WITNESS: "which evidence supports the explanation",
        DecisionKind.OWNER: "which player owns the expected response",
        DecisionKind.PROGRESS: "how far a required play sequence has progressed",
    }
    rows: list[str] = ["", "DETAILED SEARCH CHOICES", "───────────────────────"]
    overflow_labels = (
        "values tried",
        "possible continuations",
        "contradictory continuations",
        "completed remaining paths",
    )

    def ordinal_reference(value: int, label: str) -> str:
        return "not applicable" if value < 0 else f"{label} {value + 1}"

    for row, valid in enumerate(ledger.valid):
        if not bool(valid):
            continue
        kind_value = int(ledger.kind[row])
        try:
            kind = choice_kinds[DecisionKind(kind_value)]
        except ValueError:
            kind = "an unrecognized stored choice"
        overflowed = [
            label
            for index, label in enumerate(overflow_labels)
            if bool(ledger.counter_overflow[row, index])
        ]
        rows.extend(
            (
                f"Search choice {int(ledger.decision_index[row]) + 1}",
                f"  What it chooses: {kind}",
                (
                    "  Related card: "
                    + ordinal_reference(
                        int(ledger.card_id[row]),
                        "card tracked throughout this game as",
                    )
                ),
                (
                    "  Supporting explanation: "
                    + ordinal_reference(
                        int(ledger.source_id[row]),
                        "stored explanation",
                    )
                ),
                (
                    "  Turn being reconsidered: "
                    + (
                        "not applicable"
                        if int(ledger.root_boundary[row]) < 0
                        else f"after {int(ledger.root_boundary[row])} actions"
                    )
                ),
                (
                    "  Convention check: "
                    + ordinal_reference(
                        int(ledger.rule_id[row]),
                        "stored check",
                    )
                ),
                f"  Possible values: {int(ledger.domain_width[row])}",
                (
                    "  Needed for this calculation: "
                    + ("yes" if bool(ledger.relevant[row]) else "no")
                ),
                f"  Values tried: {int(ledger.choice_attempts[row])}",
                f"  Possible continuations: {int(ledger.feasible_children[row])}",
                (
                    "  Contradictory continuations: "
                    f"{int(ledger.contradictory_children[row])}"
                ),
                (
                    "  Completed remaining paths: "
                    f"{int(ledger.completed_residuals[row])}"
                ),
                (
                    "  Counts reached their storage limit: "
                    + ("none" if not overflowed else ", ".join(overflowed))
                ),
                "",
            )
        )
    rows.append(
        "Some search choices omitted because the display limit was reached: "
        + ("yes" if bool(ledger.truncated) else "no")
    )
    return tuple(rows)


def _card_belief_rows(
    telemetry: HSMProfileTelemetry,
    *,
    identity_context: _IdentityContext,
    authority_hands: tuple[_AuthorityHandSnapshot, ...],
) -> tuple[str, ...]:
    """Render exact modeled self-beliefs with active aggregate annotations."""

    observer_name = identity_context.names_by_seat[identity_context.observer_seat]
    rows: list[str] = [f"Perspective: {observer_name}"]
    modeled = telemetry.modeled_self_beliefs
    notes = modeled.card_notes
    for hand in authority_hands:
        if not bool(modeled.player_valid[hand.seat]):
            continue
        rows.extend(("", f"Hand: {hand.player_name}", ""))
        physical_by_slot = {card.slot: card.physical_identity for card in hand.cards}
        for slot, valid in enumerate(notes.valid[hand.seat]):
            if not bool(valid):
                continue
            rows.append(f"Card {slot} ({physical_by_slot[slot]}):")
            rows.append(
                "  Belief: "
                + _identity_possibilities(
                    int(notes.candidate_identity_mask[hand.seat, slot])
                )
            )
            masks = [
                int(getattr(notes, field)[hand.seat, slot])
                for _label, field in _CARD_ANNOTATIONS
            ]
            specific_play = masks[1] | masks[2]
            if masks[0] & ~specific_play == 0:
                masks[0] = 0
            play_save_coverage = masks[0] | masks[1] | masks[2]
            play_save_coverage |= masks[3] | masks[4] | masks[5]
            if masks[8] & ~play_save_coverage == 0:
                masks[8] = 0
            for (label, _field), mask in zip(
                _CARD_ANNOTATIONS,
                masks,
                strict=True,
            ):
                if mask:
                    rows.append(f"  {label}: {_identity_possibilities(mask)}")
    return tuple(rows)


def _rate_record(numerator: int, denominator: int) -> dict[str, int | float | None]:
    """Return one derived rate with its explicit source counts."""

    return {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": None if denominator == 0 else numerator / denominator,
    }


def _profile_rate_records(
    telemetry: HSMProfileTelemetry,
) -> dict[str, dict[str, int | float | None]]:
    """Derive every published HSM performance rate from same-run counters."""

    program = telemetry.program
    search = telemetry.search
    cache_requests = int(search.completed_state_reuses) + int(search.cache_misses)
    return {
        "pruning": _rate_record(
            int(program.pruned_decisions),
            int(program.represented_decisions),
        ),
        "contradiction": _rate_record(
            int(search.immediately_inconsistent_choices),
            int(search.decision_choice_attempts),
        ),
        "semantic_cell_survival": _rate_record(
            int(search.semantic_cells_verified),
            int(search.semantic_cells_attempted),
        ),
        "cache_reuse": _rate_record(
            int(search.completed_state_reuses),
            cache_requests,
        ),
    }


def _format_rate(label: str, record: dict[str, int | float | None]) -> str:
    """Render a rate without hiding its counts or zero denominator."""

    numerator = int(record["numerator"])
    denominator = int(record["denominator"])
    value = record["value"]
    rendered = "n/a" if value is None else f"{float(value):.1%}"
    return f"{label}: {rendered} ({numerator}/{denominator})"


def _technical_telemetry_rows(
    telemetry: HSMProfileTelemetry,
    *,
    include_decisions: bool,
) -> tuple[str, ...]:
    """Translate all same-run work measurements into plain English."""

    program = telemetry.program
    search = telemetry.search
    overflowed = [
        _PROFILE_COUNTER_LIMIT_LABELS[counter]
        for counter in HSMProfileCounter
        if bool(search.counter_overflow[int(counter)])
    ]
    overflow_label = "none" if not overflowed else ", ".join(overflowed)
    mistaken_rows = [
        str(int(telemetry.mistaken_actions.transition_index[row]) + 1)
        for row, valid in enumerate(telemetry.mistaken_actions.valid)
        if bool(valid)
    ]
    mistaken_label = "none" if not mistaken_rows else ", ".join(mistaken_rows)
    rates = _profile_rate_records(telemetry)
    return (
        "HSM SEARCH",
        "──────────",
        (
            "Past actor viewpoints reconstructed: "
            f"{int(telemetry.historical_actor_frames)}"
        ),
        (
            "Independent calculations from the observer's viewpoint: "
            f"{int(telemetry.independent_outer_perspective_evaluations)}"
        ),
        f"Past decision points reconstructed: {int(program.historical_roots)}",
        f"Current decision points reconstructed: {int(program.current_roots)}",
        f"Possible rule checks prepared: {int(program.rule_candidates)}",
        f"Planned play sequences represented: {int(program.connections)}",
        f"Expected responses represented: {int(program.obligations)}",
        f"Uncertain choices represented: {int(program.represented_decisions)}",
        ("Uncertain choices explored: " f"{int(program.relevant_search_decisions)}"),
        f"Choices proved irrelevant: {int(program.pruned_decisions)}",
        _format_rate("Pruning rate", rates["pruning"]),
        ("Exact solver invocations: " f"{int(search.exact_solver_invocations)}"),
        (
            "Passes used to recheck proven past mistakes: "
            f"{int(search.mistaken_action_fixed_point_passes)}"
        ),
        (
            "Grouped past-turn calculations: "
            f"{int(search.historical_multi_root_solver_invocations)}"
        ),
        f"Past decision points checked: {int(search.historical_roots_evaluated)}",
        f"Possible values tried: {int(search.decision_choice_attempts)}",
        (
            "Values rejected immediately as contradictory: "
            f"{int(search.immediately_inconsistent_choices)}"
        ),
        _format_rate("Contradiction rate", rates["contradiction"]),
        f"Completed remaining search paths: {int(search.completed_residuals)}",
        f"Possible explanations retained: {int(search.retained_interpretations)}",
        "",
        "HSM CARD FEASIBILITY",
        "────────────────────",
        f"Rule-and-card combinations tried: {int(search.semantic_cells_attempted)}",
        f"Rule-and-card combinations proved possible: {int(search.semantic_cells_verified)}",
        _format_rate(
            "Semantic-cell survival rate",
            rates["semantic_cell_survival"],
        ),
        f"Observer-belief calculations: {int(search.knowledge_frame_solves)}",
        f"Card-count constraint passes run: {int(search.cardinality_passes_executed)}",
        (
            "Incident card-count constraints processed: "
            f"{int(telemetry.local_propagation_steps)}"
        ),
        f"Card-count constraint passes avoided: {int(search.cardinality_passes_avoided)}",
        f"Card-matching questions asked: {int(search.matching_requests)}",
        f"Complete card-matching traversals: {int(search.matching_traversals)}",
        "",
        "HSM REUSE",
        "─────────",
        f"Completed calculations reused: {int(search.completed_state_reuses)}",
        f"Reusable-result lookups missed: {int(search.cache_misses)}",
        _format_rate("Cache reuse rate", rates["cache_reuse"]),
        f"Full recalculations after storage filled: {int(search.cache_fallbacks)}",
        f"Counts that reached their storage limit: {overflow_label}",
        "",
        "RESULT ACCOUNTING",
        "─────────────────",
        f"Past actions proven mistaken: {mistaken_label}",
        (
            "How results are established: an action follows only when every "
            "remaining explanation agrees; one violating explanation is "
            "enough to establish a violation."
        ),
        (
            "Correlated explanation tables retained: 0 "
            "(the compact report keeps aggregate possibilities only)"
        ),
        *(_format_decision_ledger(telemetry) if include_decisions else ()),
    )
