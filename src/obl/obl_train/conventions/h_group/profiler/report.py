"""Project synchronized profiler data into one human-readable report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
)

from ..contract import (
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
)
from .catalogue import (
    _PROFILE_COUNTER_LIMIT_LABELS,
    _action_catalogue_rows,
    _card_belief_rows,
    _render_seconds,
    _technical_telemetry_rows,
)
from .run import ProfileConfig

if TYPE_CHECKING:
    from .inspection import _ProfileStepState

_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")

@dataclass(frozen=True)
class _IdentityContext:
    """Host-side player identities indexed by physical HSM Seat ID."""

    names_by_seat: tuple[str, ...]
    roster_player_by_seat: tuple[int, ...]
    observer_seat: int
    acting_seat: int

    def label(self, seat: int) -> str:
        """Return a coordinate-explicit identity label for one Seat ID."""

        return (
            f"{self.names_by_seat[seat]} — seat {seat} — "
            f"Player {self.roster_player_by_seat[seat]}"
        )


@dataclass(frozen=True)
class _AuthorityCardSnapshot:
    """Display-only Physical Truth Overlay for one HSM Hand Slot."""

    slot: int
    physical_identity: str


@dataclass(frozen=True)
class _AuthorityHandSnapshot:
    """Display-only Physical Truth Overlay for one named Seat ID."""

    player_name: str
    seat: int
    cards: tuple[_AuthorityCardSnapshot, ...]

def _format_production_success_report(
    config: ProfileConfig,
    *,
    identity_context: _IdentityContext,
    timings: dict[str, float | None],
    telemetry: HSMProfileTelemetry | None = None,
    game_rows: tuple[str, ...] = (),
    authority_hands: tuple[_AuthorityHandSnapshot, ...] = (),
    replay_device_dispatches: int = 1,
    canonical_transitions: int | None = None,
    host_transfer_bytes: int = 0,
    xla_result_bytes: int = 0,
) -> str:
    """Render one human-first report with a complete technical appendix."""

    played_actions = (
        "none"
        if not config.preset_action_ids
        else ", ".join(str(action_id) for action_id in config.preset_action_ids)
    )
    observer_label = identity_context.label(identity_context.observer_seat)
    actor_label = identity_context.label(identity_context.acting_seat)
    turn_order = " → ".join(_PLAYER_NAMES[: config.num_players])
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: completed successfully",
            f"Reproducible run number: {config.run_seed}",
            f"Game number within the run: {config.game_index}",
            f"Reproducible game number: {config.game_seed}",
            f"Played actions: {played_actions}",
            f"Inspected state: boundary {config.replay_boundary}",
            f"Players: {config.num_players}",
            f"Observer: {observer_label}",
            f"Acting now: {actor_label}",
            f"Turn order: {turn_order}",
            "",
            "GAME STATE",
            "──────────",
            *game_rows,
            "",
            "HSM CARD BELIEFS",
            "────────────────",
            *(
                _card_belief_rows(
                    telemetry,
                    identity_context=identity_context,
                    authority_hands=authority_hands,
                )
                if telemetry is not None
                else ("Card beliefs were not available.",)
            ),
            "",
            "ACTIONS",
            "───────",
            f"Actor: {identity_context.names_by_seat[identity_context.acting_seat]}",
            "",
            *(
                _action_catalogue_rows(
                    telemetry,
                    acting_seat=identity_context.acting_seat,
                    num_players=config.num_players,
                    player_names_by_seat=identity_context.names_by_seat,
                    authority_hands=authority_hands,
                )
                if telemetry is not None
                else ()
            ),
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            "Games profiled: 1",
            "Action storage: fixed size",
            "Compiled step programs built: 2",
            f"Game steps run: {config.replay_boundary}",
            f"Replay device dispatches: {replay_device_dispatches}",
            (
                "Canonical archive transitions recorded: "
                f"{config.replay_boundary if canonical_transitions is None else canonical_transitions}"
            ),
            "Boundary environment steps run: 0",
            "Earlier turns analyzed for conventions: 0",
            "Boundary action catalogues analyzed for conventions: 1",
            "Preset replay implementation: one canonical raw-authority scan",
            "Bulk synchronized host snapshots: 1",
            f"Host transfer: {host_transfer_bytes} bytes",
            f"XLA catalogue result: {xla_result_bytes} bytes",
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Initialization: {_render_seconds(timings.get('initialization'))}",
            f"Replay: {_render_seconds(timings.get('replay'))}",
            (
                "Catalogue dispatch: "
                f"{_render_seconds(timings.get('catalogue_dispatch'))}"
            ),
            (
                "Catalogue synchronization: "
                f"{_render_seconds(timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {_render_seconds(timings.get('host_projection'))}",
            f"Rendering: {_render_seconds(timings.get('rendering'))}",
            *(
                ()
                if telemetry is None
                else (
                    "",
                    *_technical_telemetry_rows(
                        telemetry,
                        include_decisions=config.hsm_detail == "decisions",
                    ),
                )
            ),
            "",
        )
    )


def _format_production_failure_report(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None] | None = None,
    executable_compilations: int = 2,
    step_executions: int = 0,
    earlier_hsm_evaluations: int = 0,
    target_hsm_evaluations: int = 0,
    telemetry: HSMProfileTelemetry | None = None,
) -> str:
    """Render one complete failure without partial semantic output."""

    failure_labels = {
        "TRAVERSAL_ILLEGAL_ACTION": "An earlier action was not legal",
        "EARLY_TERMINAL": "The game ended before the requested turn",
        "ARCHIVE_REPLAY": "The requested history could not be reconstructed",
        "HSM_INVOCATION_COUNT": "The convention calculation ran an unexpected number of times",
        "HSM_EVALUATION": "Convention calculation failed",
    }
    timing_rows = (
        ()
        if timings is None
        else (
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Initialization: {_render_seconds(timings.get('initialization'))}",
            f"Replay: {_render_seconds(timings.get('replay'))}",
            f"Catalogue dispatch: {_render_seconds(timings.get('catalogue_dispatch'))}",
            (
                "Catalogue synchronization: "
                f"{_render_seconds(timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {_render_seconds(timings.get('host_projection'))}",
            f"Rendering: {_render_seconds(timings.get('rendering'))}",
        )
    )
    partial_rows: tuple[str, ...] = ()
    if telemetry is not None:
        phase_value = int(telemetry.failure_phase)
        category_value = int(telemetry.failure_category)
        phase_labels = {
            HSMEvaluationPhase.ARCHIVE_PROJECTION: "building the observer's view",
            HSMEvaluationPhase.SEMANTIC_COMPILATION: "preparing possible convention meanings",
            HSMEvaluationPhase.EXACT_SOLVING: "checking every remaining possibility",
            HSMEvaluationPhase.RESULT_PROJECTION: "building the final action results",
        }
        category_labels = {
            HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE: (
                "The observer's available evidence contradicts itself."
            ),
            HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE: (
                "No complete convention explanation fits the available evidence."
            ),
        }
        try:
            phase = phase_labels[HSMEvaluationPhase(phase_value)]
        except ValueError:
            phase = "an unrecognized calculation step"
        try:
            category = category_labels[HSMEvaluationFailureCategory(category_value)]
        except ValueError:
            category = "The calculation reported an unrecognized failure."
        overflowed = [
            _PROFILE_COUNTER_LIMIT_LABELS[counter]
            for counter in HSMProfileCounter
            if bool(telemetry.search.counter_overflow[int(counter)])
        ]
        partial_rows = (
            "",
            "PARTIAL CALCULATION WORK",
            "────────────────────────",
            f"The calculation stopped while: {phase}",
            f"Why no result was published: {category}",
            "Card beliefs and action results published: no",
            (
                "Possible values tried before the failure: "
                f"{int(telemetry.search.decision_choice_attempts)}"
            ),
            (
                "Completed search paths before the failure: "
                f"{int(telemetry.search.completed_residuals)}"
            ),
            (
                "Counts that reached their storage limit: "
                + ("none" if not overflowed else ", ".join(overflowed))
            ),
        )
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: could not complete",
            f"Reproducible run number: {config.run_seed}",
            f"Game number within the run: {config.game_index}",
            f"Reproducible game number: {config.game_seed}",
            f"Requested action count: {config.replay_boundary}",
            "",
            "WHAT HAPPENED",
            "─────────────",
            failure_labels.get(failure, "The profiler could not complete"),
            f"Explanation: {message}",
            "No partial card belief or action result was published.",
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            f"Compiled step programs built: {executable_compilations}",
            f"Game steps run: {step_executions}",
            f"Earlier turns analyzed for conventions: {earlier_hsm_evaluations}",
            (
                "Boundary action catalogues analyzed for conventions: "
                f"{target_hsm_evaluations}"
            ),
            *timing_rows,
            *partial_rows,
            "",
        )
    )


def _compact_authority_game_rows(
    environment: Any,
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    identity_context: _IdentityContext,
) -> tuple[str, ...]:
    """Materialize the synchronized, unchanged JAXMARL authority state."""

    authority_state = profile_state.authority_state
    authority_turn = int(authority_state.turn)
    if authority_turn != config.replay_boundary:
        raise AssertionError(
            "synchronized authority turn does not match the Replay Boundary"
        )
    return format_profiler_game_state(
        environment,
        authority_state,
        turn=authority_turn,
        player_names=identity_context.names_by_seat,
    )


def _authority_hand_snapshot(
    environment: Any,
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    identity_context: _IdentityContext,
) -> tuple[_AuthorityHandSnapshot, ...]:
    """Materialize display-only physical truth by Seat ID and HSM Hand Slot."""

    authority_state = profile_state.authority_state
    hands = np.asarray(authority_state.player_hands)
    return tuple(
        _AuthorityHandSnapshot(
            player_name=identity_context.names_by_seat[seat],
            seat=seat,
            cards=tuple(
                _AuthorityCardSnapshot(
                    slot=slot,
                    physical_identity=format_card_identity(
                        environment,
                        hands[seat, slot],
                    ),
                )
                for slot in range(int(environment.hand_size))
            ),
        )
        for seat in range(config.num_players)
    )


def _identity_context(
    profile_state: _ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
) -> _IdentityContext:
    """Materialize the shared host-side identity coordinates for the report."""

    authority_state = profile_state.authority_state
    first_seat = int(telemetry.game_state.first_player)
    names_by_seat = [""] * config.num_players
    for offset in range(config.num_players):
        seat = (first_seat + offset) % config.num_players
        names_by_seat[seat] = _PLAYER_NAMES[offset]
    return _IdentityContext(
        names_by_seat=tuple(names_by_seat),
        roster_player_by_seat=tuple(
            int(authority_state.seat_order[seat]) for seat in range(config.num_players)
        ),
        observer_seat=int(telemetry.outer_observer_seat),
        acting_seat=int(telemetry.game_state.current_player),
    )
