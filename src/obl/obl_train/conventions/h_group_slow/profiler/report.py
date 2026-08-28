"""Own the canonical host report and failure-atomic construction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from llm_hanabi.game_seed_contract import GAME_SEED_CONTRACT_VERSION

from .boundary_catalogue import BoundaryCatalogueInspectionConfig
from .configuration import SharedCommandOptions
from .host import PLAYER_NAMES

STRUCTURED_RESULT_SCHEMA_VERSION = 5
REPORT_TIMING_KEYS = (
    "initialization",
    "replay",
    "catalogue_dispatch",
    "catalogue_synchronization",
    "host_projection",
    "rendering",
    "whole_command",
)


@dataclass(frozen=True)
class BoundaryCatalogueSuccess:
    """All rich facts from one successful Boundary Catalogue Inspection."""

    coordinates: dict[str, Any]
    played_actions: tuple[int, ...]
    turn_order: tuple[str, ...]
    players: tuple[dict[str, Any], ...]
    game_rows: tuple[str, ...]
    authority: dict[str, Any]
    beliefs: tuple[dict[str, Any], ...]
    classifications: tuple[dict[str, Any], ...]
    summary: dict[str, Any]
    calculation: dict[str, Any]
    timings: dict[str, float | None]
    transfer: dict[str, int]
    replay: dict[str, int]
    catalogue: dict[str, int]
    resources: dict[str, Any]
    terminal: dict[str, Any]
    search_choices: dict[str, Any] | None


@dataclass(frozen=True)
class BoundaryCatalogueFailure:
    """Boundary failure evidence with no partial semantic result."""

    code: str
    message: str
    coordinates: dict[str, Any]
    timings: dict[str, float | None]
    execution: dict[str, int]
    resources: dict[str, Any]
    terminal: dict[str, Any]


@dataclass(frozen=True)
class BoundaryCatalogueReport:
    """The boundary-owned rich result projected to text and versioned JSON."""

    schema_version: int
    outcome: BoundaryCatalogueSuccess | BoundaryCatalogueFailure

    @property
    def success(self) -> bool:
        """Return whether this report contains a complete success outcome."""

        return isinstance(self.outcome, BoundaryCatalogueSuccess)


# Private aliases preserve unchanged helpers while naming canonical owners.
SuccessReport = BoundaryCatalogueSuccess
FailureReport = BoundaryCatalogueFailure
ProfilerReport = BoundaryCatalogueReport


def _coordinates(config: BoundaryCatalogueInspectionConfig) -> dict[str, Any]:
    return {
        "run_seed": config.run_seed,
        "game_index": config.game_index,
        "game_seed": config.game_seed,
        "game_seed_contract_version": GAME_SEED_CONTRACT_VERSION,
        "replay_boundary": config.replay_boundary,
        "num_players": config.num_players,
    }


def _process_resources(shared: SharedCommandOptions, result: Any) -> dict[str, Any]:
    evidence = getattr(result, "evidence", None)
    observations = getattr(result, "phase_observations", ())
    return {
        "timeout_seconds": shared.timeout_seconds,
        "heartbeat_interval_seconds": shared.heartbeat_interval_seconds,
        "sample_interval_seconds": shared.sample_interval_seconds,
        "termination_grace_seconds": shared.termination_grace_seconds,
        "sampled_rss_bytes": int(getattr(result, "peak_memory_bytes", 0)),
        "rss_measurement": "sampled_summed_process_tree",
        "is_hard_peak_ceiling": False,
        "sampled_process_count": int(getattr(result, "peak_process_count", 0)),
        "maximum_sample_lateness_seconds": float(
            getattr(evidence, "maximum_sample_lateness_seconds", 0.0)
        ),
        "supervisor_cpu_seconds": float(
            getattr(evidence, "supervisor_cpu_seconds", 0.0)
        ),
        "cleanup_elapsed_seconds": float(
            getattr(evidence, "cleanup_elapsed_seconds", 0.0)
        ),
        "stream_capture_limit_bytes": int(
            getattr(evidence, "stream_capture_limit_bytes", 0)
        ),
        "captured_stdout_bytes": int(getattr(evidence, "captured_stdout_bytes", 0)),
        "captured_stderr_bytes": int(getattr(evidence, "captured_stderr_bytes", 0)),
        "supervision_elapsed_seconds": float(getattr(result, "elapsed_seconds", 0.0)),
        "phase_observations": [
            {
                "phase": observation.phase.value,
                "elapsed_seconds": observation.elapsed_seconds,
                "sampled_rss_bytes": observation.peak_memory_bytes,
                "sampled_process_count": observation.peak_process_count,
                "sample_count": observation.sample_count,
            }
            for observation in observations
        ],
    }


def _terminal_evidence(result: Any) -> dict[str, Any]:
    failure_kind = getattr(result, "failure_kind", None)
    return {
        "worker_exit_code": int(getattr(result, "worker_exit_code", -1)),
        "phases": [phase.value for phase in getattr(result, "phases", ())],
        "failure_kind": None if failure_kind is None else failure_kind.value,
        "cleanup_actions": list(getattr(result, "termination_actions", ())),
        "cleanup_succeeded": bool(getattr(result, "cleanup_succeeded", False)),
    }


def _timings(host: dict[str, Any], result: Any) -> dict[str, float | None]:
    raw = host.get("timings", {})
    worker_timings = raw if isinstance(raw, dict) else {}
    timings = {
        key: (None if worker_timings.get(key) is None else float(worker_timings[key]))
        for key in REPORT_TIMING_KEYS
        if key != "whole_command"
    }
    timings["whole_command"] = float(getattr(result, "elapsed_seconds", 0.0))
    return timings


def _required_mapping(host: dict[str, Any], name: str) -> dict[str, Any]:
    value = host.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"worker host result has malformed {name}")
    return value


def _required_rows(host: dict[str, Any], name: str) -> tuple[dict[str, Any], ...]:
    value = host.get(name)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"worker host result has malformed {name}")
    return tuple(value)


def _required_row_fields(
    row: dict[str, Any],
    *,
    owner: str,
    required: tuple[str, ...],
) -> None:
    """Reject an incomplete host row before either projection consumes it."""

    missing = set(required) - set(row)
    if missing:
        raise ValueError(
            f"worker host result has malformed {owner}: missing "
            + ", ".join(sorted(missing))
        )


def _validated_semantic_rows(
    host: dict[str, Any],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Validate only the host-row shape required by canonical projections."""

    classifications = _required_rows(host, "classifications")
    for action in classifications:
        _required_row_fields(
            action,
            owner="classification",
            required=(
                "action_id",
                "description",
                "follows",
                "violates",
                "explanations",
                "relationships",
            ),
        )
        if (
            not isinstance(action["action_id"], int)
            or isinstance(action["action_id"], bool)
            or not isinstance(action["description"], str)
            or not isinstance(action["follows"], bool)
            or not isinstance(action["violates"], bool)
            or not isinstance(action["explanations"], list)
            or not isinstance(action["relationships"], list)
        ):
            raise ValueError("worker host result has malformed classification")
        for explanation in action["explanations"]:
            if not isinstance(explanation, dict):
                raise ValueError("worker host result has malformed explanation")
            _required_row_fields(
                explanation,
                owner="explanation",
                required=("heading", "facts"),
            )
            if not isinstance(explanation["heading"], str) or not isinstance(
                explanation["facts"], list
            ):
                raise ValueError("worker host result has malformed explanation")
            for fact in explanation["facts"]:
                if not isinstance(fact, dict) or not isinstance(fact.get("label"), str):
                    raise ValueError(
                        "worker host result has malformed explanation fact"
                    )

    beliefs = _required_rows(host, "beliefs")
    for belief in beliefs:
        _required_row_fields(
            belief,
            owner="belief",
            required=("seat", "hand_slot", "possibilities", "explanations"),
        )
        if (
            not isinstance(belief["seat"], int)
            or isinstance(belief["seat"], bool)
            or not isinstance(belief["hand_slot"], int)
            or isinstance(belief["hand_slot"], bool)
            or not isinstance(belief["possibilities"], str)
            or not isinstance(belief["explanations"], list)
        ):
            raise ValueError("worker host result has malformed belief")
        for explanation in belief["explanations"]:
            if (
                not isinstance(explanation, dict)
                or not isinstance(explanation.get("label"), str)
                or not isinstance(explanation.get("possibilities"), str)
            ):
                raise ValueError("worker host result has malformed belief explanation")
    return classifications, beliefs


def _validated_search_choices(host: dict[str, Any]) -> dict[str, Any] | None:
    """Accept one bounded fixed-shape search ledger or no optional detail."""

    search_choices = host.get("search_choices")
    if search_choices is None:
        return None
    if not isinstance(search_choices, dict):
        raise ValueError("worker host result has malformed search choices")
    aligned = tuple(
        search_choices.get(name) for name in ("valid", "decision_index", "action_id")
    )
    if not all(isinstance(values, list) for values in aligned):
        raise ValueError("worker host result has malformed search choices")
    if len({len(values) for values in aligned}) != 1:
        raise ValueError("worker host result has malformed search choices")
    return search_choices


def _success_report(
    config: BoundaryCatalogueInspectionConfig,
    shared: SharedCommandOptions,
    result: Any,
    host: dict[str, Any],
) -> SuccessReport:
    """Construct a complete success without re-running or reclassifying HSM."""

    names = host.get("names_by_seat")
    roster = host.get("roster_player_by_seat")
    if (
        not isinstance(names, list)
        or not isinstance(roster, list)
        or len(names) != config.num_players
        or len(roster) != config.num_players
    ):
        raise ValueError("worker host result has malformed player coordinates")
    classifications, beliefs = _validated_semantic_rows(host)
    coordinates = _coordinates(config)
    coordinates.update(
        {
            "observer_player": int(host["observer_seat"]),
            "current_player": int(host["acting_seat"]),
        }
    )
    search_choices = _validated_search_choices(host)
    return SuccessReport(
        coordinates=coordinates,
        played_actions=tuple(config.preset_action_ids or ()),
        turn_order=PLAYER_NAMES[: config.num_players],
        players=tuple(
            {
                "name": str(names[seat]),
                "seat": seat,
                "roster_player": int(roster[seat]),
            }
            for seat in range(config.num_players)
        ),
        game_rows=tuple(str(row) for row in host.get("game_rows", ())),
        authority=_required_mapping(host, "authority"),
        beliefs=beliefs,
        classifications=classifications,
        summary={
            "replay_boundary": config.replay_boundary,
            "legal_action_count": len(classifications),
            "follow_count": sum(
                bool(action.get("follows")) for action in classifications
            ),
            "violation_count": sum(
                bool(action.get("violates")) for action in classifications
            ),
        },
        calculation={
            "plan": _required_mapping(host, "plan"),
            "search": _required_mapping(host, "search"),
            "rates": _required_mapping(host, "rates"),
            "capacity": _required_mapping(host, "capacity"),
        },
        timings=_timings(host, result),
        transfer={
            "host_snapshot_count": 1,
            "host_transfer_bytes": int(host.get("host_transfer_bytes", 0)),
            "xla_result_bytes": int(host.get("xla_result_bytes", 0)),
        },
        replay={
            "device_dispatches": int(host.get("replay_device_dispatches", 0)),
            "canonical_transitions": int(host.get("canonical_transitions", 0)),
            "convention_evaluations": 0,
        },
        catalogue={
            "device_dispatches": int(host.get("catalogue_device_dispatches", 0))
        },
        resources=_process_resources(shared, result),
        terminal=_terminal_evidence(result),
        search_choices=search_choices,
    )


def _failure_report(
    config: BoundaryCatalogueInspectionConfig,
    shared: SharedCommandOptions,
    result: Any,
    *,
    code: str,
    message: str,
    host_failure: dict[str, Any] | None = None,
) -> FailureReport:
    host_failure = {} if host_failure is None else host_failure
    execution = host_failure.get("execution", {})
    if not isinstance(execution, dict):
        execution = {}
    return FailureReport(
        code=code,
        message=_public_failure_message(code, message),
        coordinates=_coordinates(config),
        timings=_timings(host_failure, result),
        execution={
            "compiled_action_local_plans": int(
                execution.get("compiled_action_local_plans", 0)
            ),
            "step_executions": int(execution.get("step_executions", 0)),
            "earlier_hsm_evaluations": int(execution.get("earlier_hsm_evaluations", 0)),
            "target_hsm_evaluations": int(execution.get("target_hsm_evaluations", 0)),
        },
        resources=_process_resources(shared, result),
        terminal=_terminal_evidence(result),
    )


def _public_failure_message(code: str, message: str) -> str:
    """Translate private transport diagnostics into bounded reader language."""

    if code != "MALFORMED_PROTOCOL":
        return message
    if "size bound" in message:
        return "A progress update exceeded its safe size limit."
    if "framing is not recognized" in message:
        return "A progress update's framing was not recognized."
    if "malformed JSON" in message or "malformed protocol payload" in message:
        return "A bounded progress-update payload could not be decoded."
    if "complete phase sequence" in message:
        return "The completed run skipped one or more progress steps."
    if "repeated its terminal result" in message:
        return "The calculation sent more than one final progress update."
    if "phase" in message:
        return "The progress steps arrived in an invalid order."
    return "A progress update could not be read safely."


def build_report(
    config: BoundaryCatalogueInspectionConfig,
    shared: SharedCommandOptions,
    result: Any,
) -> ProfilerReport:
    """Combine one worker host result with authoritative process evidence."""

    if result.success:
        host = getattr(result, "host_result", None)
        if isinstance(host, dict):
            try:
                outcome: SuccessReport | FailureReport = _success_report(
                    config, shared, result, host
                )
            except (KeyError, TypeError, ValueError):
                outcome = _failure_report(
                    config,
                    shared,
                    result,
                    code="MALFORMED_HOST_RESULT",
                    message="The calculation result could not be accepted.",
                )
        else:
            outcome = _failure_report(
                config,
                shared,
                result,
                code="MALFORMED_HOST_RESULT",
                message="The calculation result could not be accepted.",
            )
    else:
        host_failure = getattr(result, "host_failure", None)
        if isinstance(host_failure, dict) and host_failure:
            code = str(host_failure.get("code", "WORKER_FAILURE"))
            message = str(
                host_failure.get("message", "The calculation did not complete.")
            )
        else:
            host_failure = None
            code = str(getattr(result, "failure_code", "WORKER_FAILURE"))
            message = str(
                getattr(result, "failure_message", "The calculation did not complete.")
            )
        outcome = _failure_report(
            config,
            shared,
            result,
            code=code,
            message=message,
            host_failure=host_failure,
        )
    return ProfilerReport(
        schema_version=STRUCTURED_RESULT_SCHEMA_VERSION,
        outcome=outcome,
    )


def with_projection_timings(
    report: ProfilerReport,
    *,
    rendering_seconds: float,
    whole_command_seconds: float,
) -> ProfilerReport:
    """Finalize timing facts before either final projection is published."""

    timings = dict(report.outcome.timings)
    timings["rendering"] = max(0.0, rendering_seconds)
    timings["whole_command"] = max(0.0, whole_command_seconds)
    return replace(report, outcome=replace(report.outcome, timings=timings))


build_boundary_catalogue_report = build_report
with_boundary_catalogue_projection_timings = with_projection_timings
