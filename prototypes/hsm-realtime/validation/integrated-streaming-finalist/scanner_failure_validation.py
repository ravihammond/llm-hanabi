"""Failure-envelope and partial-checkpoint validation for the scanner."""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Mapping


def _require(condition: object, message: str) -> None:
    """Raise a stable validation error when one relationship is false."""

    if not condition:
        raise ValueError(message)


def validate_json_tree(value: object) -> None:
    """Require an acyclic tree containing only JSON-native values."""

    active: set[int] = set()

    def visit(item: object, depth: int) -> None:
        if depth > 128:
            raise ValueError("JSON evidence nesting exceeds the bounded depth")
        if item is None or type(item) in (bool, int, float, str):
            return
        if not isinstance(item, (dict, list)):
            raise ValueError("evidence contains a non-JSON value")
        marker = id(item)
        if marker in active:
            raise ValueError("evidence contains a self-referential JSON payload")
        active.add(marker)
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("evidence object keys must be strings")
            for child in item.values():
                visit(child, depth + 1)
        else:
            for child in item:
                visit(child, depth + 1)
        active.remove(marker)

    visit(value, 0)


def _coordinate(value: object, *, selected: bool) -> tuple[str, int, int, int | None]:
    """Validate and normalize one persisted progress coordinate."""

    required = {"kind", "seed", "boundary"}
    if selected:
        required.add("selected_action_id")
    _require(isinstance(value, dict) and set(value) == required, "progress coordinate shape")
    kind, seed, boundary = value["kind"], value["seed"], value["boundary"]
    action = value.get("selected_action_id")
    _require(kind in {"preset", "max"}, "progress coordinate corpus kind")
    _require(type(seed) is int and seed >= 0, "progress coordinate seed")
    _require(type(boundary) is int and boundary >= 0, "progress coordinate boundary")
    if selected:
        _require(type(action) is int and 0 <= action < 48, "progress coordinate action")
    return kind, seed, boundary, action


def _validate_coordinate_lists(progress: Mapping) -> None:
    """Validate every coordinate value, not only list uniqueness."""

    alternatives = progress["completed_legal_alternative_coordinates"]
    boundaries = progress["completed_boundary_coordinates"]
    alt_keys = [_coordinate(value, selected=True) for value in alternatives]
    boundary_keys = [_coordinate(value, selected=False) for value in boundaries]
    _require(len(alt_keys) == len(set(alt_keys)), "duplicate alternative coordinate")
    _require(len(boundary_keys) == len(set(boundary_keys)), "duplicate boundary coordinate")
    event = progress.get("event")
    if event is None:
        _require("coordinate" not in progress, "coordinate exists without an event")
    elif event == "legal_alternative_complete":
        _require(bool(alternatives), "alternative event has no completed coordinate")
        _coordinate(progress.get("coordinate"), selected=True)
    elif event == "boundary_accepted":
        _require(bool(boundaries), "boundary event has no completed coordinate")
        _coordinate(progress.get("coordinate"), selected=False)
    else:
        raise ValueError("unknown progress event")


def _transition_actions(contract, transitions: object, validate_transition: Callable) -> list[int]:
    """Validate complete retained transitions and return their archived actions."""

    _require(isinstance(transitions, list), "accepted transitions must be a list")
    actions = []
    for boundary, transition in enumerate(transitions):
        _require(isinstance(transition, dict) and transition, "empty accepted transition")
        acceptance = transition.get("acceptance")
        action = acceptance.get("archived_action_id") if isinstance(acceptance, dict) else None
        _require(type(action) is int and 0 <= action < 48, "partial archived action")
        validate_transition(contract, transition, boundary, action)
        actions.append(action)
    return actions


def _validate_prior_turns(
    contract,
    partial: Mapping,
    actions: list[int],
    transitions: list[Mapping],
    validate_turn: Callable,
) -> list[Mapping]:
    """Validate every retained full turn against its accepted transition."""

    turns = partial.get("prior_inspected_turns")
    _require(isinstance(turns, list), "prior inspected turns must be a list")
    _require(
        partial.get("completed_inspected_turn_count") == len(turns),
        "partial inspected-turn count mismatch",
    )
    boundaries = []
    for turn in turns:
        _require(isinstance(turn, dict) and turn, "empty prior inspected turn")
        boundary = turn.get("boundary")
        _require(type(boundary) is int and 0 <= boundary < len(actions), "partial turn boundary")
        validate_turn(contract, turn, actions)
        selected = next(
            row for row in turn["alternatives"]
            if row["selected_action_id"] == turn["accepted_action_id"]
        )
        _require(
            transitions[boundary]["selected_evaluation"] == selected,
            "partial turn differs from accepted transition",
        )
        _require(
            transitions[boundary]["acceptance"]["acting_roster_player"]
            == turn["authority_certificate"]["acting_roster_player"],
            "partial transition roster player differs from certificate",
        )
        boundaries.append(boundary)
    _require(boundaries == sorted(set(boundaries)), "partial turn order or uniqueness")
    return turns


def _game_coordinate_projection(progress: Mapping, kind: str, seed: int, selected: bool):
    """Return coordinates belonging to the current partial game."""

    field = (
        "completed_legal_alternative_coordinates"
        if selected
        else "completed_boundary_coordinates"
    )
    return [
        value for value in progress[field]
        if value["kind"] == kind and value["seed"] == seed
    ]


def _validate_current_partial(contract, progress, partial, callbacks) -> None:
    """Validate a legal-alternative checkpoint down to rows and certificates."""

    validate_certificate, validate_row, validate_turn, validate_transition = callbacks
    required = {
        "prior_inspected_turns", "completed_inspected_turn_count",
        "accepted_transitions", "current_turn",
    }
    _require(set(partial) == required, "current partial checkpoint fields differ")
    coordinate = progress["coordinate"]
    kind, seed, boundary, action = _coordinate(coordinate, selected=True)
    transitions = partial["accepted_transitions"]
    actions = _transition_actions(contract, transitions, validate_transition)
    _require(boundary == len(actions), "current partial boundary is not chronological")
    _require(
        all(not item["acceptance"]["returned_episode"] for item in transitions),
        "current partial follows a terminal transition",
    )
    turns = _validate_prior_turns(
        contract, partial, actions, transitions, validate_turn
    )
    current = partial["current_turn"]
    current_fields = {
        "accepted_action_id", "authority_certificate", "legal_action_count",
        "completed_legal_alternatives", "pending_legal_alternatives", "rows",
    }
    _require(isinstance(current, dict) and set(current) == current_fields, "current turn fields")
    legal_ids, actor = validate_certificate(current["authority_certificate"], boundary)
    rows = current["rows"]
    completed = current["completed_legal_alternatives"]
    pending = current["pending_legal_alternatives"]
    _require(isinstance(rows, list) and rows, "current partial has no completed rows")
    _require(type(completed) is int and completed == len(rows), "current row count mismatch")
    _require(type(pending) is int and pending >= 0, "current pending-row count")
    _require(completed + pending == len(legal_ids), "current legal-row partition")
    _require(current["legal_action_count"] == len(legal_ids), "current legal count")
    _require(current["accepted_action_id"] in legal_ids, "current accepted action is not legal")
    row_ids = [row.get("selected_action_id") for row in rows if isinstance(row, dict)]
    _require(row_ids == legal_ids[:completed], "current rows are not the legal prefix")
    _require(action == row_ids[-1], "current event action differs from the last row")
    for row in rows:
        validate_row(contract, row, boundary, actor)
    _require(len({row["state_sha256"] for row in rows}) == 1, "current states diverge")
    _require(all(row["state_tree"] == rows[0]["state_tree"] for row in rows), "current state trees diverge")
    expected_alternatives = [
        {"kind": kind, "seed": seed, "boundary": turn["boundary"],
         "selected_action_id": row["selected_action_id"]}
        for turn in turns for row in turn["alternatives"]
    ] + [
        {"kind": kind, "seed": seed, "boundary": boundary,
         "selected_action_id": row["selected_action_id"]}
        for row in rows
    ]
    _require(
        _game_coordinate_projection(progress, kind, seed, True) == expected_alternatives,
        "current-game alternative coordinates differ from partial rows",
    )
    expected_boundaries = [
        {"kind": kind, "seed": seed, "boundary": index}
        for index in range(len(transitions))
    ]
    _require(
        _game_coordinate_projection(progress, kind, seed, False) == expected_boundaries,
        "current-game boundary coordinates differ from partial transitions",
    )


def _validate_boundary_partial(contract, progress, partial, callbacks) -> None:
    """Validate one accepted-boundary checkpoint down to full transitions."""

    _, _, validate_turn, validate_transition = callbacks
    required = {
        "executed_action_count", "corpus_action_count", "pending_action_count",
        "prior_inspected_turns", "completed_inspected_turn_count",
        "accepted_transitions",
    }
    _require(set(partial) == required, "boundary partial checkpoint fields differ")
    kind, seed, boundary, _ = _coordinate(progress["coordinate"], selected=False)
    transitions = partial["accepted_transitions"]
    actions = _transition_actions(contract, transitions, validate_transition)
    _require(actions and boundary == len(actions) - 1, "accepted boundary is not chronological")
    executed, total, pending = (
        partial["executed_action_count"], partial["corpus_action_count"],
        partial["pending_action_count"],
    )
    _require(
        all(type(value) is int and value >= 0 for value in (executed, total, pending)),
        "boundary action counters",
    )
    _require(executed == len(actions) and executed + pending == total, "boundary action partition")
    terminal = [
        item["acceptance"]["returned_episode"] for item in transitions
    ]
    _require(not any(terminal[:-1]), "boundary partial has an early terminal transition")
    _require(
        terminal[-1] is (pending == 0),
        "boundary partial terminal position differs from pending actions",
    )
    turns = _validate_prior_turns(
        contract, partial, actions, transitions, validate_turn
    )
    expected_alternatives = [
        {"kind": kind, "seed": seed, "boundary": turn["boundary"],
         "selected_action_id": row["selected_action_id"]}
        for turn in turns for row in turn["alternatives"]
    ]
    _require(
        _game_coordinate_projection(progress, kind, seed, True) == expected_alternatives,
        "boundary alternative coordinates differ from retained turns",
    )
    expected_boundaries = [
        {"kind": kind, "seed": seed, "boundary": index}
        for index in range(len(transitions))
    ]
    _require(
        _game_coordinate_projection(progress, kind, seed, False) == expected_boundaries,
        "boundary coordinates differ from retained transitions",
    )


def validate_checkpoint_semantics(contract, progress: Mapping, callbacks: tuple[Callable, ...]) -> None:
    """Validate acyclic progress coordinates and every retained partial object."""

    validate_json_tree(progress)
    _validate_coordinate_lists(progress)
    event, partial = progress.get("event"), progress.get("partial")
    if event is None:
        _require(partial is None, "partial checkpoint exists without an event")
    else:
        _require(isinstance(partial, dict) and partial, "event has no semantic partial")
        if event == "legal_alternative_complete":
            _validate_current_partial(contract, progress, partial, callbacks)
        elif event == "boundary_accepted":
            _validate_boundary_partial(contract, progress, partial, callbacks)
    completed = progress.get("completed_game_results")
    if completed is not None:
        _require(
            isinstance(completed, list)
            and all(isinstance(game, dict) and game for game in completed),
            "completed progress games are malformed",
        )


def _turn_coordinates(kind: str, seed: int, turns: list[Mapping]) -> list[dict]:
    """Project inspected turns to their persisted alternative coordinates."""

    return [
        {
            "kind": kind, "seed": seed, "boundary": turn["boundary"],
            "selected_action_id": row["selected_action_id"],
        }
        for turn in turns
        for row in turn["alternatives"]
    ]


def _boundary_coordinates(
    kind: str, seed: int, transitions: list[Mapping]
) -> list[dict]:
    """Project retained transitions to their persisted boundary coordinates."""

    return [
        {"kind": kind, "seed": seed, "boundary": boundary}
        for boundary in range(len(transitions))
    ]


def _completed_projections(games: list[Mapping]) -> tuple[list[dict], list[dict]]:
    """Project every fully validated completed game in request order."""

    alternatives, boundaries = [], []
    for game in games:
        kind, seed = game["kind"], game["seed"]
        alternatives.extend(_turn_coordinates(kind, seed, game["turns"]))
        boundaries.extend(
            _boundary_coordinates(kind, seed, game["accepted_transitions"])
        )
    return alternatives, boundaries


def _partial_projections(progress: Mapping) -> tuple[list[dict], list[dict]]:
    """Project one already validated active partial without filtering globals."""

    coordinate, partial = progress["coordinate"], progress["partial"]
    kind, seed = coordinate["kind"], coordinate["seed"]
    turns = partial["prior_inspected_turns"]
    alternatives = _turn_coordinates(kind, seed, turns)
    if progress["event"] == "legal_alternative_complete":
        boundary = coordinate["boundary"]
        alternatives.extend(
            {
                "kind": kind, "seed": seed, "boundary": boundary,
                "selected_action_id": row["selected_action_id"],
            }
            for row in partial["current_turn"]["rows"]
        )
    boundaries = _boundary_coordinates(
        kind, seed, partial["accepted_transitions"]
    )
    return alternatives, boundaries


def validate_relayed_checkpoint(
    contract,
    spec: Mapping,
    progress: Mapping,
    validate_game: Callable,
) -> None:
    """Bind relayed complete games and the retained partial to a signed request."""

    completed_value = progress.get("completed_game_results")
    completed = [] if completed_value is None else completed_value
    _require(isinstance(completed, list), "completed progress games are not a list")
    requested = spec["requested_games"]
    _require(len(completed) <= len(requested), "too many completed progress games")
    for game, expected in zip(completed, requested, strict=False):
        validate_game(contract, game, expected, spec)
    _require(
        progress["pending_game_count"] == len(requested) - len(completed),
        "pending/completed game partition differs from signed request",
    )
    alternatives, boundaries = _completed_projections(completed)
    event = progress.get("event")
    if event is None:
        _require(not completed, "completed games exist without a retained event")
    else:
        coordinate = progress["coordinate"]
        game_id = {"kind": coordinate["kind"], "seed": coordinate["seed"]}
        next_game = requested[len(completed)] if len(completed) < len(requested) else None
        last_game = requested[len(completed) - 1] if completed else None
        if game_id == next_game:
            partial_alternatives, partial_boundaries = _partial_projections(progress)
            alternatives.extend(partial_alternatives)
            boundaries.extend(partial_boundaries)
        else:
            _require(game_id == last_game, "partial game is outside signed request order")
            _require(
                event == "boundary_accepted",
                "completed-game partial is not its accepted terminal boundary",
            )
            transition_count = len(completed[-1]["accepted_transitions"])
            _require(
                coordinate["boundary"] == transition_count - 1,
                "completed-game partial is not at the terminal boundary",
            )
            game = completed[-1]
            expected_partial = {
                "executed_action_count": transition_count,
                "corpus_action_count": game["corpus_game"]["action_count"],
                "pending_action_count": 0,
                "prior_inspected_turns": game["turns"],
                "completed_inspected_turn_count": len(game["turns"]),
                "accepted_transitions": game["accepted_transitions"],
            }
            _require(
                progress["partial"] == expected_partial,
                "completed-game partial differs from its validated game",
            )
    _require(
        progress["completed_legal_alternative_coordinates"] == alternatives,
        "global alternative coordinates differ from completed/partial evidence",
    )
    _require(
        progress["completed_boundary_coordinates"] == boundaries,
        "global boundary coordinates differ from completed/partial evidence",
    )


def _validated_manifest(value, role, validate_manifest, manifest_coordinate):
    """Validate a full serialized manifest and recompute its coordinate."""

    if value is None:
        return None
    _require(isinstance(value, dict), f"{role} manifest is not an object")
    validate_manifest(value, role)
    manifest_coordinate(value)
    return value


def _validate_process(worker: object) -> None:
    """Validate bounded supervisor process evidence and diagnostics."""

    if worker is None:
        return
    required = {
        "pid", "returncode", "signal", "timed_out", "timeout_seconds",
        "stdout_tail", "stderr_tail",
    }
    diagnostics = {"worker_handoff_diagnostic", "private_checkpoint_diagnostic"}
    _require(isinstance(worker, dict), "worker process is not an object")
    _require(required <= set(worker) <= required | diagnostics, "worker process fields differ")
    _require(type(worker["pid"]) is int and worker["pid"] > 0, "worker PID")
    _require(type(worker["returncode"]) is int, "worker return code")
    _require(worker["signal"] is None or type(worker["signal"]) is int, "worker signal")
    _require(type(worker["timed_out"]) is bool, "worker timeout flag")
    _require(
        type(worker["timeout_seconds"]) is int and worker["timeout_seconds"] > 0,
        "worker timeout",
    )
    _require(
        all(isinstance(worker[field], str) for field in ("stdout_tail", "stderr_tail")),
        "worker output tails",
    )
    for name in diagnostics & set(worker):
        diagnostic = worker[name]
        _require(
            isinstance(diagnostic, dict)
            and set(diagnostic) == {"error_type", "error"}
            and all(isinstance(diagnostic[field], str) for field in diagnostic),
            "worker checkpoint/handoff diagnostic is malformed",
        )


def _validate_progress_record(record: object, is_sha256: Callable) -> None:
    """Validate one bounded observation of the public progress target."""

    if record is None:
        return
    _require(isinstance(record, dict), "progress observation is not an object")
    _require({"path", "exists"} <= set(record), "progress observation fields are incomplete")
    _require(isinstance(record["path"], str), "progress path is malformed")
    _require(type(record["exists"]) is bool, "progress existence is malformed")
    expected = {"path", "exists", "sha256", "status"} if record["exists"] else {"path", "exists"}
    _require(set(record) == expected, "progress observation fields differ")
    if record["exists"]:
        _require(is_sha256(record["sha256"]), "progress observation digest")
        _require(isinstance(record["status"], str), "progress observation status")


def _validate_nested_handoff(value, controller, callbacks) -> None:
    """Bind one worker or controller checkpoint failure to failed progress."""

    validate_failure, validate_progress = callbacks
    worker = value.get("worker_failure")
    checkpoint = value.get("checkpoint_failure")
    progress = value.get("progress")
    _require(not (worker is not None and checkpoint is not None), "multiple nested failures")
    source = worker if worker is not None else checkpoint
    _require((source is None) == (progress is None), "failure handoff is incomplete")
    if source is None:
        return
    validate_failure(source)
    validate_progress(progress)
    _require(progress["status"] == "failed", "nested progress is not failed")
    _require(source == progress["failure"], "nested failure/progress differ")
    _require(source["attempt_id"] == value["attempt_id"], "nested attempt mismatch")
    _require(controller is not None, "nested failure lacks controller manifest")
    _require(
        progress["manifest_sha256"] == controller["coordinate_sha256"],
        "nested progress/controller manifest mismatch",
    )
    if worker is not None:
        _require("worker_manifest" in worker, "worker failure omits observed manifest")
    else:
        nested_controller = checkpoint.get("controller_manifest_pre_spawn")
        _require(
            isinstance(nested_controller, dict)
            and nested_controller["coordinate_sha256"] == controller["coordinate_sha256"],
            "checkpoint/controller manifests differ",
        )


def validate_failure(
    contract,
    failure: Mapping,
    *,
    require: Callable,
    keys: Callable,
    is_sha256: Callable,
    validate_progress: Callable,
    validate_manifest: Callable,
    manifest_coordinate: Callable,
    recurse: Callable,
) -> None:
    """Validate the strict worker/controller failure envelope."""

    validate_json_tree(failure)
    required = (
        "schema", "status", "attempt_id", "phase", "error_type", "error",
        "positive_evidence", "valid_row_maxima", "summary", "games",
    )
    value = keys(failure, required, "failure")
    optional = {
        "traceback_tail", "worker_manifest", "partial_progress",
        "controller_manifest_pre_spawn", "worker_command", "worker",
        "worker_failure", "checkpoint_failure", "progress", "progress_record",
        "progress_relayed", "quarantined_previous_outputs",
    }
    require(set(value) <= set(required) | optional, "failure has unknown fields")
    require(value["schema"] == contract.FAILURE_SCHEMA, "failure schema mismatch")
    require(value["status"] == contract.FAILURE_STATUS, "failure status mismatch")
    for field in ("attempt_id", "phase", "error_type"):
        require(isinstance(value[field], str) and value[field], f"failure {field}")
    require(isinstance(value["error"], str), "failure error is not text")
    for field in ("positive_evidence", "valid_row_maxima", "summary", "games"):
        require(value[field] is None, f"failure {field} must be null")
    worker_manifest = _validated_manifest(
        value.get("worker_manifest"), "worker_pre_import",
        validate_manifest, manifest_coordinate,
    )
    controller = _validated_manifest(
        value.get("controller_manifest_pre_spawn"), "controller_pre_spawn",
        validate_manifest, manifest_coordinate,
    )
    _validate_process(value.get("worker"))
    command = value.get("worker_command")
    if command is not None:
        require(
            isinstance(command, list) and all(isinstance(item, str) for item in command),
            "worker command is malformed",
        )
    quarantined = value.get("quarantined_previous_outputs")
    if quarantined is not None:
        require(
            isinstance(quarantined, list)
            and all(isinstance(item, str) for item in quarantined),
            "quarantined path list is malformed",
        )
    partial = value.get("partial_progress")
    if partial is not None:
        require(isinstance(partial, dict), "partial progress is not an object")
        require(partial.get("status") != "failed", "partial progress is recursive")
        validate_progress(partial)
        require(partial["attempt_id"] == value["attempt_id"], "partial attempt mismatch")
    if worker_manifest is not None and partial is not None:
        require(
            partial["manifest_sha256"] != "" and is_sha256(partial["manifest_sha256"]),
            "worker partial manifest digest is malformed",
        )
    _validate_nested_handoff(
        value, controller,
        (recurse, validate_progress),
    )
    record = value.get("progress_record")
    _validate_progress_record(record, is_sha256)
    relayed = value.get("progress_relayed")
    if relayed is not None:
        require(type(relayed) is bool, "progress relay flag is malformed")
        require(not relayed or value.get("progress") is not None, "relayed progress is absent")
        if relayed:
            require(isinstance(record, dict), "relayed progress observation is absent")
            rendered = json.dumps(
                value["progress"], sort_keys=True, separators=(",", ":")
            ) + "\n"
            require(record["exists"] and record["status"] == "failed", "relayed progress absent")
            require(
                record["sha256"] == hashlib.sha256(rendered.encode()).hexdigest(),
                "relayed progress digest mismatch",
            )
