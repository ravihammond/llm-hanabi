"""Project the canonical profiler report as human-readable text."""

from __future__ import annotations

from typing import Any

from .report import FailureReport, ProfilerReport, SuccessReport

MAJOR_REPORT_SECTIONS = (
    "RUN CONTEXT",
    "WHAT HAPPENED",
    "GAME STATE",
    "HSM CARD BELIEFS",
    "ACTIONS",
    "TECHNICAL APPENDIX",
)


def render_seconds(value: float | None) -> str:
    """Render an optional duration using the report's seconds notation."""

    return "n/a" if value is None else f"{value:.3f} s"


def _identity_label(outcome: SuccessReport, seat: int) -> str:
    player = next(player for player in outcome.players if player["seat"] == seat)
    return (
        f"{player['name']} — seat {player['seat']} — "
        f"Player {player['roster_player']}"
    )


def _belief_rows(outcome: SuccessReport) -> tuple[str, ...]:
    observer = int(outcome.coordinates["observer_player"])
    rows: list[str] = [
        f"Perspective: {_identity_label(outcome, observer).split(' — ')[0]}"
    ]
    hands = {hand["seat"]: hand for hand in outcome.authority.get("hands", [])}
    current_seat: int | None = None
    for belief in outcome.beliefs:
        seat = int(belief["seat"])
        if seat != current_seat:
            current_seat = seat
            hand = hands.get(seat, {"player_name": f"Seat {seat}"})
            rows.extend(("", f"Hand: {hand['player_name']}", ""))
        slot = int(belief["hand_slot"])
        overlay = belief.get("physical_truth_overlay")
        suffix = "" if overlay is None else f" ({overlay})"
        rows.append(f"Card {slot}{suffix}:")
        rows.append(f"  Belief: {belief.get('possibilities', '')}")
        for explanation in belief.get("explanations", []):
            rows.append(f"  {explanation['label']}: {explanation['possibilities']}")
    return tuple(rows)


def _fact_text(fact: dict[str, Any]) -> str:
    established = fact.get("established")
    if established is None:
        return str(fact["label"])
    return f"{fact['label']} {'✓' if bool(established) else '✗'}"


def _action_rows(outcome: SuccessReport) -> tuple[str, ...]:
    rows: list[str] = []
    for action in outcome.classifications:
        suffix = ""
        if bool(action.get("follows")):
            suffix = "  ✓ FOLLOWS"
        elif bool(action.get("violates")):
            suffix = "  ✗ VIOLATES"
        rows.append(f"{action['description']} ({int(action['action_id'])}){suffix}")
        for explanation in action.get("explanations", []):
            facts = ", ".join(_fact_text(fact) for fact in explanation.get("facts", []))
            rows.append(f"  {explanation['heading']}: {facts}")
    return tuple(rows)


def _rate(label: str, record: dict[str, Any]) -> str:
    numerator = int(record.get("numerator", 0))
    denominator = int(record.get("denominator", 0))
    value = record.get("value")
    rendered = "n/a" if value is None else f"{float(value):.1%}"
    return f"{label}: {rendered} ({numerator}/{denominator})"


def _work_rows(outcome: SuccessReport) -> tuple[str, ...]:
    plan = outcome.calculation["plan"]
    search = outcome.calculation["search"]
    rates = outcome.calculation["rates"]
    rows = [
        "HSM SEARCH",
        "──────────",
        f"Past decision points reconstructed: {int(plan.get('historical_roots', 0))}",
        f"Current decision points reconstructed: {int(plan.get('current_roots', 0))}",
        f"Possible rule checks prepared: {int(plan.get('rule_candidates', 0))}",
        f"Planned play sequences represented: {int(plan.get('connections', 0))}",
        f"Expected responses represented: {int(plan.get('obligations', 0))}",
        f"Uncertain choices represented: {int(plan.get('represented_decisions', 0))}",
        f"Uncertain choices explored: {int(plan.get('relevant_search_decisions', 0))}",
        f"Choices proved irrelevant: {int(plan.get('pruned_decisions', 0))}",
    ]
    if isinstance(rates.get("pruning"), dict):
        rows.append(_rate("Pruning rate", rates["pruning"]))
    rows.extend(
        (
            f"Exact solver invocations: {int(search.get('exact_solver_invocations', 0))}",
            f"Possible values tried: {int(search.get('decision_choice_attempts', 0))}",
            (
                "Values rejected immediately as contradictory: "
                f"{int(search.get('immediately_inconsistent_choices', 0))}"
            ),
            f"Completed remaining search paths: {int(search.get('completed_residuals', 0))}",
            f"Possible explanations retained: {int(search.get('retained_interpretations', 0))}",
            "",
            "HSM CARD FEASIBILITY",
            "────────────────────",
            f"Rule-and-card combinations tried: {int(search.get('semantic_cells_attempted', 0))}",
            (
                "Rule-and-card combinations proved possible: "
                f"{int(search.get('semantic_cells_verified', 0))}"
            ),
            f"Observer-belief calculations: {int(search.get('knowledge_frame_solves', 0))}",
            f"Card-count constraint passes run: {int(search.get('cardinality_passes_executed', 0))}",
            f"Card-count constraint passes avoided: {int(search.get('cardinality_passes_avoided', 0))}",
            f"Card-matching questions asked: {int(search.get('matching_requests', 0))}",
            f"Complete card-matching traversals: {int(search.get('matching_traversals', 0))}",
            "",
            "HSM REUSE",
            "─────────",
            f"Completed calculations reused: {int(search.get('completed_state_reuses', 0))}",
            f"Reusable-result lookups missed: {int(search.get('cache_misses', 0))}",
            f"Full recalculations after storage filled: {int(search.get('cache_fallbacks', 0))}",
        )
    )
    if outcome.search_choices is not None:
        rows.extend(("", "DETAILED SEARCH CHOICES", "───────────────────────"))
        valid = outcome.search_choices.get("valid", [])
        decisions = outcome.search_choices.get("decision_index", [])
        actions = outcome.search_choices.get("action_id", [])
        for index, is_valid in enumerate(valid):
            if not is_valid:
                continue
            rows.extend(
                (
                    f"Search choice {int(decisions[index]) + 1}",
                    f"  Candidate action: {int(actions[index])}",
                    "",
                )
            )
        rows.append(
            "Some search choices omitted because the display limit was reached: "
            + ("yes" if bool(outcome.search_choices.get("truncated")) else "no")
        )
    return tuple(rows)


def _resource_rows(outcome: SuccessReport | FailureReport) -> tuple[str, ...]:
    resources = outcome.resources
    observations = resources.get("phase_observations", [])
    phase_labels = {
        "startup": "Starting the game",
        "preparation": "Preparing the game state",
        "lowering": "Preparing executable game logic",
        "compilation": "Compiling the game logic",
        "execution": "Executing requested games",
        "boundary_advancement": "Replaying earlier actions",
        "target_dispatch": "Starting boundary inspection",
        "target_synchronization": "Waiting for boundary inspection",
        "report_materialization": "Building the explanation",
    }
    rows = [
        "RESOURCE SAFETY",
        "───────────────",
        f"Time limit: {float(resources.get('timeout_seconds', 0.0)):.3f} s",
        (
            "Progress update interval: "
            f"{float(resources.get('heartbeat_interval_seconds', 0.0)):.3f} s"
        ),
        (
            "Resource check interval: "
            f"{float(resources.get('sample_interval_seconds', 0.0)):.3f} s"
        ),
        (
            "Time allowed for a clean shutdown: "
            f"{float(resources.get('termination_grace_seconds', 0.0)):.3f} s"
        ),
        f"Whole command time: {render_seconds(outcome.timings.get('whole_command'))}",
        (
            "Highest sampled summed process-tree RSS: "
            f"{int(resources.get('sampled_rss_bytes', 0))} bytes "
            f"({int(resources.get('sampled_rss_bytes', 0)) / 1024**3:.3f} GiB)"
        ),
        (
            "Most calculation processes running at once: "
            f"{int(resources.get('sampled_process_count', 0))}"
        ),
        "",
        "RESOURCES BY STEP",
        "─────────────────",
    ]
    for observation in observations:
        label = phase_labels.get(observation["phase"], observation["phase"])
        rows.append(
            f"{label}: {float(observation['elapsed_seconds']):.3f} s; "
            f"{int(observation['sample_count'])} resource checks; "
            f"most memory {int(observation['sampled_rss_bytes'])} bytes; "
            f"most processes {int(observation['sampled_process_count'])}"
        )
    return tuple(rows)


def _success_text(outcome: SuccessReport) -> str:
    played = (
        "none"
        if not outcome.played_actions
        else ", ".join(map(str, outcome.played_actions))
    )
    observer = int(outcome.coordinates["observer_player"])
    actor = int(outcome.coordinates["current_player"])
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: completed successfully",
            f"Reproducible run number: {outcome.coordinates['run_seed']}",
            f"Game number within the run: {outcome.coordinates['game_index']}",
            f"Reproducible game number: {outcome.coordinates['game_seed']}",
            f"Played actions: {played}",
            f"Inspected state: boundary {outcome.coordinates['replay_boundary']}",
            f"Players: {outcome.coordinates['num_players']}",
            f"Observer: {_identity_label(outcome, observer)}",
            f"Acting now: {_identity_label(outcome, actor)}",
            f"Turn order: {' → '.join(outcome.turn_order)}",
            "",
            "GAME STATE",
            "──────────",
            *outcome.game_rows,
            "",
            "HSM CARD BELIEFS",
            "────────────────",
            *_belief_rows(outcome),
            "",
            "ACTIONS",
            "───────",
            f"Actor: {_identity_label(outcome, actor).split(' — ')[0]}",
            "",
            *_action_rows(outcome),
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            "Games profiled: 1",
            "Action storage: fixed size",
            "Compiled action-local plans built: 2",
            f"Game steps run: {outcome.coordinates['replay_boundary']}",
            f"Replay device dispatches: {outcome.replay['device_dispatches']}",
            (
                "Canonical archive transitions recorded: "
                f"{outcome.replay['canonical_transitions']}"
            ),
            "Boundary environment steps run: 0",
            "Earlier turns analyzed for conventions: 0",
            "Boundary action catalogues analyzed for conventions: 1",
            "Preset replay implementation: one canonical raw-authority scan",
            f"Bulk synchronized host snapshots: {outcome.transfer['host_snapshot_count']}",
            f"Host transfer: {outcome.transfer['host_transfer_bytes']} bytes",
            f"XLA catalogue result: {outcome.transfer['xla_result_bytes']} bytes",
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Initialization: {render_seconds(outcome.timings.get('initialization'))}",
            f"Replay: {render_seconds(outcome.timings.get('replay'))}",
            f"Catalogue dispatch: {render_seconds(outcome.timings.get('catalogue_dispatch'))}",
            (
                "Catalogue synchronization: "
                f"{render_seconds(outcome.timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {render_seconds(outcome.timings.get('host_projection'))}",
            f"Rendering: {render_seconds(outcome.timings.get('rendering'))}",
            "",
            *_work_rows(outcome),
            "",
            *_resource_rows(outcome),
            "",
        )
    )


def _failure_text(outcome: FailureReport) -> str:
    labels = {
        "TRAVERSAL_ILLEGAL_ACTION": "An earlier action was not legal",
        "EARLY_TERMINAL": "The game ended before the requested turn",
        "ARCHIVE_REPLAY": "The requested history could not be reconstructed",
        "HSM_INVOCATION_COUNT": "The convention calculation ran an unexpected number of times",
        "HSM_EVALUATION": "Convention calculation failed",
        "TIMEOUT": "The command exceeded its time limit.",
        "STREAM_CAPTURE_LIMIT": "The calculation process exceeded its output limit.",
        "MALFORMED_PROTOCOL": "The calculation's progress updates could not be accepted.",
        "CLEANUP_FAILURE": "The calculation processes could not all be cleaned up.",
        "UNEXPECTED_EXIT": "The calculation process stopped before it finished.",
        "START_FAILURE": "The calculation process could not start.",
        "INTERRUPTED": "The command was interrupted.",
        "MALFORMED_HOST_RESULT": "The calculation result could not be accepted.",
    }
    execution = outcome.execution
    return "\n".join(
        (
            "HANABI CONVENTION PROFILER",
            "",
            "RUN CONTEXT",
            "───────────",
            "Status: could not complete",
            f"Reproducible run number: {outcome.coordinates['run_seed']}",
            f"Game number within the run: {outcome.coordinates['game_index']}",
            f"Reproducible game number: {outcome.coordinates['game_seed']}",
            f"Requested action count: {outcome.coordinates['replay_boundary']}",
            "",
            "WHAT HAPPENED",
            "─────────────",
            labels.get(outcome.code, "The profiler could not complete"),
            f"Explanation: {outcome.message}",
            "No partial card belief or action result was published.",
            "",
            "TECHNICAL APPENDIX",
            "──────────────────",
            "ONE-RUN EXECUTION",
            "─────────────────",
            (
                "Compiled action-local plans built: "
                f"{execution['compiled_action_local_plans']}"
            ),
            f"Game steps run: {execution['step_executions']}",
            (
                "Earlier turns analyzed for conventions: "
                f"{execution['earlier_hsm_evaluations']}"
            ),
            (
                "Boundary action catalogues analyzed for conventions: "
                f"{execution['target_hsm_evaluations']}"
            ),
            "",
            "TIME MEASURED BY THIS COMPUTER",
            "──────────────────────────────",
            f"Initialization: {render_seconds(outcome.timings.get('initialization'))}",
            f"Replay: {render_seconds(outcome.timings.get('replay'))}",
            f"Catalogue dispatch: {render_seconds(outcome.timings.get('catalogue_dispatch'))}",
            (
                "Catalogue synchronization: "
                f"{render_seconds(outcome.timings.get('catalogue_synchronization'))}"
            ),
            f"Host projection: {render_seconds(outcome.timings.get('host_projection'))}",
            f"Rendering: {render_seconds(outcome.timings.get('rendering'))}",
            "",
            *_resource_rows(outcome),
            "",
        )
    )


def render_text(report: ProfilerReport) -> str:
    """Render only facts owned by the canonical report."""

    if isinstance(report.outcome, SuccessReport):
        return _success_text(report.outcome)
    return _failure_text(report.outcome)


render_boundary_catalogue_text = render_text
