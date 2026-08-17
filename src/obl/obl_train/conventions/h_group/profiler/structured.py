"""Project the canonical report into its versioned structured envelope."""

from __future__ import annotations

from typing import Any

from .report import FailureReport, ProfilerReport, SuccessReport
from .text import render_text


def structured_result(report: ProfilerReport) -> dict[str, Any]:
    """Return versioned JSON-native facts from the same report as text."""

    outcome = report.outcome
    if isinstance(outcome, SuccessReport):
        projected: dict[str, Any] = {
            "kind": "success",
            "coordinates": dict(outcome.coordinates),
            "played_actions": list(outcome.played_actions),
            "turn_order": list(outcome.turn_order),
            "players": list(outcome.players),
            "game_rows": list(outcome.game_rows),
            "authority": dict(outcome.authority),
            "beliefs": list(outcome.beliefs),
            "classifications": list(outcome.classifications),
            "summary": dict(outcome.summary),
            "calculation": dict(outcome.calculation),
            "timings": dict(outcome.timings),
            "transfer": dict(outcome.transfer),
            "replay": dict(outcome.replay),
            "catalogue": dict(outcome.catalogue),
            "resources": dict(outcome.resources),
            "terminal": dict(outcome.terminal),
            "presentations": {"text": render_text(report)},
        }
        if outcome.search_choices is not None:
            projected["search_choices"] = dict(outcome.search_choices)
    else:
        assert isinstance(outcome, FailureReport)
        projected = {
            "kind": "failure",
            "code": outcome.code,
            "message": outcome.message,
            "coordinates": dict(outcome.coordinates),
            "timings": dict(outcome.timings),
            "execution": dict(outcome.execution),
            "summary": {"completed": False, "code": outcome.code},
            "resources": dict(outcome.resources),
            "terminal": dict(outcome.terminal),
            "presentations": {"text": render_text(report)},
        }
    return {"schema_version": report.schema_version, "outcome": projected}


boundary_catalogue_structured_result = structured_result
