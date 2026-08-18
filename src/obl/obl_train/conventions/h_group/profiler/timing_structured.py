"""Project the Selected Rollout Timing report as versioned JSON facts."""

from __future__ import annotations

from typing import Any

from .timing_report import (
    SelectedRolloutTimingFailure,
    SelectedRolloutTimingReport,
    SelectedRolloutTimingSuccess,
)


def selected_rollout_timing_structured_result(
    report: SelectedRolloutTimingReport,
) -> dict[str, Any]:
    """Return the timing-owned closed success or failure envelope."""

    outcome = report.outcome
    if isinstance(outcome, SelectedRolloutTimingSuccess):
        projected: dict[str, Any] = {
            "kind": "success",
            "context": dict(outcome.context),
            "timed_turns": list(outcome.timed_turns),
            "summary": dict(outcome.summary),
            "games": list(outcome.games),
        }
    else:
        assert isinstance(outcome, SelectedRolloutTimingFailure)
        projected = {
            "kind": "failure",
            "group": outcome.group,
            "code": outcome.code,
            "message": outcome.message,
        }
        if outcome.diagnostic is not None:
            projected["diagnostic"] = outcome.diagnostic.structured()
    return {
        "schema_version": report.schema_version,
        "workload": report.workload,
        "outcome": projected,
    }
