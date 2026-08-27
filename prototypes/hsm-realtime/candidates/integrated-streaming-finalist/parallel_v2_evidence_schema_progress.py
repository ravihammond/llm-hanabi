"""Import-light validation for authenticated operational checkpoint streams."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_statistics as statistics


ROW_KEYS = {
    "schema_version",
    "candidate",
    "operational_status",
    "worker_role",
    "sequence_index",
    "completed_checkpoint_count",
    "phase",
    "case_id",
    "rollout_position",
    "cannot_satisfy_worker_success_schema",
}
SUCCESS_PHASE = {
    "fixture": "fixture_published",
    "timing": "selected_call_validated",
    "audit": "selected_call_audited",
    "memory": "selected_call_memory_exercised",
}
FAILURE_PHASE = {
    "fixture": None,
    "timing": "selected_call_validation_failed",
    "audit": "selected_call_audit_failed",
    "memory": "memory_coordinate_validation_failed",
}


def expected_coordinates(identity: dict) -> list[tuple[str | None, int | None]]:
    """Return exact checkpoint coordinate order for one worker identity."""

    if identity["worker_role"] == "fixture":
        return [(None, None)]
    return [
        (case["case_id"], position)
        for case, position in statistics.case_rows(identity["worker_plan"])
    ]


def validate_rows(value: Any, identity: dict, *, require_complete: bool) -> list[str]:
    """Validate one complete stream or a bounded terminal partial prefix."""

    errors = []
    if not isinstance(value, list):
        return ["operational_progress.rows.sequence"]
    expected = expected_coordinates(identity)
    role = identity["worker_role"]
    if len(value) > len(expected):
        errors.append("operational_progress.too_many_rows")
    failure_seen = False
    for offset, row in enumerate(value):
        index = offset + 1
        planned = expected[offset] if offset < len(expected) else (object(), object())
        phase = row.get("phase") if isinstance(row, dict) else None
        failure_row = phase == FAILURE_PHASE[role] and FAILURE_PHASE[role] is not None
        valid = (
            isinstance(row, dict)
            and set(row) == ROW_KEYS
            and common.exact_integer(row.get("schema_version"))
            and row.get("schema_version") == contract.SCHEMA_VERSION
            and row.get("candidate") == contract.CANDIDATE_ID
            and row.get("operational_status") == "OPERATIONAL_PROGRESS_ONLY"
            and row.get("worker_role") == role
            and common.exact_integer(row.get("sequence_index"))
            and row.get("sequence_index") == identity["sequence_index"]
            and common.exact_integer(row.get("completed_checkpoint_count"))
            and row.get("completed_checkpoint_count") == index
            and (phase == SUCCESS_PHASE[role] or failure_row)
            and not failure_seen
            and (not failure_row or index == len(value))
            and type(row.get("rollout_position"))
            is (type(None) if planned[1] is None else int)
            and row.get("case_id") == planned[0]
            and row.get("rollout_position") == planned[1]
            and row.get("cannot_satisfy_worker_success_schema") is True
        )
        if not valid:
            errors.append(f"operational_progress.row.{index}")
        failure_seen = failure_seen or failure_row
    if require_complete and (len(value) != len(expected) or failure_seen):
        errors.append("operational_progress.incomplete")
    return errors


def read_validated(path: Path, identity: dict) -> tuple[list, list[str]]:
    """Read a regular JSONL file and return only an entirely valid row prefix."""

    try:
        if not path.is_file() or path.is_symlink():
            return [], ["operational_progress.absent"]
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        errors = validate_rows(rows, identity, require_complete=False)
        return (rows if not errors else [], errors)
    except Exception as error:
        return [], [f"operational_progress.exception.{type(error).__name__}"]
