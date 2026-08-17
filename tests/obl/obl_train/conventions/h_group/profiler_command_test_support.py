"""Shared installed-command fixtures without defining another test seam."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from obl.obl_train.conventions.h_group.profiler.protocol import (
    FRAME_MAGIC,
    PROTOCOL_VERSION,
)

FRAME_PACK_FORMAT = "!4sBBI"


def protocol_worker_source(*statements: str) -> str:
    """Return a test worker with one bounded private frame sender."""

    return "\n".join(
        (
            "import json",
            "import os",
            "import struct",
            "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
            "stream = os.fdopen(fd, 'wb', buffering=0)",
            "def send(kind, payload):",
            "    encoded = json.dumps(payload, separators=(',', ':')).encode()",
            (
                f"    stream.write(struct.pack({FRAME_PACK_FORMAT!r}, "
                f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, kind, len(encoded)) + encoded)"
            ),
            *statements,
        )
    )


def host_result() -> dict[str, object]:
    """Return one independently specified complete boundary host success."""

    return {
        "observer_seat": 0,
        "acting_seat": 0,
        "names_by_seat": ["Alice", "Bob"],
        "roster_player_by_seat": [0, 1],
        "game_rows": ["Turn 0", "Board: score 0/25"],
        "authority": {
            "game_state": {"current_player": 0},
            "hands": [
                {
                    "player_name": "Alice",
                    "seat": 0,
                    "cards": [{"hand_slot": 0, "physical_identity": "R1"}],
                }
            ],
        },
        "beliefs": [
            {
                "seat": 0,
                "hand_slot": 0,
                "candidate_identity_mask": 1,
                "possibilities": "R1",
                "physical_truth_overlay": "R1",
                "semantic_evidence": {},
                "explanations": [{"label": "Ready to play", "possibilities": "R1"}],
            }
        ],
        "classifications": [
            {
                "action_id": 0,
                "description": "Discard card 0",
                "follows": True,
                "violates": False,
                "rule_candidates": [],
                "rule_follows": [],
                "rule_violations": [],
                "semantic_evidence": [],
                "focused_meanings": [],
                "focus_slot": -1,
                "explanations": [
                    {
                        "heading": "Target",
                        "facts": [{"label": "Known trash", "established": True}],
                    }
                ],
                "relationships": [],
            }
        ],
        "plan": {"represented_decisions": 0},
        "search": {
            "exact_solver_invocations": 1,
            "decision_choice_attempts": 0,
            "semantic_cells_verified": 1,
        },
        "rates": {},
        "capacity": {},
        "search_choices": None,
        "timings": {"initialization": 0.1, "host_projection": 0.01},
        "replay_device_dispatches": 1,
        "canonical_transitions": 0,
        "catalogue_device_dispatches": 1,
        "host_transfer_bytes": 128,
        "xla_result_bytes": 64,
    }


def run_command(
    tmp_path: Path,
    worker_command: tuple[str, ...],
    *arguments: str,
    timeout: float = 5.0,
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    """Run installed command composition around a test-owned worker."""

    harness = tmp_path / "command_harness.py"
    report_path = tmp_path / "report.json"
    harness.write_text(
        "\n".join(
            (
                "import json",
                "import sys",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiler import command",
                "worker = tuple(json.loads(sys.argv[1]))",
                "with mock.patch.object(command, 'profile_worker_command', return_value=worker):",
                "    raise SystemExit(command.main(tuple(sys.argv[2:])))",
            )
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        (
            sys.executable,
            str(harness),
            json.dumps(worker_command),
            "--preset-actions",
            "",
            "--json-output",
            str(report_path),
            *arguments,
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return completed, report
