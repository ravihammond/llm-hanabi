"""Worker entry point for one canonical HSM Profiler Run."""

from __future__ import annotations

import argparse
import base64
import json
import os
from typing import TYPE_CHECKING, Any

from .profile_protocol import PROTOCOL_FD_ENV, ProtocolFrameKind, encode_frame
from .profile_supervisor import ProfileWorkerFailureKind, ProfileWorkerPhase

if TYPE_CHECKING:
    from .profile import ProfileConfig


def encode_profile_config(config: ProfileConfig) -> str:
    """Encode public profiler arguments for transport to the worker."""

    payload = {
        "run_seed": config.run_seed,
        "game_index": config.game_index,
        "replay_boundary": config.replay_boundary,
        "preset_action_ids": config.preset_action_ids,
        "num_players": config.num_players,
        "hsm_detail": config.hsm_detail,
        "json_output": config.json_output,
        "memory_limit_bytes": config.memory_limit_bytes,
        "timeout_seconds": config.timeout_seconds,
        "heartbeat_interval_seconds": config.heartbeat_interval_seconds,
        "sample_interval_seconds": config.sample_interval_seconds,
        "termination_grace_seconds": config.termination_grace_seconds,
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(encoded).decode("ascii")


def decode_profile_config(encoded: str) -> ProfileConfig:
    """Decode and validate public profiler arguments in the worker."""

    from .profile import ProfileConfig

    raw: dict[str, Any] = json.loads(
        base64.urlsafe_b64decode(encoded.encode("ascii")).decode()
    )
    preset_action_ids = raw.get("preset_action_ids")
    return ProfileConfig(
        run_seed=raw["run_seed"],
        game_index=raw["game_index"],
        replay_boundary=raw["replay_boundary"],
        preset_action_ids=(
            None
            if preset_action_ids is None
            else tuple(int(action_id) for action_id in preset_action_ids)
        ),
        num_players=raw["num_players"],
        hsm_detail=raw.get("hsm_detail"),
        json_output=raw.get("json_output"),
        memory_limit_bytes=raw["memory_limit_bytes"],
        timeout_seconds=raw["timeout_seconds"],
        heartbeat_interval_seconds=raw["heartbeat_interval_seconds"],
        sample_interval_seconds=raw["sample_interval_seconds"],
        termination_grace_seconds=raw["termination_grace_seconds"],
    )


class _ProtocolWriter:
    """Flush-safe structured output owned by one worker process."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def _write(
        self,
        kind: ProtocolFrameKind,
        payload: dict[str, Any],
    ) -> None:
        self._stream.write(encode_frame(kind, payload))
        self._stream.flush()

    def phase(self, phase: ProfileWorkerPhase) -> None:
        self._write(ProtocolFrameKind.PHASE, {"phase": phase.value})

    def success(self, **payload: Any) -> None:
        """Write the worker's sole successful terminal envelope."""

        self._write(
            ProtocolFrameKind.TERMINAL,
            {"outcome": "success", **payload},
        )

    def failure(self, **payload: Any) -> None:
        """Write the worker's sole failed terminal envelope."""

        self._write(
            ProtocolFrameKind.TERMINAL,
            {"outcome": "failure", **payload},
        )


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Execute one profiler run and report it only through the worker pipe."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    args = parser.parse_args(argv)
    protocol_fd = int(os.environ[PROTOCOL_FD_ENV])
    os.set_inheritable(protocol_fd, False)
    from .profile import (
        ProfileRun,
        _failure_structured_result,
        _format_production_failure_report,
        run_profile,
    )

    exit_status = 0
    config: ProfileConfig | None = None
    with os.fdopen(
        protocol_fd,
        mode="wb",
        buffering=0,
    ) as stream:
        writer = _ProtocolWriter(stream)
        try:
            config = decode_profile_config(args.config)
            try:
                result = run_profile(
                    config,
                    phase_callback=writer.phase,
                )
            except (OSError, RuntimeError, ValueError) as error:
                message = (
                    "profiling initialization failed "
                    f"({type(error).__name__})"
                )
                report = _format_production_failure_report(
                    config,
                    failure="INITIALIZATION",
                    message=message,
                    executable_compilations=0,
                )
                structured_result = _failure_structured_result(
                    config,
                    failure="INITIALIZATION",
                    message=message,
                    timings={},
                )
                structured_result["outcome"]["presentations"] = {"text": report}
                result = ProfileRun(
                    success=False,
                    report=report,
                    failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
                    structured_result=structured_result,
                )
            if result.success:
                writer.success(
                    report=result.report,
                    timings=result.timings,
                    hsm_search_counters=result.hsm_search_counters,
                    structured_result=result.structured_result,
                )
            else:
                assert result.failure_kind is not None
                writer.failure(
                    failure_type=result.failure_kind.value,
                    report=result.report,
                    timings=result.timings,
                    structured_result=result.structured_result,
                )
                exit_status = 1
        except BaseException as error:
            message_bytes = len(str(error).encode("utf-8"))
            if config is None:
                report = ""
                structured_result = {}
            else:
                report = _format_production_failure_report(
                    config,
                    failure="UNEXPECTED_EXCEPTION",
                    message="The calculation ended unexpectedly.",
                    executable_compilations=0,
                )
                structured_result = _failure_structured_result(
                    config,
                    failure="UNEXPECTED_EXCEPTION",
                    message="The calculation ended unexpectedly.",
                    timings={},
                )
                structured_result["outcome"]["presentations"] = {
                    "text": report
                }
            try:
                writer.failure(
                    failure_type=(ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION.value),
                    report=report,
                    timings={},
                    structured_result=structured_result,
                    private_error={
                        "message_bytes": message_bytes,
                    },
                )
            except (OSError, ValueError):
                pass
            exit_status = 1
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
