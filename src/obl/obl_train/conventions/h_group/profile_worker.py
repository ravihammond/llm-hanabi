"""Worker entry point for one canonical HSM Profiler Run."""

from __future__ import annotations

import argparse
import base64
import json
import os
import traceback
from typing import TYPE_CHECKING, Any

from .profile_protocol import PROTOCOL_FD_ENV, PROTOCOL_VERSION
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

    def send(self, kind: str, **payload: Any) -> None:
        message = {"version": PROTOCOL_VERSION, "kind": kind, **payload}
        self._stream.write(json.dumps(message, separators=(",", ":")) + "\n")
        self._stream.flush()

    def phase(self, phase: ProfileWorkerPhase) -> None:
        self.send("phase", phase=phase.value)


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

    with os.fdopen(
        protocol_fd,
        mode="w",
        encoding="utf-8",
        buffering=1,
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
                writer.send(
                    "result",
                    report=result.report,
                    timings=result.timings,
                    hsm_search_counters=result.hsm_search_counters,
                    structured_result=result.structured_result,
                )
            else:
                assert result.failure_kind is not None
                writer.send(
                    "failure",
                    failure_type=result.failure_kind.value,
                    report=result.report,
                    timings=result.timings,
                    structured_result=result.structured_result,
                )
        except BaseException as error:
            writer.send(
                "exception",
                exception_type=type(error).__name__,
                message=str(error),
                traceback=traceback.format_exc(),
            )
        writer.send("exit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
