"""Worker entry point for one canonical HSM Profiler Run."""

from __future__ import annotations

import argparse
import base64
import json
import os
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .profile_protocol import INPUT_FD_ENV, PROTOCOL_FD_ENV, PROTOCOL_VERSION
from .profile_supervisor import ProfileWorkerFailureKind, ProfileWorkerPhase
from .pipeline import HSMStageEvent

if TYPE_CHECKING:
    from .profile import ProfileConfig


def encode_profile_config(config: ProfileConfig) -> str:
    """Encode public profiler arguments for transport to the worker."""

    payload = {
        "run_seed": config.run_seed,
        "game_index": config.game_index,
        "replay_boundary": config.replay_boundary,
        "policy_path": (
            None if config.policy_path is None else str(config.policy_path)
        ),
        "config_path": (
            None if config.config_path is None else str(config.config_path)
        ),
        "model_seed": config.model_seed,
        "preset_action_ids": config.preset_action_ids,
        "manual": config.manual,
        "detail": config.detail,
        "num_players": config.num_players,
        "memory_limit_bytes": config.memory_limit_bytes,
        "timeout_seconds": config.timeout_seconds,
        "heartbeat_interval_seconds": config.heartbeat_interval_seconds,
        "sample_interval_seconds": config.sample_interval_seconds,
        "termination_grace_seconds": config.termination_grace_seconds,
        "timeline": config.timeline,
        "timeline_directory": (
            None
            if config.timeline_directory is None
            else str(config.timeline_directory)
        ),
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(encoded).decode("ascii")


def decode_profile_config(encoded: str) -> ProfileConfig:
    """Decode and validate public profiler arguments in the worker."""

    from .profile import ProfileConfig

    raw: dict[str, Any] = json.loads(
        base64.urlsafe_b64decode(encoded.encode("ascii")).decode()
    )
    policy_path = raw.get("policy_path")
    config_path = raw.get("config_path")
    preset_action_ids = raw.get("preset_action_ids")
    timeline_directory = raw.get("timeline_directory")
    return ProfileConfig(
        run_seed=raw["run_seed"],
        game_index=raw["game_index"],
        replay_boundary=raw["replay_boundary"],
        policy_path=None if policy_path is None else Path(policy_path),
        config_path=None if config_path is None else Path(config_path),
        model_seed=raw["model_seed"],
        preset_action_ids=(
            None
            if preset_action_ids is None
            else tuple(int(action_id) for action_id in preset_action_ids)
        ),
        manual=raw["manual"],
        detail=raw["detail"],
        num_players=raw["num_players"],
        memory_limit_bytes=raw["memory_limit_bytes"],
        timeout_seconds=raw["timeout_seconds"],
        heartbeat_interval_seconds=raw["heartbeat_interval_seconds"],
        sample_interval_seconds=raw["sample_interval_seconds"],
        termination_grace_seconds=raw["termination_grace_seconds"],
        timeline=raw["timeline"],
        timeline_directory=(
            None if timeline_directory is None else Path(timeline_directory)
        ),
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

    def stage(self, event: HSMStageEvent) -> None:
        """Publish the active shared stage and its executable phase."""

        self.send(
            "stage",
            stage=event.stage.value,
            phase=event.phase.value,
        )


def _request_input(writer: _ProtocolWriter, stream: Any, prompt: str) -> str:
    """Request one manual action response through the parent process."""

    writer.send("input_request", prompt=prompt)
    line = stream.readline()
    if not line:
        raise EOFError("parent closed the profiler input channel")
    response = json.loads(line)
    if not isinstance(response, dict) or response.get("version") != PROTOCOL_VERSION:
        raise RuntimeError("parent returned an unsupported input response")
    if response.get("kind") == "input_error":
        raise EOFError(str(response.get("message", "")))
    value = response.get("value")
    if response.get("kind") != "input_response" or not isinstance(value, str):
        raise RuntimeError("parent returned a malformed input response")
    return value


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Execute one profiler run and report it only through the worker pipe."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    args = parser.parse_args(argv)
    protocol_fd = int(os.environ[PROTOCOL_FD_ENV])
    input_fd = int(os.environ[INPUT_FD_ENV])
    os.set_inheritable(protocol_fd, False)
    os.set_inheritable(input_fd, False)
    from .profile import ProfileRun, _format_failure_report, run_profile

    with (
        os.fdopen(protocol_fd, mode="w", encoding="utf-8", buffering=1) as stream,
        os.fdopen(input_fd, mode="r", encoding="utf-8") as input_stream,
    ):
        writer = _ProtocolWriter(stream)
        try:
            config = decode_profile_config(args.config)
            try:
                result = run_profile(
                    config,
                    input_fn=lambda prompt: _request_input(
                        writer, input_stream, prompt
                    ),
                    phase_callback=writer.phase,
                    stage_callback=writer.stage,
                )
            except (OSError, RuntimeError, ValueError) as error:
                result = ProfileRun(
                    success=False,
                    report=_format_failure_report(
                        config,
                        failure="INITIALIZATION",
                        message=(
                            "profiling initialization failed "
                            f"({type(error).__name__})"
                        ),
                        timings={},
                    ),
                    failure_kind=ProfileWorkerFailureKind.RUN_FAILURE,
                )
            if result.success:
                writer.send(
                    "result",
                    report=result.report,
                    timings=result.timings,
                )
            else:
                assert result.failure_kind is not None
                writer.send(
                    "failure",
                    failure_type=result.failure_kind.value,
                    report=result.report,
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
