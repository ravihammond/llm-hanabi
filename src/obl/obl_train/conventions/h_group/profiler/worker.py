"""Execute one private bounded profiler worker."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import sys
from typing import Any, TypeAlias

from .boundary_catalogue import (
    BOUNDARY_CATALOGUE_INSPECTION,
    BoundaryCatalogueInspectionConfig,
)
from .host import failed_host_run
from .protocol import (
    MAX_CONFIG_PAYLOAD_BYTES,
    BoundaryCataloguePhase,
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProtocolWriter,
)
from .timing_configuration import (
    SELECTED_ROLLOUT_TIMING,
    SelectedRolloutTimingConfig,
)


_BOUNDARY_REQUEST_FIELDS = {
    "workload",
    "run_seed",
    "game_index",
    "replay_boundary",
    "preset_action_ids",
    "num_players",
    "include_search_choices",
}
_TIMING_REQUEST_FIELDS = {
    "workload",
    "num_games",
    "hsm_enabled",
    "run_seed",
    "first_game_index",
    "num_players",
    "corpus_id",
}
WorkloadConfig: TypeAlias = (
    BoundaryCatalogueInspectionConfig | SelectedRolloutTimingConfig
)


def _config_payload(config: WorkloadConfig) -> dict[str, Any]:
    """Project exactly one recognized workload field set."""

    if isinstance(config, BoundaryCatalogueInspectionConfig):
        return {
            "workload": config.workload,
            "run_seed": config.run_seed,
            "game_index": config.game_index,
            "replay_boundary": config.replay_boundary,
            "preset_action_ids": config.preset_action_ids,
            "num_players": config.num_players,
            "include_search_choices": config.include_search_choices,
        }
    if isinstance(config, SelectedRolloutTimingConfig):
        return {
            "workload": config.workload,
            "num_games": config.num_games,
            "hsm_enabled": config.hsm_enabled,
            "run_seed": config.run_seed,
            "first_game_index": config.first_game_index,
            "num_players": config.num_players,
            "corpus_id": config.corpus_id,
        }
    raise TypeError("profiler worker configuration is not recognized")


def encode_profile_config(config: WorkloadConfig) -> str:
    """Encode one member of the closed profiler workload union."""

    payload = _config_payload(config)
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    if len(encoded) > MAX_CONFIG_PAYLOAD_BYTES:
        raise ValueError("profiler worker request exceeds its size bound")
    return base64.urlsafe_b64encode(encoded).decode("ascii")


def _closed_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate physical fields."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("profiler worker request contains duplicate fields")
        result[key] = value
    return result


def _decode_request_json(decoded: bytes) -> dict[str, Any]:
    """Decode one JSON request object without accepting duplicate fields."""

    try:
        raw = json.loads(decoded, object_pairs_hook=_closed_object)
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as error:
        raise ValueError("profiler worker request is malformed") from error
    if not isinstance(raw, dict):
        raise ValueError("profiler worker request is malformed")
    return raw


def _decode_boundary_config(raw: dict[str, Any]) -> BoundaryCatalogueInspectionConfig:
    """Strictly reconstruct the boundary member of the request union."""

    if set(raw) != _BOUNDARY_REQUEST_FIELDS:
        raise ValueError("profiler worker request fields are malformed")
    integer_fields = ("run_seed", "game_index", "replay_boundary", "num_players")
    if any(type(raw[field]) is not int for field in integer_fields):
        raise ValueError("profiler worker request coordinate types are malformed")
    preset_action_ids = raw["preset_action_ids"]
    if type(preset_action_ids) is not list or any(
        type(action_id) is not int for action_id in preset_action_ids
    ):
        raise ValueError("profiler worker request action types are malformed")
    if type(raw["include_search_choices"]) is not bool:
        raise ValueError("profiler worker request detail type is malformed")
    return BoundaryCatalogueInspectionConfig(
        run_seed=raw["run_seed"],
        game_index=raw["game_index"],
        replay_boundary=raw["replay_boundary"],
        preset_action_ids=tuple(preset_action_ids),
        num_players=raw["num_players"],
        include_search_choices=raw["include_search_choices"],
    )


def _decode_timing_config(raw: dict[str, Any]) -> SelectedRolloutTimingConfig:
    """Strictly reconstruct the timing member of the request union."""

    if set(raw) != _TIMING_REQUEST_FIELDS:
        raise ValueError("profiler worker request fields are malformed")
    integer_fields = ("num_games", "run_seed", "first_game_index", "num_players")
    if any(type(raw[field]) is not int for field in integer_fields):
        raise ValueError("profiler worker request coordinate types are malformed")
    if type(raw["hsm_enabled"]) is not bool or type(raw["corpus_id"]) is not str:
        raise ValueError("profiler worker request timing types are malformed")
    return SelectedRolloutTimingConfig(
        num_games=raw["num_games"],
        hsm_enabled=raw["hsm_enabled"],
        run_seed=raw["run_seed"],
        first_game_index=raw["first_game_index"],
        num_players=raw["num_players"],
        corpus_id=raw["corpus_id"],
    )


def decode_profile_config(encoded: str) -> WorkloadConfig:
    """Decode and strictly revalidate one closed workload request."""

    if len(encoded) > ((MAX_CONFIG_PAYLOAD_BYTES + 2) // 3) * 4:
        raise ValueError("profiler worker request exceeds its size bound")
    try:
        decoded = base64.b64decode(
            encoded.encode("ascii"), altchars=b"-_", validate=True
        )
    except (UnicodeEncodeError, binascii.Error) as error:
        raise ValueError("profiler worker request is malformed") from error
    if len(decoded) > MAX_CONFIG_PAYLOAD_BYTES:
        raise ValueError("profiler worker request exceeds its size bound")
    raw = _decode_request_json(decoded)
    workload = raw.get("workload")
    if workload == BOUNDARY_CATALOGUE_INSPECTION:
        return _decode_boundary_config(raw)
    if workload == SELECTED_ROLLOUT_TIMING:
        return _decode_timing_config(raw)
    raise ValueError("profiler worker request workload is invalid")


def worker_command(
    config: WorkloadConfig,
) -> tuple[str, ...]:
    """Return the sole isolated worker invocation used by command composition."""

    return (
        sys.executable,
        "-m",
        "obl.obl_train.conventions.h_group.profiler.worker",
        encode_profile_config(config),
    )


def _unexpected_failure(error: BaseException) -> dict[str, Any]:
    """Retain only bounded non-semantic size evidence for a private exception."""

    return {
        "code": "UNEXPECTED_EXCEPTION",
        "message": "The calculation ended unexpectedly.",
        "timings": {},
        "private_error": {"message_bytes": len(str(error).encode("utf-8"))},
    }


def _run_boundary_worker(
    config: BoundaryCatalogueInspectionConfig,
    writer: ProtocolWriter,
) -> int:
    """Execute and publish the unchanged boundary worker outcome."""

    from .execution import run_boundary_catalogue_inspection

    try:
        result = run_boundary_catalogue_inspection(config, phase_callback=writer.phase)
    except (OSError, RuntimeError, ValueError) as error:
        result = failed_host_run(
            code="INITIALIZATION",
            message=f"profiling initialization failed ({type(error).__name__})",
            timings={},
            failure_type=ProfileWorkerFailureKind.RUN_FAILURE.value,
        )
    if result.success:
        writer.success(host_result=result.payload)
        return 0
    assert result.failure_type is not None
    writer.failure(failure_type=result.failure_type, host_failure=result.payload)
    return 1


def _timing_failure_payload(error: BaseException) -> dict[str, Any]:
    """Project a bounded timing-owned worker failure without partial facts."""

    from .timing_failure import SelectedRolloutTimingError, TimingFailureCode

    if isinstance(error, SelectedRolloutTimingError):
        payload: dict[str, Any] = {
            "code": error.code.value,
            "message": error.message,
        }
        if error.diagnostic is not None:
            payload["diagnostic"] = error.diagnostic.structured()
        return payload
    return {
        "code": TimingFailureCode.ROLLOUT_RUNTIME.value,
        "message": "Selected Rollout Timing failed during worker execution.",
    }


def _run_timing_worker(
    config: SelectedRolloutTimingConfig,
    writer: ProtocolWriter,
) -> int:
    """Execute and publish one complete Selected Rollout Timing outcome."""

    from .corpus import load_preset_game_corpus
    from .selected_rollout import execute_corpus_prefix
    from .timing_failure import SelectedRolloutTimingError, TimingFailureCode
    from .timing_report import build_selected_rollout_success
    from .timing_structured import selected_rollout_timing_structured_result

    try:
        writer.phase(BoundaryCataloguePhase.STARTUP)
        corpus = load_preset_game_corpus()
        writer.phase(BoundaryCataloguePhase.PREPARATION)
        writer.phase(BoundaryCataloguePhase.LOWERING)
        writer.phase(BoundaryCataloguePhase.COMPILATION)
        result = execute_corpus_prefix(
            config.num_games,
            hsm_enabled=config.hsm_enabled,
            corpus=corpus,
            event_sink=writer,
        )
        report = build_selected_rollout_success(
            result,
            corpus=corpus,
            hsm_enabled=config.hsm_enabled,
        )
        outcome = selected_rollout_timing_structured_result(report)["outcome"]
        if outcome.pop("kind", None) != "success":
            raise ValueError("timing worker built an invalid success outcome")
        writer.success(host_result=outcome)
        return 0
    except (OSError, RuntimeError, ValueError, SelectedRolloutTimingError) as error:
        payload = _timing_failure_payload(error)
        kind = (
            ProfileWorkerFailureKind.HSM_EVALUATION
            if payload["code"] == TimingFailureCode.HSM_RUNTIME.value
            else ProfileWorkerFailureKind.RUN_FAILURE
        )
        writer.failure(failure_type=kind.value, host_failure=payload)
        return 1


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run once and publish exactly one host-result or host-failure frame."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    args = parser.parse_args(argv)
    protocol_fd = int(os.environ[PROTOCOL_FD_ENV])
    os.set_inheritable(protocol_fd, False)
    with os.fdopen(protocol_fd, mode="wb", buffering=0) as stream:
        writer = ProtocolWriter(stream)
        try:
            config = decode_profile_config(args.config)
            if isinstance(config, SelectedRolloutTimingConfig):
                return _run_timing_worker(config, writer)
            return _run_boundary_worker(config, writer)
        except BaseException as error:
            try:
                writer.failure(
                    failure_type=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION.value,
                    host_failure=_unexpected_failure(error),
                )
            except (OSError, ValueError):
                pass
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
