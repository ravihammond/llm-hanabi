"""Execute one private bounded profiler worker."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import sys
from typing import Any

from .boundary_catalogue import (
    BOUNDARY_CATALOGUE_INSPECTION,
    BoundaryCatalogueInspectionConfig,
)
from .host import failed_host_run
from .protocol import (
    MAX_CONFIG_PAYLOAD_BYTES,
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProtocolWriter,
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


def encode_profile_config(config: BoundaryCatalogueInspectionConfig) -> str:
    """Encode one closed Boundary Catalogue Inspection worker request."""

    payload = {
        "workload": config.workload,
        "run_seed": config.run_seed,
        "game_index": config.game_index,
        "replay_boundary": config.replay_boundary,
        "preset_action_ids": config.preset_action_ids,
        "num_players": config.num_players,
        "include_search_choices": config.include_search_choices,
    }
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


def decode_profile_config(encoded: str) -> BoundaryCatalogueInspectionConfig:
    """Decode and strictly revalidate one closed boundary worker request."""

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
    if set(raw) != _BOUNDARY_REQUEST_FIELDS:
        raise ValueError("profiler worker request fields are malformed")
    if raw["workload"] != BOUNDARY_CATALOGUE_INSPECTION:
        raise ValueError("profiler worker request workload is invalid")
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


def worker_command(
    config: BoundaryCatalogueInspectionConfig,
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


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run once and publish exactly one host-result or host-failure frame."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    args = parser.parse_args(argv)
    protocol_fd = int(os.environ[PROTOCOL_FD_ENV])
    os.set_inheritable(protocol_fd, False)
    from .execution import run_boundary_catalogue_inspection

    with os.fdopen(protocol_fd, mode="wb", buffering=0) as stream:
        writer = ProtocolWriter(stream)
        try:
            config = decode_profile_config(args.config)
            try:
                result = run_boundary_catalogue_inspection(
                    config, phase_callback=writer.phase
                )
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
            writer.failure(
                failure_type=result.failure_type,
                host_failure=result.payload,
            )
            return 1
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
