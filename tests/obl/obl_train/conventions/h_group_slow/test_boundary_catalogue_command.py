"""Boundary Catalogue Inspection command and private worker contracts."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from obl.obl_train.conventions.h_group.profiler.boundary_catalogue import (
    BoundaryCatalogueInspectionConfig,
)
from obl.obl_train.conventions.h_group.profiler.configuration import (
    parse_profile_args,
)
from obl.obl_train.conventions.h_group.profiler.protocol import (
    BOUNDARY_CATALOGUE_PHASES,
    MAX_CONFIG_PAYLOAD_BYTES,
    BoundaryCataloguePhase,
)
from obl.obl_train.conventions.h_group.profiler.worker import (
    decode_profile_config,
    encode_profile_config,
)
from tests.obl.obl_train.conventions.h_group.profiler_command_test_support import (
    host_result,
    protocol_worker_source,
    run_command,
)


def _encoded_payload(payload: object) -> str:
    """Encode one test-owned JSON payload for the private worker seam."""

    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii")


def _valid_worker_payload() -> dict[str, object]:
    """Return an independently specified boundary worker request."""

    return {
        "workload": "boundary_catalogue_inspection",
        "run_seed": 0,
        "game_index": 0,
        "replay_boundary": 1,
        "preset_action_ids": [5],
        "num_players": 2,
        "include_search_choices": False,
    }


def test_boundary_configuration_separates_semantics_from_shared_controls() -> None:
    """Boundary coordinates do not own output or supervision controls."""

    config = parse_profile_args(
        (
            "--inspect-boundary",
            "--preset-actions",
            "",
            "--json-output",
            "result.json",
            "--timeout-seconds",
            "7",
            "--heartbeat-interval-seconds",
            "2",
            "--sample-interval-seconds",
            "0.5",
            "--termination-grace-seconds",
            "1",
        )
    )

    assert config.workload.workload == "boundary_catalogue_inspection"
    assert config.workload.replay_boundary == 0
    assert config.workload.preset_action_ids == ()
    assert config.shared.json_output == "result.json"
    assert config.shared.timeout_seconds == 7.0
    assert config.shared.heartbeat_interval_seconds == 2.0
    assert config.shared.sample_interval_seconds == 0.5
    assert config.shared.termination_grace_seconds == 1.0
    for shared_name in (
        "json_output",
        "timeout_seconds",
        "heartbeat_interval_seconds",
        "sample_interval_seconds",
        "termination_grace_seconds",
    ):
        assert not hasattr(config.workload, shared_name)


def test_boundary_worker_request_has_one_closed_discriminated_field_set() -> None:
    """The worker receives only boundary-owned semantic request fields."""

    encoded = encode_profile_config(
        BoundaryCatalogueInspectionConfig(
            run_seed=3,
            game_index=4,
            replay_boundary=1,
            preset_action_ids=(5,),
            num_players=3,
            include_search_choices=True,
        )
    )

    payload = json.loads(base64.urlsafe_b64decode(encoded))
    assert payload == {
        "workload": "boundary_catalogue_inspection",
        "run_seed": 3,
        "game_index": 4,
        "replay_boundary": 1,
        "preset_action_ids": [5],
        "num_players": 3,
        "include_search_choices": True,
    }


def test_largest_boundary_worker_request_remains_bounded_and_round_trips() -> None:
    """The greatest supported boundary fits and decodes without coercion."""

    config = BoundaryCatalogueInspectionConfig(
        replay_boundary=89,
        preset_action_ids=(5,) * 89,
        num_players=2,
        include_search_choices=True,
    )

    encoded = encode_profile_config(config)

    assert len(base64.urlsafe_b64decode(encoded)) <= MAX_CONFIG_PAYLOAD_BYTES
    assert decode_profile_config(encoded) == config
    with pytest.raises(ValueError, match="size bound"):
        decode_profile_config("A" * (MAX_CONFIG_PAYLOAD_BYTES * 2))


@pytest.mark.parametrize(
    "mutation",
    (
        lambda payload: payload.update({"unknown": 1}),
        lambda payload: payload.pop("game_index"),
        lambda payload: payload.update({"workload": "selected_rollout_timing"}),
        lambda payload: payload.update({"run_seed": "0"}),
        lambda payload: payload.update({"run_seed": True}),
        lambda payload: payload.update({"preset_action_ids": [True]}),
        lambda payload: payload.update({"include_search_choices": 1}),
        lambda payload: payload.update({"seed": payload["run_seed"]}),
        lambda payload: payload.update({"num_games": 1, "hsm_enabled": True}),
    ),
    ids=(
        "unknown-field",
        "missing-field",
        "invalid-discriminator",
        "wrong-coordinate-type",
        "boolean-coordinate",
        "boolean-action-id",
        "wrong-boolean-type",
        "duplicate-logical-alias",
        "cross-workload-options",
    ),
)
def test_boundary_worker_decoder_rejects_nonclosed_requests(
    mutation: Callable[[dict[str, object]], object],
) -> None:
    """Malformed or mixed worker requests fail closed without coercion."""

    payload = _valid_worker_payload()
    mutation(payload)

    with pytest.raises(ValueError):
        decode_profile_config(_encoded_payload(payload))


def test_boundary_worker_decoder_rejects_duplicate_json_fields() -> None:
    """Physical JSON duplicates cannot acquire last-value precedence."""

    raw = json.dumps(_valid_worker_payload(), separators=(",", ":"))
    duplicated = raw.replace('"run_seed":0', '"run_seed":0,"run_seed":1')
    encoded = base64.urlsafe_b64encode(duplicated.encode("utf-8")).decode("ascii")

    with pytest.raises(ValueError, match="malformed"):
        decode_profile_config(encoded)


@pytest.mark.parametrize("selector", ((), ("--inspect-boundary",)))
def test_boundary_selector_and_exact_legacy_invocation_are_supported(
    selector: tuple[str, ...],
) -> None:
    """Explicit and exact selector-free empty-preset forms select boundary work."""

    config = parse_profile_args((*selector, "--preset-actions", ""))

    assert config.workload.workload == "boundary_catalogue_inspection"
    assert config.workload.replay_boundary == 0


@pytest.mark.parametrize(
    ("arguments", "expected"),
    (
        (("--seed", "7"), (7, 0, ())),
        (("--run-seed=7",), (7, 0, ())),
        (("--turn", "1", "--preset-actions", "5"), (0, 1, (5,))),
        (("--replay-boundary=1", "--preset-action-ids=5"), (0, 1, (5,))),
    ),
)
def test_boundary_coordinate_aliases_remain_behaviorally_supported(
    arguments: tuple[str, ...],
    expected: tuple[int, int, tuple[int, ...]],
) -> None:
    """Every retained spelling reaches the same semantic coordinates."""

    if not any(argument.startswith("--preset-action") for argument in arguments):
        arguments = (*arguments, "--preset-actions", "")
    config = parse_profile_args(("--inspect-boundary", *arguments))

    assert (
        config.workload.run_seed,
        config.workload.replay_boundary,
        config.workload.preset_action_ids,
    ) == expected


@pytest.mark.parametrize(
    "arguments",
    (
        ("--seed", "1", "--run-seed", "2"),
        ("--turn=1", "--replay-boundary=1"),
        ("--preset-actions", "", "--preset-action-ids", ""),
    ),
)
def test_duplicate_boundary_aliases_are_rejected_without_precedence(
    arguments: tuple[str, ...],
) -> None:
    """Supplying two spellings of one coordinate is always a usage error."""

    if not any(argument.startswith("--preset-action") for argument in arguments):
        arguments = (*arguments, "--preset-actions", "5")
    with pytest.raises(SystemExit):
        parse_profile_args(("--inspect-boundary", *arguments))


def test_boundary_history_uses_requested_prefix_and_rejects_shorter_input() -> None:
    """A reusable history truncates to the boundary but cannot be too short."""

    config = parse_profile_args(
        (
            "--inspect-boundary",
            "--turn",
            "2",
            "--preset-actions",
            "28,6,9,4",
            "--num-players",
            "5",
        )
    )

    assert config.workload.preset_action_ids == (28, 6)
    with pytest.raises(SystemExit):
        parse_profile_args(("--turn", "2", "--preset-actions", "5"))


@pytest.mark.parametrize(
    ("num_players", "greatest_action_id"),
    ((2, 19), (3, 29), (4, 37), (5, 47)),
)
def test_boundary_topologies_retain_their_non_noop_action_ranges(
    num_players: int,
    greatest_action_id: int,
) -> None:
    """Every standard topology accepts its last action and rejects NOOP."""

    config = BoundaryCatalogueInspectionConfig(
        replay_boundary=1,
        preset_action_ids=(greatest_action_id,),
        num_players=num_players,
    )

    assert config.num_players == num_players
    with pytest.raises(ValueError, match="action range"):
        BoundaryCatalogueInspectionConfig(
            replay_boundary=1,
            preset_action_ids=(greatest_action_id + 1,),
            num_players=num_players,
        )


@pytest.mark.parametrize("selector", ((), ("--inspect-boundary",)))
def test_boundary_process_retains_rich_text_and_structured_ownership(
    tmp_path: Path,
    selector: tuple[str, ...],
) -> None:
    """Explicit and compatibility processes publish only the boundary schema."""

    boundary_host_result = host_result()
    worker = tmp_path / "successful_boundary_worker.py"
    worker.write_text(
        protocol_worker_source(
            *(
                f"send(1, {{'phase': '{phase.value}'}})"
                for phase in BOUNDARY_CATALOGUE_PHASES
            ),
            (
                "send(2, {'outcome': 'success', 'host_result': "
                f"{boundary_host_result!r}}})"
            ),
        ),
        encoding="utf-8",
    )

    completed, report = run_command(
        tmp_path, (sys.executable, str(worker)), *selector
    )

    outcome = report["outcome"]
    assert completed.returncode == 0, completed.stderr
    assert report["schema_version"] == 5
    assert outcome["kind"] == "success"
    assert outcome["played_actions"] == []
    for owned_field in (
        "catalogue",
        "beliefs",
        "classifications",
        "calculation",
        "replay",
        "resources",
        "presentations",
    ):
        assert owned_field in outcome
    for timing_field in (
        "timed_turns",
        "game_completions",
        "measurement",
        "num_games",
        "hsm_enabled",
    ):
        assert timing_field not in outcome
    assert "Discard card 0 (0)  ✓ FOLLOWS" in completed.stdout
    assert "Target: Known trash ✓" in completed.stdout
    assert "Exact solver invocations: 1" in completed.stdout


def test_installed_help_exposes_explicit_boundary_and_compatibility_options() -> None:
    """Help retains boundary coordinates, output, safety, and explicit selection."""

    completed = subprocess.run(
        ("uv", "run", "hsm-profiler", "--help"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )

    assert completed.returncode == 0
    for public_option in (
        "--inspect-boundary",
        "--preset-actions ACTIONS",
        "--json-output PATH",
        "--timeout-seconds SECONDS",
        "--show-search-choices",
    ):
        assert public_option in completed.stdout
    for private_surface in ("tensor", "collector", "telemetry transport"):
        assert private_surface not in completed.stdout.lower()
    assert completed.stderr == ""
