"""Installed hsm-profiler closed workload-union behavior."""

import base64
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import pytest

from obl.obl_train.conventions.h_group.profiler.configuration import (
    parse_profile_args,
)
from obl.obl_train.conventions.h_group.profiler.protocol import (
    BOUNDARY_CATALOGUE_PHASES,
    BoundaryCataloguePhase,
)
from obl.obl_train.conventions.h_group.profiler.timing_configuration import (
    SelectedRolloutTimingConfig,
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


def test_bare_command_selects_one_hsm_enabled_corpus_game() -> None:
    """The smallest invocation normalizes to the fixed timing workload."""

    config = parse_profile_args(())

    assert config.workload.workload == "selected_rollout_timing"
    assert config.workload.num_games == 1
    assert config.workload.hsm_enabled is True
    assert config.workload.run_seed == 0
    assert config.workload.first_game_index == 0
    assert config.workload.num_players == 5
    assert config.workload.corpus_id == "willflame_hgroup_level1_5p_v1"


def test_full_corpus_timing_selects_the_exact_hsm_off_corpus_prefix() -> None:
    """Timing exposes only count and the static HSM executable selection."""

    config = parse_profile_args(
        ("--time-rollout", "--num-games", "10", "--disable-hsm")
    )

    assert config.workload.workload == "selected_rollout_timing"
    assert config.workload.num_games == 10
    assert config.workload.hsm_enabled is False
    assert tuple(
        range(
            config.workload.first_game_index,
            config.workload.first_game_index + config.workload.num_games,
        )
    ) == tuple(range(10))


@pytest.mark.parametrize("count", ("0", "11"))
def test_invalid_timing_count_fails_during_command_normalization(count: str) -> None:
    """No worker can launch for a count outside the immutable corpus."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--num-games", count))


def test_invalid_count_fails_before_worker_command_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Installed composition cannot construct or launch a worker for misuse."""

    from obl.obl_train.conventions.h_group.profiler import command

    launch = mock.Mock()
    monkeypatch.setattr(command, "profile_worker_command", launch)

    with pytest.raises(SystemExit):
        command.main(("--num-games", "0"))
    launch.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    (
        ("--time-rollout", "--inspect-boundary", "--preset-actions", ""),
        ("--time-rollout", "--preset-actions", ""),
        ("--inspect-boundary", "--preset-actions", "", "--num-games", "2"),
        ("--preset-actions", "", "--disable-hsm"),
        ("--seed", "1", "--run-seed", "2", "--preset-actions", ""),
    ),
)
def test_cross_workload_and_duplicate_logical_options_fail_plainly(
    arguments: tuple[str, ...],
) -> None:
    """Selectors and aliases never establish precedence or hide mistakes."""

    with pytest.raises(SystemExit):
        parse_profile_args(arguments)


def test_selector_free_boundary_options_require_the_boundary_history() -> None:
    """A boundary coordinate cannot be ignored by the default timing arm."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--seed", "2"))


@pytest.mark.parametrize(
    "boundary_arguments",
    (
        ("--seed", "0"),
        ("--game-index", "0"),
        ("--turn", "0"),
        ("--preset-actions", ""),
        ("--num-players", "5"),
        ("--show-search-choices",),
    ),
)
def test_explicit_timing_rejects_every_rich_boundary_input(
    boundary_arguments: tuple[str, ...],
) -> None:
    """Timing cannot acquire boundary coordinates, history, or search detail."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--time-rollout", *boundary_arguments))


def _encoded_payload(payload: object) -> str:
    """Encode independently specified JSON for the private process boundary."""

    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii")


def _mapping_keys(value: object) -> set[str]:
    """Collect exact JSON object keys without conflating key substrings."""

    if isinstance(value, dict):
        return set(value).union(*(_mapping_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_mapping_keys(item) for item in value))
    return set()


def _timing_payload() -> dict[str, object]:
    """Return the exact closed timing worker request field set."""

    return {
        "workload": "selected_rollout_timing",
        "num_games": 3,
        "hsm_enabled": False,
        "run_seed": 0,
        "first_game_index": 0,
        "num_players": 5,
        "corpus_id": "willflame_hgroup_level1_5p_v1",
    }


def test_timing_worker_request_round_trips_the_exact_closed_variant() -> None:
    """The worker receives the strict discriminator and fixed coordinates."""

    config = SelectedRolloutTimingConfig(num_games=3, hsm_enabled=False)

    encoded = encode_profile_config(config)

    assert json.loads(base64.urlsafe_b64decode(encoded)) == _timing_payload()
    assert decode_profile_config(encoded) == config


@pytest.mark.parametrize(
    "mutation",
    (
        lambda payload: payload.update({"unknown": 1}),
        lambda payload: payload.pop("num_games"),
        lambda payload: payload.update({"workload": "unknown"}),
        lambda payload: payload.update({"num_games": "3"}),
        lambda payload: payload.update({"num_games": True}),
        lambda payload: payload.update({"hsm_enabled": 1}),
        lambda payload: payload.update({"run_seed": 1}),
        lambda payload: payload.update({"replay_boundary": 0}),
    ),
)
def test_timing_worker_decoder_rejects_every_nonclosed_request(
    mutation: Callable[[dict[str, object]], object],
) -> None:
    """Missing, extra, mistyped, or invalid timing fields fail closed."""

    payload = _timing_payload()
    mutation(payload)

    with pytest.raises(ValueError):
        decode_profile_config(_encoded_payload(payload))


def _timing_success() -> dict[str, object]:
    """Return one complete independently specified timing worker success."""

    return {
        "context": {
            "corpus_id": "willflame_hgroup_level1_5p_v1",
            "corpus_version": 1,
            "run_seed": 0,
            "num_players": 5,
            "requested_game_count": 1,
            "game_indexes": [0],
            "game_seeds": [0],
            "jax_backend": "cpu",
            "jax_device": "test-cpu",
            "hsm_enabled": True,
            "measurement": (
                "instrumented_host_observed_concurrent_selected_action_hsm_makespan"
            ),
        },
        "timed_turns": [
            {"turn": 0, "active_game_seeds": [0], "duration_ns": 7}
        ],
        "summary": {
            "timed_turn_count": 1,
            "total_duration_ns": 7,
            "arithmetic_mean_duration_ns": 7.0,
        },
        "games": [
            {
                "corpus_case_id": "willflame_hgroup_level1_5p_v1_game_0",
                "game_index": 0,
                "game_seed": 0,
                "status": "completed",
                "action_count": 1,
                "terminal_timed_turn": 0,
                "authority_turn_count": 1,
                "canonical_transition_count": 1,
                "raw_jaxmarl_score": 1,
                "physical_fireworks_score": 1,
                "firework_heights": [1, 0, 0, 0, 0],
                "information_tokens": 8,
                "life_tokens": 3,
                "remaining_deck_count": 0,
                "raw_last_round_count": 1,
                "life_exhausted": False,
                "fireworks_complete": False,
                "deck_exhausted": True,
            }
        ],
    }


def _complete_corpus_timing_success() -> dict[str, object]:
    """Return a complete ten-game timing success from an external worker."""

    game_indexes = list(range(10))
    game_seeds = list(range(10))
    success = _timing_success()
    context = dict(success["context"])
    context.update(
        {
            "requested_game_count": 10,
            "game_indexes": game_indexes,
            "game_seeds": game_seeds,
            "hsm_enabled": False,
        }
    )
    game_template = dict(success["games"][0])
    success["context"] = context
    success["timed_turns"] = [
        {"turn": 0, "active_game_seeds": game_seeds, "duration_ns": 7}
    ]
    success["games"] = [
        {
            **game_template,
            "corpus_case_id": f"willflame_hgroup_level1_5p_v1_game_{game_seed}",
            "game_index": game_index,
            "game_seed": game_seed,
        }
        for game_index, game_seed in zip(game_indexes, game_seeds, strict=True)
    ]
    return success


def _run_timing_command(
    tmp_path: Path,
    *arguments: str,
    success_payload: dict[str, object] | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    """Run installed composition with a deterministic timing worker process."""

    worker = tmp_path / "timing_worker.py"
    payload = _timing_success() if success_payload is None else success_payload
    worker.write_text(
        protocol_worker_source(
            "send(1, {'phase': 'startup'})",
            "send(1, {'phase': 'preparation'})",
            "send(1, {'phase': 'lowering'})",
            "send(1, {'phase': 'compilation'})",
            "send(1, {'phase': 'execution'})",
            "send(3, {'event': 'start', 'turn': 0})",
            "send(3, {'event': 'complete', 'turn': 0, 'duration_ns': 7})",
            f"send(2, {{'outcome': 'success', 'host_result': {payload!r}}})",
        ),
        encoding="utf-8",
    )
    harness = tmp_path / "timing_harness.py"
    report_path = tmp_path / "timing.json"
    harness.write_text(
        "\n".join(
            (
                "import sys",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiler import command",
                f"worker = {(sys.executable, str(worker))!r}",
                "with mock.patch.object(command, 'profile_worker_command', return_value=worker):",
                "    raise SystemExit(command.main(tuple(sys.argv[1:])))",
            )
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        (sys.executable, str(harness), "--json-output", str(report_path), *arguments),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return completed, json.loads(report_path.read_text(encoding="utf-8"))


def test_installed_default_routes_timing_success_to_its_own_schema(
    tmp_path: Path,
) -> None:
    """A bare installed command publishes timing rather than boundary fields."""

    completed, report = _run_timing_command(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert report["schema_version"] == 1
    assert report["workload"] == "selected_rollout_timing"
    assert report["outcome"] == {"kind": "success", **_timing_success()}
    assert "TIMED TURNS" in completed.stdout
    assert "GAME COMPLETION" in completed.stdout
    assert "catalogue" not in json.dumps(report).lower()


def test_installed_explicit_timing_selector_routes_the_same_union_arm(
    tmp_path: Path,
) -> None:
    """The explicit selector preserves timing behavior instead of adding a mode."""

    completed, report = _run_timing_command(tmp_path, "--time-rollout")

    assert completed.returncode == 0, completed.stderr
    assert report["workload"] == "selected_rollout_timing"
    assert report["outcome"]["kind"] == "success"


def test_installed_timing_rejects_internally_inconsistent_success_atomically(
    tmp_path: Path,
) -> None:
    """Malformed worker success cannot publish partial timing evidence."""

    malformed = _timing_success()
    malformed["summary"] = {
        "timed_turn_count": 1,
        "total_duration_ns": 8,
        "arithmetic_mean_duration_ns": 8.0,
    }

    completed, report = _run_timing_command(tmp_path, success_payload=malformed)

    assert completed.returncode == 1
    assert report["outcome"]["kind"] == "failure"
    encoded = json.dumps(report).lower()
    for forbidden in ("timed_turns", "summary", "games"):
        assert forbidden not in encoded


def test_installed_hsm_off_accepts_complete_corpus_result(tmp_path: Path) -> None:
    """Validate all ten selected HSM-off games through the installed process."""

    completed, report = _run_timing_command(
        tmp_path,
        "--num-games",
        "10",
        "--disable-hsm",
        success_payload=_complete_corpus_timing_success(),
    )

    assert completed.returncode == 0, completed.stderr
    outcome = report["outcome"]
    expected_game_indexes = list(range(10))
    expected_game_seeds = list(range(10))
    assert outcome["kind"] == "success"
    assert outcome["context"]["game_indexes"] == expected_game_indexes
    assert outcome["context"]["game_seeds"] == expected_game_seeds
    assert outcome["context"]["hsm_enabled"] is False
    assert outcome["timed_turns"] == [
        {"turn": 0, "active_game_seeds": expected_game_seeds, "duration_ns": 7}
    ]
    assert outcome["summary"] == {
        "timed_turn_count": 1,
        "total_duration_ns": 7,
        "arithmetic_mean_duration_ns": 7.0,
    }
    assert [game["game_seed"] for game in outcome["games"]] == expected_game_seeds
    assert all(game["status"] == "completed" for game in outcome["games"])
    assert "HSM: disabled — instrumentation floor" in completed.stdout


def test_installed_legacy_boundary_preserves_exact_rich_contract(
    tmp_path: Path,
) -> None:
    """Retain only the rich boundary contract for the exact legacy invocation."""

    worker = tmp_path / "boundary_worker.py"
    worker.write_text(
        protocol_worker_source(
            *(
                f"send(1, {{'phase': '{phase.value}'}})"
                for phase in BOUNDARY_CATALOGUE_PHASES
            ),
            f"send(2, {{'outcome': 'success', 'host_result': {host_result()!r}}})",
        ),
        encoding="utf-8",
    )

    completed, report = run_command(tmp_path, (sys.executable, str(worker)))

    assert completed.returncode == 0, completed.stderr
    assert set(report) == {"schema_version", "outcome"}
    assert report["schema_version"] == 5
    outcome = report["outcome"]
    assert set(outcome) == {
        "kind",
        "coordinates",
        "played_actions",
        "turn_order",
        "players",
        "game_rows",
        "authority",
        "beliefs",
        "classifications",
        "summary",
        "calculation",
        "timings",
        "transfer",
        "replay",
        "catalogue",
        "resources",
        "terminal",
        "presentations",
    }
    assert outcome["kind"] == "success"
    assert outcome["played_actions"] == []
    assert "Discard card 0 (0)  ✓ FOLLOWS" in completed.stdout
    assert "Target: Known trash ✓" in completed.stdout
    assert "Exact solver invocations: 1" in completed.stdout
    keys = _mapping_keys(report)
    for timing_field in (
        "timed_turns",
        "games",
        "measurement",
        "hsm_enabled",
        "active_game_seeds",
        "duration_ns",
    ):
        assert timing_field not in keys
    for timing_heading in ("TIMED TURNS", "TIMING SUMMARY", "GAME COMPLETION"):
        assert timing_heading not in completed.stdout


@pytest.mark.jax
def test_installed_one_game_reaches_direct_execution_without_semantic_preflight(
    tmp_path: Path,
) -> None:
    """Complete requested games with real HSM-off timing and no timing ceiling."""

    report_path = tmp_path / "real-timing.json"
    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--num-games",
            "1",
            "--disable-hsm",
            "--json-output",
            str(report_path),
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120.0,
        check=False,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    outcome = report["outcome"]
    assert completed.returncode == 0, completed.stderr
    assert outcome["kind"] == "success"
    assert outcome["context"]["jax_backend"] == "cpu"
    assert outcome["context"]["hsm_enabled"] is False
    assert outcome["context"]["requested_game_count"] == 1
    assert outcome["context"]["game_indexes"] == [0]
    assert outcome["context"]["game_seeds"] == [0]
    assert "HSM: disabled — instrumentation floor" in completed.stdout
    phases = (
        "Starting the game",
        "Preparing the game state",
        "Preparing executable game logic",
        "Compiling the game logic",
        "Executing requested games",
    )
    assert all(phase in completed.stdout for phase in phases)
    assert [completed.stdout.index(phase) for phase in phases] == sorted(
        completed.stdout.index(phase) for phase in phases
    )
    assert "Semantically replay" not in completed.stdout
    timed_turns = outcome["timed_turns"]
    assert outcome["summary"]["timed_turn_count"] == 53
    assert [row["turn"] for row in timed_turns] == list(range(53))
    assert all(type(row["duration_ns"]) is int for row in timed_turns)
    assert all(row["duration_ns"] > 0 for row in timed_turns)
    assert [row["active_game_seeds"] for row in timed_turns] == [[0]] * 53
    exact_total = sum(row["duration_ns"] for row in timed_turns)
    assert outcome["summary"]["total_duration_ns"] == exact_total
    assert outcome["summary"]["arithmetic_mean_duration_ns"] == exact_total / 53
    assert [
        (
            game["game_seed"],
            game["status"],
            game["action_count"],
            game["terminal_timed_turn"],
            game["authority_turn_count"],
            game["canonical_transition_count"],
        )
        for game in outcome["games"]
    ] == [
        (0, "completed", 53, 52, 53, 53),
    ]


def test_installed_help_shows_every_canonical_and_compatibility_example() -> None:
    """Help makes both union arms and longer-history reuse discoverable."""

    completed = subprocess.run(
        ("uv", "run", "hsm-profiler", "--help"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )

    assert completed.returncode == 0
    for example in (
        "uv run hsm-profiler\n",
        "uv run hsm-profiler --time-rollout --num-games 10",
        "uv run hsm-profiler --num-games 3 --disable-hsm",
        "uv run hsm-profiler --inspect-boundary --preset-actions ''",
        "uv run hsm-profiler --preset-actions ''",
        "--preset-actions 28,6,9,4",
    ):
        assert example in completed.stdout
    assert completed.stderr == ""
