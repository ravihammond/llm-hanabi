"""Verify ordinary CLI stack startup, replacement, and cleanup behavior."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import pytest

from hanabi_live import cli
from hanabi_live import stack as stack_module
from hanabi_live.control_api import CreatedSingleGame
from hanabi_live.layout import SeededInitialLayout
from tests.src.hanabi_live.cli_test_support import _valid_deck


@dataclass
class PlayHarness:
    """Record the external layout, stack, authority, and game-runner boundaries."""

    directory: Path
    expected_seed: int | None = None
    compose_path: Path = Path("docker-compose.hanabi-live.yml")
    token: str = "token"
    initially_running: bool = False
    deck: list[tuple[int, int]] = field(default_factory=_valid_deck)
    seeds: list[int] = field(default_factory=list)
    payloads: list[dict] = field(default_factory=list)
    started: list = field(default_factory=list)
    stopped: list = field(default_factory=list)
    lifecycle: list[str] = field(default_factory=list)
    timeouts: list[float | None] = field(default_factory=list)
    delays: list[float] = field(default_factory=list)

    def install(self, monkeypatch) -> None:
        """Install external doubles while keeping CLI orchestration real.

        Args:
            monkeypatch: Pytest fixture that restores patched service boundaries.
        """

        # Replace external services while exercising the real CLI orchestration.
        monkeypatch.setattr(cli, "resolve_seeded_initial_layout", self.layout)
        monkeypatch.setattr(cli, "DockerComposeStack", partial(RecordedStack, self))
        monkeypatch.setattr(
            cli, "ResearchControlClient", partial(RecordedAuthority, self)
        )
        monkeypatch.setattr(cli, "run_persistent_single_game", self.run_game)
        monkeypatch.setattr(cli.secrets, "token_urlsafe", lambda _n: self.token)

    def layout(self, seed: int, *, num_players: int) -> SeededInitialLayout:
        """Return the expected two-player layout and record seed resolution.

        Args:
            seed: Selected public game seed for this scenario.
            num_players: Requested number of players in the resolved layout.

        Returns:
            Recorded initial deck and seat layout.
        """

        # Validate the requested seed and player count before returning the recorded layout.
        if self.expected_seed is not None:
            assert seed == self.expected_seed
        assert num_players == 2
        self.seeds.append(seed)
        return SeededInitialLayout(
            deck_order=self.deck,
            seat_order=[1, 0],
            roster_player_to_seat_id={0: "seat_1", 1: "seat_0"},
        )

    def run_game(self, *, timeout_seconds, bot_action_delay_seconds, **_kwargs) -> Path:
        """Observe runner settings and produce its normal replay notification.

        Args:
            timeout_seconds: Requested game-runner timeout.
            bot_action_delay_seconds: Requested delay before bot actions.
            _kwargs: Unused external-service keyword arguments.

        Returns:
            Expected replay path reported by the game runner.
        """

        # Record runner settings before returning the expected replay location.
        self.timeouts.append(timeout_seconds)
        self.delays.append(bot_action_delay_seconds)
        replay_path = self.directory / "replay.json"
        print(f"replay written: {replay_path}")
        return replay_path


class RecordedStack:
    """Record startup and cleanup of the stack owned by each CLI invocation."""

    control_base_url = "http://127.0.0.1:8081"

    def __init__(self, harness, *, compose_file, control_port):
        """Validate the requested Compose configuration and port.

        Args:
            harness: Scenario recorder shared by the service doubles.
            compose_file: Selected Compose configuration path.
            control_port: Requested local control API port.
        """

        # Validate the supplied service settings before retaining this scenario harness.
        assert compose_file == harness.compose_path
        assert control_port == 8081
        self.harness = harness
        self.control_port = control_port
        self.running = harness.initially_running

    def is_control_api_running(self) -> bool:
        """Expose whether this scenario begins with a running authority.

        Returns:
            Whether the scenario authority is currently running.
        """

        # Expose the recorded running state without contacting an authority.
        return self.running

    def start(self) -> None:
        """Record stack startup and its resulting running state.
        """

        # Record ownership of the started stack before marking its authority available.
        self.harness.lifecycle.append("started")
        self.harness.started.append(self)
        self.running = True

    def stop(self, **_kwargs) -> None:
        """Record cleanup of the same stack instance.

        Args:
            _kwargs: Unused external-service keyword arguments.
        """

        # Record cleanup of this stack before marking its authority unavailable.
        self.harness.lifecycle.append("stopped")
        self.harness.stopped.append(self)
        self.running = False


class RecordedAuthority:
    """Record the resolved startup payload at the external authority boundary."""

    def __init__(self, harness, *, base_url, admin_token):
        """Validate the selected authority and newly generated admin token.

        Args:
            harness: Scenario recorder shared by the service doubles.
            base_url: Selected authority API URL.
            admin_token: Generated token used to create the game.
        """

        # Validate the supplied service settings before retaining this scenario harness.
        assert base_url == "http://127.0.0.1:8081"
        assert admin_token == harness.token
        self.harness = harness

    def create_single_game(self, payload: dict) -> CreatedSingleGame:
        """Return the created game with its local human join link.

        Args:
            payload: Resolved game creation request.

        Returns:
            Created game details and local human join link.
        """

        # Record the request before constructing the same seeded-game response.
        self.harness.payloads.append(payload)
        seed = payload["game"]["game_seed"]
        return CreatedSingleGame(
            game_id=f"single_game_{seed}",
            mode="single_game",
            game_seed=seed,
            layout_source="payload",
            seat_order=[1, 0],
            join_links={
                "roster_player_0": "http://127.0.0.1:8081/join/roster_player_0"
            },
        )


def _write_config(directory: Path, seed: int, *, bot="random", game_index=0) -> Path:
    """Write a minimal human-and-bot game configuration for CLI execution.

    Args:
        directory: Temporary directory for the generated configuration.
        seed: Selected public game seed for this scenario.
        bot: Configured bot player or model specification.
        game_index: Game offset combined with the run seed.

    Returns:
        Path to the generated configuration.
    """

    # Serialize the selected game and player settings into a temporary configuration.
    config_path = directory / "play.yaml"
    config_path.write_text(
        json.dumps(
            {
                "mode": "single_game",
                "game": {"seed": seed, "game_index": game_index},
                "players": ["human", bot],
            }
        )
    )
    return config_path


def test_build_command_builds_compose_images(monkeypatch) -> None:
    """The build command requests the configured project's Compose images.

    Args:
        monkeypatch: Pytest fixture that restores patched service boundaries.
    """

    # Record the Compose command before checking its complete configured argument list.
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        """Record the external Compose invocation without starting Docker.

        Args:
            command: External command requested by stack orchestration.
            _kwargs: Unused external-service keyword arguments.

        Returns:
            Successful completed-process record for the supplied command.
        """

        # Collect the requested command and return a successful external-process result.
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(stack_module.subprocess, "run", fake_run)
    assert cli.main(["build"]) == 0
    assert calls == [
        [
            "docker",
            "compose",
            "--project-name",
            "llm-hanabi",
            "--env-file",
            "configs/hanabi_live/hanabi-live.local.env",
            "-f",
            "docker-compose.hanabi-live.yml",
            "build",
        ]
    ]


def test_play_help_does_not_expose_build_cache_flags(capsys) -> None:
    """Play help omits obsolete build-cache options.

    Args:
        capsys: Pytest fixture that captures CLI output.
    """

    # Capture ordinary help before checking that obsolete options remain absent.
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["play", "--help"])
    assert help_exit.value.code == 0
    help_output = capsys.readouterr().out
    assert "--no-build-stack" not in help_output
    assert "--build-stack" not in help_output


def test_play_cli_does_not_expose_runner_selection(capsys) -> None:
    """Play uses its supported runner without exposing a runner selector.

    Args:
        capsys: Pytest fixture that captures CLI output.
    """

    # Check help and parser rejection for the retired runner selector.
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["play", "--help"])
    assert help_exit.value.code == 0
    help_output = capsys.readouterr().out
    assert "--runner" not in help_output
    assert "native" not in help_output
    with pytest.raises(SystemExit) as parse_exit:
        cli.main(["play", "--runner", "compose", "--no-start-stack"])
    assert parse_exit.value.code == 2
    assert "unrecognized arguments: --runner" in capsys.readouterr().err


def test_local_model_bot_configs_run_through_compose_stack(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Seeded and unseeded model configurations resolve seeds and own their stacks.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
        capsys: Pytest fixture that captures CLI output.
    """

    # Keep shared model orchestration covered without depending on archived checkpoints.
    harness = PlayHarness(tmp_path)
    harness.install(monkeypatch)
    for index, game in enumerate(({}, {"game": {"seed": 1300}})):
        config_path = tmp_path / f"model_{index}.json"
        config_path.write_text(
            json.dumps({
                "mode": "single_game",
                "players": ["human", {"model": "runs/example"}],
                **game,
            }),
            encoding="utf-8",
        )
        assert (
            cli.main(
                [
                    "play",
                    "--config",
                    str(config_path),
                    "--replay-dir",
                    str(tmp_path),
                    "--no-browser",
                    "--bot-action-delay",
                    "0",
                ]
            )
            == 0
        )
    assert "generated seed:" in capsys.readouterr().out
    assert [stack.control_port for stack in harness.started] == [8081, 8081]
    assert [stack.control_port for stack in harness.stopped] == [8081, 8081]
    assert harness.timeouts == [None, None]
    assert len(harness.seeds) == 2
    assert harness.payloads[0]["game"]["seed"] == harness.seeds[0]
    assert harness.payloads[0]["game"]["game_index"] == 0
    assert harness.payloads[1]["game"]["seed"] == harness.seeds[1]
    assert harness.payloads[1]["game"]["game_index"] == 0
    assert harness.payloads[1]["game"]["game_seed"] == harness.seeds[1]
    assert [p["roster_players"][1]["runtime"]["path"] for p in harness.payloads] == [
        "runs/example",
        "runs/example",
    ]


def _run_existing_stack(tmp_path, monkeypatch, *, seed: int) -> PlayHarness:
    """Exercise ordinary play against an already running stack.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
        seed: Selected public game seed for this scenario.

    Returns:
        Harness containing the recorded replacement lifecycle.
    """

    # Start with an existing authority and observe the normal replacement lifecycle.
    config_path = _write_config(tmp_path, seed)
    harness = PlayHarness(tmp_path, seed, token="fresh-token", initially_running=True)
    harness.install(monkeypatch)
    assert (
        cli.main(
            [
                "play",
                "--config",
                str(config_path),
                "--no-browser",
                "--bot-action-delay",
                "0",
            ]
        )
        == 0
    )
    assert harness.lifecycle == ["started", "stopped"]
    return harness


def _assert_replacement_output(output: str, seed: int) -> None:
    """Check the normal startup presentation without separate replacement stages.

    Args:
        output: Captured startup presentation.
        seed: Selected public game seed for this scenario.
    """

    # Check the existing presentation without adding a separate replacement phase.
    assert "stopping existing stack" not in output
    assert "Previous Session Cleanup" not in output
    assert "Stop previous Hanabi.live services" not in output
    assert "Start Hanabi.live stack" in output
    assert "Create single game" in output
    assert f"single_game_{seed}" in output


def test_play_delegates_existing_stack_replacement_to_stack_start(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Stack startup owns replacement when no admin token already exists.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
        capsys: Pytest fixture that captures CLI output.
    """

    # Clear an old token before checking that stack startup owns replacement.
    monkeypatch.delenv("HANABI_LIVE_ADMIN_TOKEN", raising=False)
    _run_existing_stack(tmp_path, monkeypatch, seed=1300)
    output = capsys.readouterr().out
    _assert_replacement_output(output, 1300)
    assert "Startup" in output
    assert "\nSetup\n" not in output


def test_play_delegates_existing_stack_replacement_even_with_admin_token(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A stale admin token does not bypass ordinary stack replacement.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
        capsys: Pytest fixture that captures CLI output.
    """

    # Keep a stale token present and verify that the same replacement path still runs.
    monkeypatch.setenv("HANABI_LIVE_ADMIN_TOKEN", "stale-token")
    _run_existing_stack(tmp_path, monkeypatch, seed=1301)
    _assert_replacement_output(capsys.readouterr().out, 1301)


def test_play_starts_stack_and_creates_single_game(
    tmp_path, monkeypatch, capsys
) -> None:
    """Play starts its configured stack and forwards the resolved game layout.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
        capsys: Pytest fixture that captures CLI output.
    """

    # Resolve the configured layout through recorded services before checking startup and output.
    config_path = _write_config(tmp_path, 300, bot={"model": "/models/random"})
    compose_path = tmp_path / "compose.yml"
    compose_path.write_text("services: {}\n")
    harness = PlayHarness(tmp_path, 300, compose_path, deck=[(0, 0)] * 3 + [(0, 1)] * 2)
    harness.install(monkeypatch)
    assert (
        cli.main(
            [
                "play",
                "--config",
                str(config_path),
                "--compose-file",
                str(compose_path),
                "--no-browser",
            ]
        )
        == 0
    )
    assert len(harness.started) == 1
    assert harness.stopped == harness.started
    assert harness.delays == [cli.DEFAULT_BOT_ACTION_DELAY_SECONDS]
    assert harness.payloads[0]["game"]["game_seed"] == 300
    assert harness.payloads[0]["seeded_initial_layout"]["seat_order"] == [1, 0]
    output = capsys.readouterr().out
    assert "Create single game" in output
    assert "single_game_300" in output
    assert "  join Local Human: http://127.0.0.1:8081/join/roster_player_0" in output
    assert f"replay written: {tmp_path / 'replay.json'}" in output


def test_play_interrupt_stops_stack_started_by_this_invocation(
    tmp_path: Path, monkeypatch
) -> None:
    """An interrupted game cleans up the stack created by that invocation.

    Args:
        tmp_path: Isolated temporary directory supplied by pytest.
        monkeypatch: Pytest fixture that restores patched service boundaries.
    """

    # Interrupt the game boundary and check cleanup of the stack this invocation owns.
    config_path = _write_config(tmp_path, 400, game_index=7)
    harness = PlayHarness(tmp_path, 407)
    harness.install(monkeypatch)

    def interrupting_live_slice(**_kwargs) -> Path:
        """Interrupt at the external game runner boundary.

        Args:
            _kwargs: Unused external-service keyword arguments.
        """

        # Raise at the external runner boundary to exercise the CLI cleanup path.
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_persistent_single_game", interrupting_live_slice)
    monkeypatch.setattr(cli.webbrowser, "open", lambda _url: None)
    assert cli.main(["play", "--config", str(config_path)]) == 130
    assert len(harness.started) == 1
    assert harness.stopped == harness.started
