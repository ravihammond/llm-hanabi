from __future__ import annotations

import builtins
import io
import time


from hanabi_live import cli_cleanup, cli, cli_links, cli_output
from hanabi_live.layout import SeededInitialLayout

from tests.src.hanabi_live.cli_test_support import _TtyStringIO, _valid_deck


def test_play_prints_overview_before_resolving_seeded_layout(
    monkeypatch, capsys
) -> None:
    """Play prints overview before resolving seeded layout.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play prints overview before resolving seeded layout scenario and check
    # its observable outcome.
    events: list[str] = []
    original_print = builtins.print

    def recording_print(*args: object, **kwargs: object) -> None:
        """Recording print.

        Args:
            args: Positional values forwarded by the caller.
            kwargs: Keyword values forwarded by the caller.
        """
        # Preserve the recording print behavior used by this scenario.
        text = " ".join(str(arg) for arg in args)
        if text == "Hanabi Live":
            events.append("print_title")
        elif text == "Configuration":
            events.append("print_configuration")
        original_print(*args, **kwargs)

    def fake_layout(seed: int, *, num_players: int):
        """Fake layout.

        Args:
            seed: Scenario value for seed.
            num_players: Scenario value for num players.

        Returns:
            The value expected by this scenario's caller.
        """
        # Preserve the fake layout behavior used by this scenario.
        assert seed
        assert num_players == 3
        events.append("resolve_layout")
        return SeededInitialLayout(
            deck_order=_valid_deck(),
            seat_order=[0, 1, 2],
            roster_player_to_seat_id={0: "seat_0", 1: "seat_1", 2: "seat_2"},
        )

    monkeypatch.setattr(builtins, "print", recording_print)
    monkeypatch.setattr(cli, "resolve_seeded_initial_layout", fake_layout)

    exit_code = cli.main(
        [
            "--player1",
            "human",
            "--player2",
            "willflame",
            "--player3",
            "human.remote",
            "--no-start-stack",
        ]
    )

    assert exit_code == 0
    assert events.count("print_title") == 1
    assert events.index("print_title") < events.index("resolve_layout")
    assert events.index("print_configuration") < events.index("resolve_layout")
    output = capsys.readouterr().out
    assert "players: human.local, willflame.h-group.level1, human.remote" in output


def test_setup_status_formatter_uses_clockwise_two_character_indicators() -> None:
    """Setup status formatter uses clockwise two character indicators."""
    # Exercise the setup status formatter uses clockwise two character indicators scenario
    # and check its observable outcome.
    output = io.StringIO()

    assert cli_output._format_setup_indicator("wait", file=output) == "--"
    assert [
        cli_output._format_setup_indicator("running", file=output, running_frame=frame)
        for frame in range(4)
    ] == [": ", "\u02d9\u02d9", " :", ".."]
    assert cli_output._format_setup_indicator("done", file=output) == "OK"
    assert cli_output._format_setup_indicator("failed", file=output) == "!!"
    assert (
        cli_output._format_setup_status(
            "running",
            "Start Hanabi.live stack",
            "building local server",
            file=output,
            running_frame=0,
        )
        == "  :  Start Hanabi.live stack  building local server"
    )

    combined = "\n".join(
        cli_output._format_setup_status(status, "Start Hanabi.live stack", file=output)
        for status in ["wait", "running", "done", "failed"]
    )
    for old_status in ["[WAIT]", "[RUN ]", "[DONE]", "[FAIL]"]:
        assert old_status not in combined


def test_setup_indicator_color_ignores_no_color_in_interactive_terminal(
    monkeypatch,
) -> None:
    """Setup indicator color ignores no color in interactive terminal.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the setup indicator color ignores no color in interactive terminal scenario
    # and check its observable outcome.
    output = _TtyStringIO()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")

    assert (
        cli_output._format_setup_indicator("done", file=output) == "\033[32mOK\033[0m"
    )
    assert cli_output._style("OK", "32", file=output) == "OK"


def test_setup_reporter_noninteractive_output_prints_final_rows_only() -> None:
    """Setup reporter noninteractive output prints final rows only."""
    # Exercise the setup reporter noninteractive output prints final rows only scenario and
    # check its observable outcome.
    output = io.StringIO()
    reporter = cli_output._SetupReporter(
        [cli_output._SetupTask("stack", "Start Hanabi.live stack")],
        file=output,
        animation_interval_seconds=0.001,
    )

    with reporter:
        reporter.update("stack", "running", "building local server")
        reporter.update("stack", "done", "http://127.0.0.1:8081")

    text = output.getvalue()
    assert "\033[" not in text
    assert "building local server" not in text
    assert "  OK Start Hanabi.live stack  http://127.0.0.1:8081\n" in text


def test_setup_reporter_animates_running_rows_in_interactive_terminal(
    monkeypatch,
) -> None:
    """Setup reporter animates running rows in interactive terminal.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the setup reporter animates running rows in interactive terminal scenario and
    # check its observable outcome.
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    reporter = cli_output._SetupReporter(
        [cli_output._SetupTask("stack", "Start Hanabi.live stack")],
        file=output,
        animation_interval_seconds=0.001,
    )

    with reporter:
        reporter.update("stack", "running", "building local server")
        deadline = time.monotonic() + 1.0
        while "\033[34m..\033[0m" not in output.getvalue():
            if time.monotonic() > deadline:
                raise AssertionError("setup reporter did not animate running row")
            time.sleep(0.01)
        reporter.update("stack", "done", "http://127.0.0.1:8081")

    text = output.getvalue()
    assert "\033[1F" in text
    assert "\033[32mOK\033[0m Start Hanabi.live stack" in text
    assert reporter._animation_thread is not None
    assert not reporter._animation_thread.is_alive()


def test_setup_reporter_reveals_tasks_in_running_order_for_interactive_terminal(
    monkeypatch,
) -> None:
    """Setup reporter reveals tasks in running order for interactive terminal.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the setup reporter reveals tasks in running order for interactive terminal
    # scenario and check its observable outcome.
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    reporter = cli_output._SetupReporter(
        [
            cli_output._SetupTask("stack", "Start Hanabi.live stack"),
            cli_output._SetupTask("tunnel", "Start Cloudflare tunnel"),
            cli_output._SetupTask("verify_tunnel", "Verify public tunnel"),
        ],
        file=output,
        animation_interval_seconds=60,
    )

    with reporter:
        assert output.getvalue() == ""
        reporter.update("verify_tunnel", "done", "blocked")
        assert output.getvalue() == ""
        reporter.update("tunnel", "running", "waiting for Cloudflare")
        reporter.update("stack", "running", "building local server")
        reporter.update("tunnel", "done", "URL discovered")

    text = output.getvalue()
    assert "Verify public tunnel" not in text
    assert "Start Cloudflare tunnel" in text
    assert "Start Hanabi.live stack" in text
    assert text.rfind("Start Cloudflare tunnel") < text.rfind("Start Hanabi.live stack")


def test_cli_links_are_clickable_and_colored_in_interactive_terminal(
    monkeypatch,
) -> None:
    """Cli links are clickable and colored in interactive terminal.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the cli links are clickable and colored in interactive terminal scenario and
    # check its observable outcome.
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    link = cli_links._format_cli_link("https://example.test/join/player", file=output)

    assert link == (
        "\033]8;;https://example.test/join/player\033\\"
        "\033[34;4mhttps://example.test/join/player\033[0m"
        "\033]8;;\033\\"
    )


def test_shutdown_reporter_uses_setup_style(monkeypatch) -> None:
    """Shutdown reporter uses setup style.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the shutdown reporter uses setup style scenario and check its observable
    # outcome.
    output = io.StringIO()
    stopped = []

    class FakeStack:
        def stop(self, **_kwargs: object) -> None:
            """Record external service shutdown.

            Args:
                _kwargs: Scenario value for kwargs.
            """
            # Preserve the stop behavior used by this scenario.
            stopped.append(True)

    monkeypatch.setattr(cli.sys, "stderr", output)

    cli_cleanup._stop_stack_with_shutdown_reporter(
        FakeStack(),
        running_detail="Ctrl-C received",
    )

    text = output.getvalue()
    assert stopped == [True]
    assert text.startswith("\n\nShutdown\n")
    assert "Shutdown" in text
    assert "Ctrl-C received" not in text
    assert "  OK Stop Hanabi.live stack   stopped" in text


def test_join_link_section_pluralizes_only_for_multiple_rows() -> None:
    """Join link section pluralizes only for multiple rows."""
    # Exercise the join link section pluralizes only for multiple rows scenario and check
    # its observable outcome.
    output = io.StringIO()

    cli_links._print_join_link_section(
        "Local human link",
        [
            ("roster_player_0", "http://localhost:1212/join/a"),
            ("roster_player_1", "http://localhost:1212/join/b"),
        ],
        file=output,
    )
    cli_links._print_join_link_section(
        "Remote human link",
        [("roster_player_2", "https://example.test/join/c")],
        file=output,
    )

    text = output.getvalue()
    assert "Local human links" in text
    assert "Remote human link\n" in text
    assert "Remote human links" not in text
