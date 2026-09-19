"""CLI remote access and startup sequencing regression tests."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hanabi_live import cli
from tests.src.hanabi_live.cli_remote_test_support import (
    RemoteCliServices,
    record_link_prints,
    remote_config,
)


def test_remote_setup_starts_cloudflare_after_stack_start_and_prints_summary(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Keep tunnel startup after stack readiness and show one verified summary.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the remote setup starts cloudflare after stack start and prints summary
    # scenario and check its observable outcome.
    config_path = remote_config(tmp_path, 304, ["human", {"human": "remote"}, "random"])
    services = RemoteCliServices(
        tmp_path, 304, [2, 1, 0], {0: "local-human", 1: "remote-human"}
    )
    events, opened_urls = services.events, services.opened_urls
    tunnel_started = threading.Event()

    def start_stack() -> None:
        """Probe whether tunnel startup races the stack's readiness boundary."""
        # Preserve the start stack behavior used by this scenario.
        events.append("stack_start_begin")
        if tunnel_started.wait(timeout=0.2):
            events.append("tunnel_raced_stack_start")
        events.append("stack_start_end")

    services.stack_start_hook = start_stack
    services.tunnel_start_hook = tunnel_started.set
    services.install(monkeypatch)
    record_link_prints(monkeypatch, events)
    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(tmp_path / "replays"),
        ]
    )

    assert exit_code == 0
    assert "tunnel_raced_stack_start" not in events
    assert events.index("stack_start_end") < events.index("tunnel_started")
    assert events.index("tunnel_started") < events.index("tunnel_verified")
    assert events.index("tunnel_verified") > events.index("create_game")
    assert events.index("print_remote") > events.index("create_game")
    assert events.index("print_remote") > events.index("tunnel_verified")
    assert events.index("tunnel_shutdown") < events.index("stack_stopped")
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    _assert_remote_startup_summary(capsys.readouterr().out)


def test_play_multiple_remote_humans_share_one_cloudflare_base_with_distinct_links(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Share one verified tunnel while retaining distinct remote player credentials.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play multiple remote humans share one cloudflare base with distinct links
    # scenario and check its observable outcome.
    config_path = remote_config(
        tmp_path,
        306,
        [
            {"human": {"location": "remote", "name": "Alicia"}},
            {"human": {"location": "remote", "name": "Zach"}},
            "random",
        ],
    )
    services = RemoteCliServices(
        tmp_path, 306, [2, 1, 0], {0: "remote-human-a", 1: "remote-human-b"}
    )
    services.install(monkeypatch)
    events, tunnel_instances = services.events, services.tunnel_instances
    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(tmp_path / "replays"),
            "--no-browser",
        ]
    )

    assert exit_code == 0
    assert len(tunnel_instances) == 1
    assert events.count("tunnel_started") == 1
    assert events.count("tunnel_verified") == 1
    assert events.count("tunnel_shutdown") == 1
    assert events.index("tunnel_verified") < events.index("live_slice")
    assert events.index("live_slice") < events.index("tunnel_shutdown")
    assert events.index("tunnel_shutdown") < events.index("stack_stopped")
    output = capsys.readouterr().out
    assert "Remote human links" in output
    assert (
        f"{'Alicia':<16} https://quiet-river-123.trycloudflare.com/join/remote-human-a"
    ) in output
    assert (
        f"{'Zach':<16} https://quiet-river-123.trycloudflare.com/join/remote-human-b"
    ) in output
    assert output.count("https://quiet-river-123.trycloudflare.com/join/") == 2
    assert "remote-human-a" in output
    assert "remote-human-b" in output
    assert "http://127.0.0.1:8081/join/remote-human" not in output


def test_remote_setup_does_not_start_tunnel_when_stack_start_fails(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Leave an unstarted tunnel untouched when the stack owns startup failure cleanup.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    config_path = remote_config(tmp_path, 305, [{"human": "remote"}, "random"])
    services = RemoteCliServices(tmp_path, 305, [1, 0], {0: "remote-human"})
    events, tunnel_instances = services.events, services.tunnel_instances

    def fail_stack_start() -> None:
        """Fail at the external Compose readiness boundary."""
        # Preserve the fail stack start behavior used by this scenario.
        events.append("stack_failed")
        raise RuntimeError("stack startup failed")

    services.stack_start_hook = fail_stack_start
    services.install(monkeypatch)
    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(tmp_path / "replays"),
            "--no-browser",
        ]
    )

    assert exit_code == 1
    # Stack.start owns cleanup and ownership-release for its own failure path.
    assert events == ["stack_failed"]
    assert len(tunnel_instances) == 1
    assert not tunnel_instances[0].running
    assert tunnel_instances[0].shutdown_calls == 0
    output = capsys.readouterr()
    assert "Remote Human URL:" not in output.out
    assert "stack startup failed" in output.err


def test_remote_join_access_shuts_down_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch
) -> None:
    """Clean up a started tunnel when readiness verification is interrupted.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the remote join access shuts down on keyboard interrupt scenario and check
    # its observable outcome.
    events: list[str] = []

    class InterruptingTunnel:
        public_base_url = "https://quiet-river-123.trycloudflare.com"

        def __init__(
            self, *, compose_file: Path = Path("docker-compose.hanabi-live.yml")
        ):
            """Validate the ordinary tunnel construction arguments.

            Args:
                compose_file: Scenario value for compose file.
            """
            # Keep the scenario state on this double for later observations.
            assert compose_file == Path("docker-compose.hanabi-live.yml")

        def start(self) -> None:
            """Record successful startup before the interrupted verification."""
            # Preserve the start behavior used by this scenario.
            events.append("tunnel_started")

        def verify(self) -> None:
            """Interrupt the public reachability check."""
            # Preserve the verify behavior used by this scenario.
            events.append("tunnel_verify_interrupted")
            raise KeyboardInterrupt

        def shutdown(self) -> None:
            """Record cleanup after the interrupted startup sequence."""
            # Preserve the shutdown behavior used by this scenario.
            events.append("tunnel_shutdown")

    monkeypatch.setattr(cli, "CloudflareQuickTunnel", InterruptingTunnel)

    with pytest.raises(KeyboardInterrupt):
        cli._start_remote_join_access()

    assert events == [
        "tunnel_started",
        "tunnel_verify_interrupted",
        "tunnel_shutdown",
    ]


def test_remote_join_access_retries_unreachable_cloudflare_url(monkeypatch) -> None:
    """Replace an unreachable public address and retain the verified retry.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the remote join access retries unreachable cloudflare url scenario and check
    # its observable outcome.
    events: list[str] = []
    start_calls = 0

    class FlakyTunnel:
        public_base_url: str | None = None

        def __init__(
            self, *, compose_file: Path = Path("docker-compose.hanabi-live.yml")
        ):
            """Validate the ordinary tunnel construction arguments.

            Args:
                compose_file: Scenario value for compose file.
            """
            # Keep the scenario state on this double for later observations.
            assert compose_file == Path("docker-compose.hanabi-live.yml")

        def start(self) -> None:
            """Return an unreachable address first and a working address next."""
            # Preserve the start behavior used by this scenario.
            nonlocal start_calls
            start_calls += 1
            self.public_base_url = (
                "https://cached-nxdomain.trycloudflare.com"
                if start_calls == 1
                else "https://quiet-river-123.trycloudflare.com"
            )
            events.append(f"start:{self.public_base_url}")

        def verify(self) -> None:
            """Fail the first external reachability probe only."""
            # Preserve the verify behavior used by this scenario.
            events.append(f"verify:{self.public_base_url}")
            if self.public_base_url == "https://cached-nxdomain.trycloudflare.com":
                raise cli.CloudflareTunnelError(
                    "HTTP reachability check failed for Cloudflare Quick Tunnel."
                )

        def shutdown(self) -> None:
            """Record cleanup for the current public tunnel address."""
            # Preserve the shutdown behavior used by this scenario.
            events.append(f"shutdown:{self.public_base_url}")
            self.public_base_url = None

    monkeypatch.setattr(cli, "CloudflareQuickTunnel", FlakyTunnel)

    remote_access = cli._start_remote_join_access()
    assert remote_access.public_base_url == "https://quiet-river-123.trycloudflare.com"

    remote_access.shutdown()

    assert events == [
        "start:https://cached-nxdomain.trycloudflare.com",
        "verify:https://cached-nxdomain.trycloudflare.com",
        "shutdown:https://cached-nxdomain.trycloudflare.com",
        "start:https://quiet-river-123.trycloudflare.com",
        "verify:https://quiet-river-123.trycloudflare.com",
        "shutdown:https://quiet-river-123.trycloudflare.com",
    ]


def _assert_remote_startup_summary(output: str) -> None:
    """Check the complete ready summary without duplicate or internal service details.

    Args:
        output: Scenario value for output.
    """
    # Preserve the assert remote startup summary behavior used by this scenario.
    assert "Status: ready" in output
    assert "Startup complete" not in output
    assert "single_game single_game_304" not in output
    assert "Local human link" in output
    assert "Local human links" not in output
    assert f"{'Local Human':<16} http://127.0.0.1:8081/join/local-human" in output
    assert "Remote human link" in output
    assert "Remote human links" not in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert (
        output.count("https://quiet-river-123.trycloudflare.com/join/remote-human") == 1
    )
    assert "Remote Human URL:" not in output
    assert "Next steps" not in output
    assert "Keep this terminal open while the session is active." in output
    assert "Press Ctrl-C when finished to shut down the game." in output
    assert "/models" not in output
