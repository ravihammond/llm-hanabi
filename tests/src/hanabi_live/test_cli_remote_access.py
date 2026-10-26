"""CLI remote access and startup sequencing regression tests."""

from __future__ import annotations

from pathlib import Path

from hanabi_live import cli
from tests.src.hanabi_live.cli_remote_test_support import (
    RemoteCliServices,
    record_link_prints,
    remote_config,
)


def test_play_rewrites_only_remote_human_links_through_verified_cloudflare(
    tmp_path, monkeypatch, capsys
) -> None:
    """Rewrite remote participant URLs only after public tunnel verification.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play rewrites only remote human links through verified cloudflare
    # scenario and check its observable outcome.
    config_path = remote_config(
        tmp_path,
        301,
        [
            {"human": {"name": "Ravi"}},
            {"human": {"location": "remote", "name": "Alicia"}},
            {"model": "/models/random"},
        ],
    )
    compose_path = tmp_path / "compose.yml"
    compose_path.write_text("services: {}\n")
    services = RemoteCliServices(
        tmp_path,
        301,
        [2, 1, 0],
        {0: "local-human", 1: "remote-human"},
        compose_path=compose_path,
    )
    services.deck_order = [(0, 0)] * 3 + [(0, 1)] * 2
    services.install(monkeypatch)
    lifecycle, created_payloads, opened_urls = (
        services.events,
        services.created_payloads,
        services.opened_urls,
    )
    exit_code = cli.main(
        ["play", "--config", str(config_path), "--compose-file", str(compose_path)]
    )

    assert exit_code == 0
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert created_payloads[0]["roster_players"][1]["location"] == "remote"
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verified")
    assert lifecycle.index("tunnel_verified") < lifecycle.index("tunnel_shutdown")
    assert lifecycle.index("tunnel_shutdown") < lifecycle.index("stack_stopped")
    output = capsys.readouterr().out
    assert f"{'Ravi':<16} http://127.0.0.1:8081/join/local-human" in output
    assert (
        f"{'Alicia':<16} https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output
    assert "Remote Human URL:" not in output
    assert "/models/random" not in output


def test_play_prints_summary_and_opens_local_human_after_remote_verification(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Publish participant links and open the local browser after remote readiness.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play prints summary and opens local human after remote verification
    # scenario and check its observable outcome.
    config_path = remote_config(tmp_path, 303, ["human", {"human": "remote"}])
    compose_path = tmp_path / "compose.yml"
    compose_path.write_text("services: {}\n")
    services = RemoteCliServices(
        tmp_path,
        303,
        [1, 0],
        {0: "local-human", 1: "remote-human"},
        compose_path=compose_path,
    )
    services.runner_error = KeyboardInterrupt()
    services.install(monkeypatch)
    events, opened_urls = services.events, services.opened_urls
    record_link_prints(monkeypatch, events)
    exit_code = cli.main(
        ["play", "--config", str(config_path), "--compose-file", str(compose_path)]
    )

    assert exit_code == 130
    assert opened_urls == ["http://127.0.0.1:8081/join/local-human"]
    assert events.index("print_local") > events.index("tunnel_verified")
    assert events.index("open_local") > events.index("tunnel_verified")
    assert events.index("print_remote") > events.index("tunnel_verified")
    output = capsys.readouterr().out
    assert f"{'Local Human':<16} http://127.0.0.1:8081/join/local-human" in output
    assert (
        f"{'Remote Human':<16} "
        "https://quiet-river-123.trycloudflare.com/join/remote-human"
    ) in output


def test_play_fails_before_remote_human_url_when_tunnel_verification_fails(
    tmp_path, monkeypatch, capsys
) -> None:
    """Stop owned resources without exposing an unverified remote participant URL.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play fails before remote human url when tunnel verification fails
    # scenario and check its observable outcome.
    config_path = remote_config(
        tmp_path, 302, [{"human": "remote"}, {"model": "/models/random"}]
    )
    services = RemoteCliServices(tmp_path, 302, [1, 0], {0: "remote-human"})
    services.deck_order = [(0, 0)] * 3 + [(0, 1)] * 2
    services.public_base_url = "https://broken-tunnel.trycloudflare.com"
    services.verify_error = RuntimeError("HTTP reachability check failed")
    services.runner_error = AssertionError(
        "single game should not run when tunnel verification fails"
    )
    services.install(monkeypatch)
    lifecycle, stack_instances = services.events, services.stack_instances
    exit_code = cli.main(["play", "--config", str(config_path), "--no-browser"])

    assert exit_code == 1
    assert "stack_started" in lifecycle
    assert lifecycle.index("tunnel_started") < lifecycle.index("tunnel_verify_failed")
    assert lifecycle.index("tunnel_verify_failed") < lifecycle.index("tunnel_shutdown")
    assert lifecycle.index("tunnel_shutdown") < lifecycle.index("stack_stopped")
    assert len(stack_instances) == 1
    output = capsys.readouterr()
    assert "Start Cloudflare tunnel" in output.out
    assert "https://broken-tunnel.trycloudflare.com" not in output.out
    assert "Verify public tunnel" in output.out
    assert "Remote Human URL:" not in output.out
    assert "HTTP reachability check failed" in output.err


def test_play_remote_human_uses_cloudflare_tunnel_without_ngrok_token_by_default(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Use the default Cloudflare provider without an unrelated authentication token.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
        monkeypatch: Fixture that restores patched dependencies after the scenario.
        capsys: Fixture capturing the command output.
    """
    # Exercise the play remote human uses cloudflare tunnel without ngrok token by default
    # scenario and check its observable outcome.
    config_path = remote_config(tmp_path, 309, [{"human": "remote"}, "random"])
    replay_dir = tmp_path / "replays"
    services = RemoteCliServices(tmp_path, 309, [1, 0], {0: "remote-human"})
    services.install(monkeypatch)
    events = services.events
    monkeypatch.delenv("HANABI_LIVE_TUNNEL_PROVIDER", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    exit_code = cli.main(
        [
            "play",
            "--config",
            str(config_path),
            "--replay-dir",
            str(replay_dir),
            "--no-browser",
        ]
    )
    output = capsys.readouterr()

    assert exit_code == 0
    assert events.index("tunnel_started") < events.index("tunnel_verified")
    assert events.index("tunnel_shutdown") < events.index("stack_stopped")
    assert "https://quiet-river-123.trycloudflare.com/join/remote-human" in output.out
    assert "NGROK_AUTHTOKEN" not in output.out
    assert "NGROK_AUTHTOKEN" not in output.err
    assert "ngrok" not in output.out.lower()
