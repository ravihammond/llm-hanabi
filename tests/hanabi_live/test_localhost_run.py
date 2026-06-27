from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from hanabi_live import localhost_run


class FakeProcess:
    def __init__(self, *, stdout: str = "", stderr: str = "", pid: int = 4242) -> None:
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO(stderr)
        self.pid = pid
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_localhost_run_tunnel_starts_noninteractive_ssh_and_discovers_url() -> None:
    process = FakeProcess(
        stdout=(
            "Connect to your tunnel at:\n"
            "https://quiet-river-123.localhost.run/\n"
        )
    )
    calls: list[tuple[list[str], dict[str, object]]] = []

    def process_factory(
        command: list[str], **kwargs: object
    ) -> FakeProcess:
        calls.append((command, kwargs))
        return process

    tunnel = localhost_run.LocalhostRunTunnel(
        local_ui_port=4242,
        process_factory=process_factory,
        url_timeout_seconds=1,
    )

    tunnel.start()
    tunnel.shutdown()

    assert tunnel.public_base_url == "https://quiet-river-123.localhost.run"
    command, kwargs = calls[0]
    assert command == [
        "ssh",
        "-n",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=2",
        "-R",
        "80:127.0.0.1:4242",
        "nokey@localhost.run",
    ]
    assert "8081" not in " ".join(command)
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.PIPE
    assert kwargs["stderr"] is subprocess.PIPE
    assert kwargs["text"] is True
    assert process.terminated


def test_extract_localhost_run_url_normalizes_and_rejects_unrelated_urls() -> None:
    assert (
        localhost_run.extract_localhost_run_url(
            "visit https://quiet-river-123.localhost.run/ now"
        )
        == "https://quiet-river-123.localhost.run"
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "bcfd51e5a7ff02.lhr.life tunneled, https://bcfd51e5a7ff02.lhr.life"
        )
        == "https://bcfd51e5a7ff02.lhr.life"
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://example.com and https://localhost.run"
        )
        is None
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://quiet-river-123.localhost.run.evil.example"
        )
        is None
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://bcfd51e5a7ff02.lhr.life.evil.example"
        )
        is None
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://quiet-river-123.localhost.run@evil.example"
        )
        is None
    )
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://admin.localhost.run"
        )
        is None
    )


def test_extract_localhost_run_url_finds_valid_url_after_unrelated_url() -> None:
    assert (
        localhost_run.extract_localhost_run_url(
            "ignore https://example.com and https://admin.localhost.run then use "
            "https://bcfd51e5a7ff02.lhr.life/research"
        )
        == "https://bcfd51e5a7ff02.lhr.life"
    )


def test_resolve_local_ui_port_uses_environment_then_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "hanabi-live.local.env"
    env_file.write_text('HANABI_LIVE_PORT="1300"\n', encoding="utf-8")

    assert localhost_run.resolve_local_ui_port(
        env_file=env_file,
        environ={},
    ) == 1300
    assert localhost_run.resolve_local_ui_port(
        env_file=env_file,
        environ={"HANABI_LIVE_PORT": "4242"},
    ) == 4242
    assert localhost_run.resolve_local_ui_port(
        env_file=tmp_path / "missing.env",
        environ={},
    ) == 1212


def test_localhost_run_reachability_verifies_http_and_websocket(monkeypatch) -> None:
    checked: list[str] = []

    def http_reachable(url: str) -> bool:
        checked.append(url)
        return True

    def websocket_reachable(url: str) -> bool:
        checked.append(url)
        return True

    monkeypatch.setattr(localhost_run, "_http_reachable", http_reachable)
    monkeypatch.setattr(localhost_run, "_websocket_reachable", websocket_reachable)

    localhost_run.verify_localhost_run_reachability(
        "https://quiet-river-123.localhost.run"
    )

    assert checked == [
        "https://quiet-river-123.localhost.run/public/js/bundles/main.min.js",
        "wss://quiet-river-123.localhost.run/research/tunnel-ws-health",
    ]


def test_localhost_run_reachability_reports_websocket_failure(monkeypatch) -> None:
    monkeypatch.setattr(localhost_run, "_http_reachable", lambda _url: True)
    monkeypatch.setattr(localhost_run, "_websocket_reachable", lambda _url: False)

    with pytest.raises(
        localhost_run.LocalhostRunTunnelError,
        match="WebSocket reachability check failed",
    ):
        localhost_run.verify_localhost_run_reachability(
            "https://quiet-river-123.localhost.run",
            timeout_seconds=0,
        )


def test_tunnel_process_is_terminated_when_url_discovery_fails() -> None:
    process = FakeProcess(stdout="see https://example.com instead\n")

    def process_factory(command: list[str], **kwargs: object) -> FakeProcess:
        return process

    tunnel = localhost_run.LocalhostRunTunnel(
        process_factory=process_factory,
        url_timeout_seconds=0.05,
        poll_interval_seconds=0.01,
    )

    with pytest.raises(
        localhost_run.LocalhostRunTunnelError,
        match="Could not discover localhost.run public URL",
    ):
        tunnel.start()

    assert process.terminated


def test_tunnel_persists_owned_process_state_until_shutdown(tmp_path: Path) -> None:
    state_dir = tmp_path / "tunnels"
    process = FakeProcess(
        stdout="Connect to https://quiet-river-123.localhost.run/\n",
        pid=777,
    )

    tunnel = localhost_run.LocalhostRunTunnel(
        local_ui_port=4242,
        process_factory=lambda command, **kwargs: process,
        state_dir=state_dir,
        url_timeout_seconds=1,
    )

    tunnel.start()

    state_files = list(state_dir.glob("localhost-run-*.json"))
    assert len(state_files) == 1
    state = json.loads(state_files[0].read_text(encoding="utf-8"))
    assert state["owner"] == "hanabi-live"
    assert state["provider"] == "localhost.run"
    assert state["pid"] == 777
    assert state["local_ui_port"] == 4242
    assert "nokey@localhost.run" in state["command"]
    assert "8081" not in " ".join(state["command"])

    tunnel.shutdown()

    assert list(state_dir.glob("localhost-run-*.json")) == []


def test_stale_cleanup_kills_only_identifiable_hanabi_live_tunnels(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "tunnels"
    state_dir.mkdir()
    owned_command = [
        "ssh",
        "-n",
        "-T",
        "-R",
        "80:127.0.0.1:1212",
        "nokey@localhost.run",
    ]
    (state_dir / "localhost-run-owned.json").write_text(
        json.dumps(
            {
                "owner": "hanabi-live",
                "provider": "localhost.run",
                "pid": 100,
                "command": owned_command,
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "localhost-run-reused-pid.json").write_text(
        json.dumps(
            {
                "owner": "hanabi-live",
                "provider": "localhost.run",
                "pid": 200,
                "command": owned_command,
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "localhost-run-unowned.json").write_text(
        json.dumps(
            {
                "owner": "other-tool",
                "provider": "localhost.run",
                "pid": 300,
                "command": owned_command,
            }
        ),
        encoding="utf-8",
    )
    (state_dir / "localhost-run-ended.json").write_text(
        json.dumps(
            {
                "owner": "hanabi-live",
                "provider": "localhost.run",
                "pid": 400,
                "command": owned_command,
            }
        ),
        encoding="utf-8",
    )
    killed: list[int] = []
    commands = {
        100: "ssh -n -T -R 80:127.0.0.1:1212 nokey@localhost.run",
        200: "ssh git@github.com",
        300: "ssh -n -T -R 80:127.0.0.1:1212 nokey@localhost.run",
        400: None,
    }

    cleaned = localhost_run.cleanup_stale_owned_tunnels(
        state_dir=state_dir,
        process_command_reader=lambda pid: commands[pid],
        process_terminator=lambda pid: killed.append(pid),
    )

    assert cleaned == 1
    assert killed == [100]
    assert (state_dir / "localhost-run-unowned.json").exists()
    assert not (state_dir / "localhost-run-owned.json").exists()
    assert not (state_dir / "localhost-run-reused-pid.json").exists()
    assert not (state_dir / "localhost-run-ended.json").exists()


def test_stale_cleanup_does_not_match_similar_command_substrings(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "tunnels"
    state_dir.mkdir()
    recorded_command = [
        "ssh",
        "-n",
        "-T",
        "-R",
        "80:127.0.0.1:1212",
        "nokey@localhost.run",
    ]
    state_file = state_dir / "localhost-run-reused-pid.json"
    state_file.write_text(
        json.dumps(
            {
                "owner": "hanabi-live",
                "provider": "localhost.run",
                "pid": 500,
                "command": recorded_command,
            }
        ),
        encoding="utf-8",
    )
    killed: list[int] = []

    cleaned = localhost_run.cleanup_stale_owned_tunnels(
        state_dir=state_dir,
        process_command_reader=(
            lambda _pid: "ssh -n -T -R 80:127.0.0.1:12122 nokey@localhost.run"
        ),
        process_terminator=lambda pid: killed.append(pid),
    )

    assert cleaned == 0
    assert killed == []
    assert not state_file.exists()
