from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hanabi_live import cloudflare


def test_quick_tunnel_extracts_trycloudflare_url_from_sidecar_logs(
    tmp_path: Path, monkeypatch
) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        stdout = ""
        if "logs" in command:
            stdout = (
                "2026-06-26T12:00:00Z INF Requesting new quick Tunnel\n"
                "2026-06-26T12:00:01Z INF "
                "+https://quiet-river-123.trycloudflare.com/\n"
            )
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(cloudflare, "verify_cloudflare_reachability", lambda _url: None)

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    tunnel.start()
    assert tunnel.public_base_url == "https://quiet-river-123.trycloudflare.com"
    tunnel.verify()
    tunnel.shutdown()

    assert tunnel.public_base_url is None
    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "up",
            "-d",
            "cloudflared",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "logs",
            "--no-color",
            "cloudflared",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "stop",
            "cloudflared",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "rm",
            "-f",
            "cloudflared",
        ],
    ]


def test_quick_tunnel_cleans_up_sidecar_when_startup_fails(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    env_file = tmp_path / "hanabi-live.env"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    env_file.write_text("HANABI_LIVE_PORT=1212\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        if "up" in command:
            return subprocess.CompletedProcess(command, 1, "", "container failed")
        return subprocess.CompletedProcess(command, 0, "", "")

    tunnel = cloudflare.CloudflareQuickTunnel(
        compose_file=compose_file,
        env_file=env_file,
        command_runner=runner,
        log_timeout_seconds=0,
    )

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="Cloudflare Quick Tunnel startup failed",
    ):
        tunnel.start()

    assert calls == [
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "--profile",
            "remote",
            "up",
            "-d",
            "cloudflared",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "stop",
            "cloudflared",
        ],
        [
            "docker",
            "compose",
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "rm",
            "-f",
            "cloudflared",
        ],
    ]


def test_extract_quick_tunnel_url_normalizes_trailing_slash() -> None:
    assert (
        cloudflare.extract_quick_tunnel_url(
            "INF https://quiet-river-123.trycloudflare.com/"
        )
        == "https://quiet-river-123.trycloudflare.com"
    )


def test_cloudflare_reachability_verifies_http_bundle_and_websocket(
    monkeypatch,
) -> None:
    checked: list[str] = []

    def http_reachable(url: str) -> bool:
        checked.append(url)
        return True

    def websocket_reachable(url: str) -> bool:
        checked.append(url)
        return True

    monkeypatch.setattr(cloudflare, "_http_reachable", http_reachable)
    monkeypatch.setattr(cloudflare, "_websocket_reachable", websocket_reachable)

    cloudflare.verify_cloudflare_reachability(
        "https://quiet-river-123.trycloudflare.com/"
    )

    assert checked == [
        "https://quiet-river-123.trycloudflare.com/public/js/bundles/main.min.js",
        "wss://quiet-river-123.trycloudflare.com/research/tunnel-ws-health",
    ]


def test_cloudflare_reachability_fails_on_websocket_failure(monkeypatch) -> None:
    monkeypatch.setattr(cloudflare, "_http_reachable", lambda url: True)
    monkeypatch.setattr(cloudflare, "_websocket_reachable", lambda url: False)

    with pytest.raises(
        cloudflare.CloudflareTunnelError,
        match="WebSocket reachability check failed",
    ):
        cloudflare.verify_cloudflare_reachability(
            "https://quiet-river-123.trycloudflare.com"
        )


def test_cloudflare_reachability_error_does_not_print_public_url(
    monkeypatch,
) -> None:
    monkeypatch.setattr(cloudflare, "_http_reachable", lambda url: False)

    with pytest.raises(cloudflare.CloudflareTunnelError) as excinfo:
        cloudflare.verify_cloudflare_reachability(
            "https://broken-tunnel.trycloudflare.com"
        )

    message = str(excinfo.value)
    assert "HTTP reachability check failed" in message
    assert "broken-tunnel.trycloudflare.com" not in message
