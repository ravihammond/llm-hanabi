from __future__ import annotations

import asyncio
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib import error, request
from urllib.parse import urlparse, urlunparse


class CloudflareTunnelError(RuntimeError):
    """Raised when a Cloudflare Quick Tunnel cannot be started or verified."""


CommandRunner = Callable[..., subprocess.CompletedProcess]
Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]

_DEFAULT_COMPOSE_FILE = Path("docker-compose.hanabi-live.yml")
_DEFAULT_ENV_FILE = Path("configs/hanabi_live/hanabi-live.local.env")
_DEFAULT_SERVICE_NAME = "cloudflared"
_HTTP_HEALTH_PATH = "/public/js/bundles/main.min.js"
_TRYCLOUDFLARE_URL = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com/?")


@dataclass
class CloudflareQuickTunnel:
    """Manage one containerized Cloudflare Quick Tunnel sidecar."""

    compose_file: Path = _DEFAULT_COMPOSE_FILE
    env_file: Path = _DEFAULT_ENV_FILE
    service_name: str = _DEFAULT_SERVICE_NAME
    command_runner: CommandRunner = subprocess.run
    sleep: Sleeper = time.sleep
    monotonic: MonotonicClock = time.monotonic
    log_timeout_seconds: float = 45.0
    poll_interval_seconds: float = 0.5
    public_base_url: str | None = None
    _started: bool = field(default=False, init=False, repr=False)

    def start(self) -> None:
        """Start the sidecar and discover its public Quick Tunnel URL."""

        if not self.compose_file.exists():
            raise CloudflareTunnelError(
                f"Docker Compose file not found: {self.compose_file}"
            )
        if not self.env_file.exists():
            raise CloudflareTunnelError(
                f"Docker Compose env file not found: {self.env_file}"
            )

        completed = self._run(
            [
                *self._compose_prefix(),
                "--profile",
                "remote",
                "up",
                "-d",
                self.service_name,
            ]
        )
        if completed.returncode != 0:
            self._cleanup_after_failed_start()
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel startup failed: "
                f"{_completed_text(completed.stderr)}"
            )
        self._started = True
        try:
            self.public_base_url = self._wait_for_public_url()
        except BaseException:
            self._cleanup_after_failed_start()
            raise

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel URL has not been discovered."
            )
        verify_cloudflare_reachability(self.public_base_url)

    def shutdown(self) -> None:
        """Stop and remove the Cloudflare sidecar container if it was started."""

        if not self._started:
            return
        stop = self._run([*self._compose_prefix(), "stop", self.service_name])
        if stop.returncode != 0:
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel shutdown failed: "
                f"{_completed_text(stop.stderr)}"
            )
        remove = self._run([*self._compose_prefix(), "rm", "-f", self.service_name])
        if remove.returncode != 0:
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel removal failed: "
                f"{_completed_text(remove.stderr)}"
            )
        self._started = False
        self.public_base_url = None

    def _cleanup_after_failed_start(self) -> None:
        for command in (
            [*self._compose_prefix(), "stop", self.service_name],
            [*self._compose_prefix(), "rm", "-f", self.service_name],
        ):
            try:
                self._run(command)
            except Exception:
                pass
        self._started = False
        self.public_base_url = None

    def _wait_for_public_url(self) -> str:
        deadline = self.monotonic() + self.log_timeout_seconds
        last_error = ""
        while True:
            completed = self._run(
                [*self._compose_prefix(), "logs", "--no-color", self.service_name]
            )
            output = "\n".join(
                part
                for part in (
                    _completed_text(completed.stdout),
                    _completed_text(completed.stderr),
                )
                if part
            )
            if completed.returncode == 0:
                public_url = extract_quick_tunnel_url(output)
                if public_url is not None:
                    return public_url
            else:
                last_error = output
            if self.monotonic() >= deadline:
                break
            self.sleep(self.poll_interval_seconds)
        detail = f": {_redact_public_urls(last_error)}" if last_error else ""
        raise CloudflareTunnelError(
            f"Could not discover Cloudflare Quick Tunnel URL{detail}."
        )

    def _compose_prefix(self) -> list[str]:
        return [
            "docker",
            "compose",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
        ]

    def _run(self, command: list[str]) -> subprocess.CompletedProcess:
        try:
            return self.command_runner(command, capture_output=True, text=True)
        except TypeError:
            return self.command_runner(command)


def extract_quick_tunnel_url(log_text: str) -> str | None:
    """Return the first public trycloudflare URL found in sidecar logs."""

    match = _TRYCLOUDFLARE_URL.search(log_text)
    if match is None:
        return None
    return normalize_public_base_url(match.group(0))


def normalize_public_base_url(public_url: str) -> str:
    """Normalize a Cloudflare public URL to an HTTPS origin without a path."""

    parsed = urlparse(public_url.strip().rstrip("/"))
    if parsed.scheme != "https" or not parsed.netloc:
        raise CloudflareTunnelError("Cloudflare tunnel URL must be an HTTPS URL.")
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def verify_cloudflare_reachability(public_base_url: str) -> None:
    """Verify HTTP and WebSocket reachability for a Cloudflare Quick Tunnel URL."""

    public_base_url = normalize_public_base_url(public_base_url)
    http_url = _http_health_url(public_base_url)
    websocket_url = _websocket_health_url(public_base_url)
    if not _http_reachable(http_url):
        raise CloudflareTunnelError(
            "HTTP reachability check failed for Cloudflare Quick Tunnel."
        )
    if not _websocket_reachable(websocket_url):
        raise CloudflareTunnelError(
            "WebSocket reachability check failed for Cloudflare Quick Tunnel."
        )


def _http_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    return urlunparse((parsed.scheme, parsed.netloc, _HTTP_HEALTH_PATH, "", "", ""))


def _http_reachable(url: str) -> bool:
    try:
        http_request = request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 HanabiLiveTunnelCheck",
                "Accept": "*/*",
            },
        )
        with request.urlopen(http_request, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError):
        return False


def _websocket_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    return urlunparse(("wss", parsed.netloc, "/research/tunnel-ws-health", "", "", ""))


def _websocket_origin(url: str) -> str:
    parsed = urlparse(url)
    return urlunparse(("https", parsed.netloc, "", "", "", ""))


def _websocket_reachable(url: str) -> bool:
    try:
        import websockets
    except ImportError as exc:
        raise CloudflareTunnelError(
            "The websockets package is required for Cloudflare tunnel verification."
        ) from exc

    async def check() -> bool:
        try:
            async with websockets.connect(
                url,
                open_timeout=10,
                origin=_websocket_origin(url),
            ) as websocket:
                message = await asyncio.wait_for(websocket.recv(), timeout=10)
                return message == "ok"
        except Exception:
            return False

    return asyncio.run(check())


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value or "").strip()


def _redact_public_urls(text: str) -> str:
    return _TRYCLOUDFLARE_URL.sub("[redacted trycloudflare URL]", text)
