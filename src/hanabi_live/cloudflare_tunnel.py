from __future__ import annotations

import asyncio
import os
import queue
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib import request
from urllib.parse import urlparse, urlunparse


class CloudflareTunnelError(RuntimeError):
    """Raised when a Cloudflare Quick Tunnel cannot be started or verified."""


Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]
ReachabilityVerifier = Callable[[str], None]

CLOUDFLARED_PATH_ENV = "CLOUDFLARED_PATH"
_DEFAULT_LOCAL_UI_PORT = 1212
_HTTP_HEALTH_PATH = "/public/js/bundles/main.min.js"
_VERIFY_TIMEOUT_SECONDS = 90.0
_VERIFY_POLL_INTERVAL_SECONDS = 0.5
_START_TIMEOUT_SECONDS = 45.0
_CLOUDFLARE_URL_PATTERN = re.compile(r"https://[-a-zA-Z0-9]+\\.trycloudflare\\.com")


@dataclass
class CloudflareQuickTunnel:
    """Manage one Cloudflare Quick Tunnel for remote-human browser links."""

    local_ui_port: int = _DEFAULT_LOCAL_UI_PORT
    local_ui_host: str = "127.0.0.1"
    cloudflared_path: str | None = None
    reachability_verifier: ReachabilityVerifier | None = None
    public_base_url: str | None = None
    _process: subprocess.Popen[str] | None = field(default=None, init=False, repr=False)
    _output_queue: queue.Queue[str] = field(default_factory=queue.Queue, init=False, repr=False)

    startup_detail = "waiting for cloudflared"

    def start(self) -> None:
        """Start a free trycloudflare.com tunnel forwarding to the local UI port."""

        if self._process is not None:
            raise CloudflareTunnelError("Cloudflare Remote Human Public Tunnel already started.")
        executable = self.cloudflared_path or resolve_cloudflared_path()
        command = [
            executable,
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://{self.local_ui_host}:{self.local_ui_port}",
        ]
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise CloudflareTunnelError(_cloudflared_start_failure_message()) from exc

        self._process = process
        try:
            self.public_base_url = _wait_for_public_url(
                process,
                self._output_queue,
                timeout_seconds=_START_TIMEOUT_SECONDS,
            )
        except BaseException:
            self.shutdown()
            raise

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise CloudflareTunnelError("Cloudflare public URL has not been discovered.")
        verifier = self.reachability_verifier or verify_cloudflare_reachability
        verifier(self.public_base_url)

    def shutdown(self) -> None:
        """Stop the Cloudflare tunnel process created for this play session."""

        process = self._process
        self._process = None
        self.public_base_url = None
        if process is None:
            return
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def resolve_cloudflared_path(
    *,
    environ: dict[str, str] | None = None,
) -> str:
    """Resolve the cloudflared executable path from env or PATH."""

    environment = os.environ if environ is None else environ
    configured = environment.get(CLOUDFLARED_PATH_ENV)
    if configured and configured.strip():
        return configured.strip()
    executable = shutil.which("cloudflared")
    if executable is None:
        raise CloudflareTunnelError(_missing_cloudflared_message())
    return executable


def verify_cloudflare_reachability(
    public_base_url: str,
    *,
    timeout_seconds: float = _VERIFY_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _VERIFY_POLL_INTERVAL_SECONDS,
    sleep: Sleeper = time.sleep,
    monotonic: MonotonicClock = time.monotonic,
) -> None:
    """Verify HTTP and WebSocket reachability for a trycloudflare public URL."""

    public_base_url = _normalize_public_base_url(public_base_url)
    deadline = monotonic() + timeout_seconds
    http_url = _http_health_url(public_base_url)
    websocket_url = _websocket_health_url(public_base_url)
    http_ok = False
    websocket_ok = False

    while True:
        if not http_ok:
            http_ok = _http_reachable(http_url)
        if http_ok and not websocket_ok:
            websocket_ok = _websocket_reachable(websocket_url)
        if http_ok and websocket_ok:
            return
        if monotonic() >= deadline:
            break
        sleep(poll_interval_seconds)

    if not http_ok:
        raise CloudflareTunnelError(f"HTTP reachability check failed for {public_base_url}.")
    raise CloudflareTunnelError(
        f"WebSocket reachability check failed for {public_base_url}."
    )


def _wait_for_public_url(
    process: subprocess.Popen[str],
    output_queue: queue.Queue[str],
    *,
    timeout_seconds: float,
) -> str:
    if process.stdout is None:
        raise CloudflareTunnelError("cloudflared started without a readable output stream.")

    import threading

    reader = threading.Thread(
        target=_read_process_output,
        args=(process.stdout, output_queue),
        name="hanabi-live-cloudflared-output",
        daemon=True,
    )
    reader.start()

    deadline = time.monotonic() + timeout_seconds
    recent_lines: list[str] = []
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise CloudflareTunnelError(_cloudflared_exited_message(recent_lines))
        try:
            line = output_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        recent_lines.append(line.rstrip())
        recent_lines = recent_lines[-8:]
        match = _CLOUDFLARE_URL_PATTERN.search(line)
        if match:
            return _normalize_public_base_url(match.group(0))
    raise CloudflareTunnelError(_cloudflared_timeout_message(recent_lines))


def _read_process_output(stream, output_queue: queue.Queue[str]) -> None:
    try:
        for line in stream:
            output_queue.put(line)
    finally:
        stream.close()


def _normalize_public_base_url(public_url: str) -> str:
    parsed = urlparse(public_url.strip().rstrip("/"))
    if parsed.scheme != "https" or not parsed.netloc:
        raise CloudflareTunnelError("Cloudflare tunnel URL must be an HTTPS URL.")
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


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
    except (OSError, TimeoutError):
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
            ):
                return True
        except Exception:
            return False

    return asyncio.run(check())


def _missing_cloudflared_message() -> str:
    return (
        "cloudflared is required for remote-human play without the ngrok browser "
        "warning page. Install it once with `brew install cloudflared`, or set "
        "CLOUDFLARED_PATH to the cloudflared binary. To force ngrok instead, set "
        "HANABI_LIVE_TUNNEL_PROVIDER=ngrok; free ngrok browser links show an "
        "interstitial warning."
    )


def _cloudflared_start_failure_message() -> str:
    return (
        "cloudflared could not be started. Install it with `brew install cloudflared` "
        "or set CLOUDFLARED_PATH to a working cloudflared binary."
    )


def _cloudflared_exited_message(recent_lines: list[str]) -> str:
    details = _format_recent_cloudflared_lines(recent_lines)
    return (
        "cloudflared exited before it printed a public trycloudflare.com URL."
        f"{details}"
    )


def _cloudflared_timeout_message(recent_lines: list[str]) -> str:
    details = _format_recent_cloudflared_lines(recent_lines)
    return (
        "cloudflared did not print a public trycloudflare.com URL before the "
        f"startup timeout.{details}"
    )


def _format_recent_cloudflared_lines(recent_lines: list[str]) -> str:
    lines = [line.strip() for line in recent_lines if line.strip()]
    if not lines:
        return ""
    return " Recent cloudflared output: " + " | ".join(lines)
