from __future__ import annotations

import asyncio
import json
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib import error, request
from urllib.parse import urlparse, urlunparse


class NgrokError(RuntimeError):
    """Raised when an ngrok tunnel cannot be started or verified."""


ProcessFactory = Callable[..., subprocess.Popen]


@dataclass
class NgrokTunnel:
    """Manage one ngrok tunnel for remote human join links."""

    local_base_url: str
    api_url: str = "http://127.0.0.1:4040/api/tunnels"
    process_factory: ProcessFactory = subprocess.Popen
    public_base_url: str | None = None
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Start ngrok and discover its HTTPS public URL."""

        self._process = self.process_factory(
            ["ngrok", "http", self.local_base_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.public_base_url = _discover_public_url(self.api_url)

    def verify(self) -> None:
        """Verify HTTP and WebSocket reachability through the public URL."""

        if self.public_base_url is None:
            raise NgrokError("ngrok public URL has not been discovered.")
        verify_ngrok_reachability(self.public_base_url)

    def shutdown(self) -> None:
        """Stop the ngrok process if this tunnel started one."""

        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=10)


def verify_ngrok_reachability(public_base_url: str) -> None:
    """Verify HTTP and WebSocket reachability for a public ngrok URL."""

    if not _http_reachable(f"{public_base_url.rstrip('/')}/health"):
        raise NgrokError(f"HTTP reachability check failed for {public_base_url}.")
    if not _websocket_reachable(_websocket_health_url(public_base_url)):
        raise NgrokError(f"WebSocket reachability check failed for {public_base_url}.")


def _discover_public_url(api_url: str) -> str:
    deadline = time.monotonic() + 10
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with request.urlopen(api_url, timeout=1) as response:
                payload = json.loads(response.read().decode("utf-8"))
            for tunnel in payload.get("tunnels", []):
                public_url = tunnel.get("public_url")
                if isinstance(public_url, str) and public_url.startswith("https://"):
                    return public_url.rstrip("/")
        except (OSError, ValueError, error.URLError) as exc:
            last_error = exc
        time.sleep(0.2)
    if last_error is not None:
        raise NgrokError(
            f"Could not discover ngrok public URL: {last_error}"
        ) from last_error
    raise NgrokError("Could not discover ngrok public HTTPS URL.")


def _http_reachable(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError):
        return False


def _websocket_health_url(public_base_url: str) -> str:
    parsed = urlparse(public_base_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse((scheme, parsed.netloc, "/ws/health", "", "", ""))


def _websocket_reachable(url: str) -> bool:
    try:
        import websockets
    except ImportError as exc:
        raise NgrokError(
            "The websockets package is required for ngrok verification."
        ) from exc

    async def check() -> bool:
        try:
            async with websockets.connect(url, open_timeout=10) as websocket:
                message = await asyncio.wait_for(websocket.recv(), timeout=10)
                return message == "ok"
        except Exception:
            return False

    return asyncio.run(check())
