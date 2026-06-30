from __future__ import annotations

import asyncio
import re
import secrets
import socket
import ssl
import struct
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
_VERIFY_TIMEOUT_SECONDS = 180.0
_VERIFY_POLL_INTERVAL_SECONDS = 0.5
_PUBLIC_DNS_NAMESERVERS = ("1.1.1.1", "8.8.8.8")
_DNS_QUERY_TIMEOUT_SECONDS = 2.0
_STARTUP_ATTEMPTS = 3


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

        startup_command = [
            *self._compose_remote_profile_prefix(),
            "up",
            "-d",
            self.service_name,
        ]
        for attempt in range(1, _STARTUP_ATTEMPTS + 1):
            completed = self._run(startup_command)
            if completed.returncode == 0:
                break
            output = _completed_process_output(completed)
            self._cleanup_after_failed_start()
            if (
                attempt < _STARTUP_ATTEMPTS
                and _is_transient_compose_network_startup_error(output)
            ):
                self.sleep(self.poll_interval_seconds)
                continue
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
        stop = self._run(
            [*self._compose_remote_profile_prefix(), "stop", self.service_name]
        )
        if stop.returncode != 0:
            output = _completed_process_output(stop)
            if _is_idempotent_compose_shutdown_error(output):
                self._mark_stopped()
                return
            raise CloudflareTunnelError(
                f"Cloudflare Quick Tunnel shutdown failed: {output}"
            )
        remove = self._run(
            [
                *self._compose_remote_profile_prefix(),
                "rm",
                "--stop",
                "-f",
                self.service_name,
            ]
        )
        if remove.returncode != 0:
            output = _completed_process_output(remove)
            if _is_idempotent_compose_shutdown_error(output):
                self._mark_stopped()
                return
            raise CloudflareTunnelError(
                f"Cloudflare Quick Tunnel removal failed: {output}"
            )
        try:
            self._remove_leftover_service_containers()
        except CloudflareTunnelError as exc:
            if _is_idempotent_compose_shutdown_error(str(exc)):
                self._mark_stopped()
                return
            raise
        self._mark_stopped()

    def _mark_stopped(self) -> None:
        self._started = False
        self.public_base_url = None

    def _cleanup_after_failed_start(self) -> None:
        for command in (
            [*self._compose_remote_profile_prefix(), "stop", self.service_name],
            [
                *self._compose_remote_profile_prefix(),
                "rm",
                "--stop",
                "-f",
                self.service_name,
            ],
        ):
            try:
                self._run(command)
            except Exception:
                pass
        try:
            self._remove_leftover_service_containers()
        except Exception:
            pass
        self._started = False
        self.public_base_url = None

    def _wait_for_public_url(self) -> str:
        deadline = self.monotonic() + self.log_timeout_seconds
        last_error = ""
        while True:
            completed = self._run(
                [
                    *self._compose_remote_profile_prefix(),
                    "logs",
                    "--no-color",
                    self.service_name,
                ]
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

    def _compose_remote_profile_prefix(self) -> list[str]:
        return [*self._compose_prefix(), "--profile", "remote"]

    def _remove_leftover_service_containers(self) -> None:
        ps = self._run(
            [
                *self._compose_remote_profile_prefix(),
                "ps",
                "-a",
                "-q",
                self.service_name,
            ]
        )
        if ps.returncode != 0:
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel container lookup failed: "
                f"{_completed_text(ps.stderr)}"
            )
        container_ids = _completed_text(ps.stdout).split()
        if not container_ids:
            return
        remove = self._run(["docker", "rm", "-f", *container_ids])
        if remove.returncode != 0:
            raise CloudflareTunnelError(
                "Cloudflare Quick Tunnel direct container removal failed: "
                f"{_completed_text(remove.stderr)}"
            )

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


def verify_cloudflare_reachability(
    public_base_url: str,
    *,
    timeout_seconds: float = _VERIFY_TIMEOUT_SECONDS,
    poll_interval_seconds: float = _VERIFY_POLL_INTERVAL_SECONDS,
    sleep: Sleeper = time.sleep,
    monotonic: MonotonicClock = time.monotonic,
) -> None:
    """Verify HTTP and WebSocket reachability for a Cloudflare Quick Tunnel URL."""

    public_base_url = normalize_public_base_url(public_base_url)
    http_url = _http_health_url(public_base_url)
    websocket_url = _websocket_health_url(public_base_url)
    deadline = monotonic() + timeout_seconds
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
        raise CloudflareTunnelError(
            "HTTP reachability check failed for Cloudflare Quick Tunnel."
        )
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
        pass
    return any(
        _http_reachable_via_resolved_host(url, resolved_host)
        for resolved_host in _public_resolved_hosts(url)
    )


def _http_reachable_via_resolved_host(url: str, resolved_host: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname is None:
        return False
    port = parsed.port or 443
    path = urlunparse(("", "", parsed.path or "/", "", parsed.query, ""))
    host_header = parsed.hostname
    if parsed.port is not None:
        host_header = f"{host_header}:{parsed.port}"
    request_bytes = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        "User-Agent: Mozilla/5.0 HanabiLiveTunnelCheck\r\n"
        "Accept: */*\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")

    try:
        with socket.create_connection((resolved_host, port), timeout=10) as raw_socket:
            context = ssl.create_default_context()
            with context.wrap_socket(
                raw_socket,
                server_hostname=parsed.hostname,
            ) as tls_socket:
                tls_socket.settimeout(10)
                tls_socket.sendall(request_bytes)
                status_line = _read_http_status_line(tls_socket)
    except (OSError, TimeoutError, ssl.SSLError, ValueError):
        return False

    parts = status_line.decode("ascii", errors="replace").split()
    return len(parts) >= 2 and parts[0].startswith("HTTP/") and parts[1] == "200"


def _read_http_status_line(tls_socket: ssl.SSLSocket) -> bytes:
    line = bytearray()
    while len(line) < 4096:
        chunk = tls_socket.recv(1)
        if not chunk:
            break
        line.extend(chunk)
        if chunk == b"\n":
            break
    return bytes(line)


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
        received_ok = False
        try:
            async with websockets.connect(
                url,
                open_timeout=10,
                origin=_websocket_origin(url),
            ) as websocket:
                message = await asyncio.wait_for(websocket.recv(), timeout=10)
                received_ok = message == "ok"
                return received_ok
        except Exception:
            return received_ok

    if asyncio.run(check()):
        return True

    for resolved_host in _public_resolved_hosts(url):
        if asyncio.run(
            _websocket_reachable_via_resolved_host(websockets, url, resolved_host)
        ):
            return True
    return False


async def _websocket_reachable_via_resolved_host(
    websockets: object,
    url: str,
    resolved_host: str,
) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "wss" or parsed.hostname is None:
        return False
    received_ok = False
    try:
        async with websockets.connect(
            url,
            open_timeout=10,
            origin=_websocket_origin(url),
            host=resolved_host,
            port=parsed.port or 443,
        ) as websocket:
            message = await asyncio.wait_for(websocket.recv(), timeout=10)
            received_ok = message == "ok"
            return received_ok
    except Exception:
        return received_ok


def _public_resolved_hosts(url: str) -> list[str]:
    parsed = urlparse(url)
    if parsed.hostname is None or not parsed.hostname.endswith(".trycloudflare.com"):
        return []
    return _resolve_public_a_records(parsed.hostname)


def _resolve_public_a_records(hostname: str) -> list[str]:
    addresses: list[str] = []
    for nameserver in _PUBLIC_DNS_NAMESERVERS:
        try:
            addresses.extend(_query_public_dns_a_records(hostname, nameserver))
        except (OSError, TimeoutError, ValueError):
            continue
        if addresses:
            break
    return list(dict.fromkeys(addresses))


def _query_public_dns_a_records(hostname: str, nameserver: str) -> list[str]:
    query_id = secrets.randbits(16)
    query = _build_dns_query(hostname, query_id)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as dns_socket:
        dns_socket.settimeout(_DNS_QUERY_TIMEOUT_SECONDS)
        dns_socket.sendto(query, (nameserver, 53))
        response, _address = dns_socket.recvfrom(2048)
    return _parse_dns_a_response(response, query_id)


def _build_dns_query(hostname: str, query_id: int) -> bytes:
    return (
        struct.pack("!HHHHHH", query_id, 0x0100, 1, 0, 0, 0)
        + _encode_dns_name(hostname)
        + struct.pack("!HH", 1, 1)
    )


def _encode_dns_name(hostname: str) -> bytes:
    encoded = bytearray()
    for label in hostname.rstrip(".").split("."):
        label_bytes = label.encode("ascii")
        if not label_bytes or len(label_bytes) > 63:
            raise ValueError("invalid DNS label")
        encoded.append(len(label_bytes))
        encoded.extend(label_bytes)
    encoded.append(0)
    return bytes(encoded)


def _parse_dns_a_response(response: bytes, query_id: int) -> list[str]:
    if len(response) < 12:
        raise ValueError("short DNS response")
    (
        response_id,
        flags,
        question_count,
        answer_count,
        _authority_count,
        _additional_count,
    ) = struct.unpack("!HHHHHH", response[:12])
    if response_id != query_id or flags & 0x000F != 0:
        return []

    offset = 12
    for _index in range(question_count):
        _name, offset = _read_dns_name(response, offset)
        offset += 4

    addresses: list[str] = []
    for _index in range(answer_count):
        _name, offset = _read_dns_name(response, offset)
        if offset + 10 > len(response):
            raise ValueError("short DNS answer")
        record_type, record_class, _ttl, record_length = struct.unpack(
            "!HHIH", response[offset : offset + 10]
        )
        offset += 10
        record_data = response[offset : offset + record_length]
        offset += record_length
        if record_type == 1 and record_class == 1 and record_length == 4:
            addresses.append(socket.inet_ntop(socket.AF_INET, record_data))
    return addresses


def _read_dns_name(response: bytes, offset: int) -> tuple[str, int]:
    # DNS names may use compression pointers, so this parser tracks jumps.
    labels: list[str] = []
    jumped = False
    next_offset = offset
    seen_offsets: set[int] = set()
    while True:
        if offset >= len(response):
            raise ValueError("short DNS name")
        length = response[offset]
        if length & 0xC0 == 0xC0:
            if offset + 1 >= len(response):
                raise ValueError("short DNS pointer")
            pointer = ((length & 0x3F) << 8) | response[offset + 1]
            if pointer in seen_offsets:
                raise ValueError("DNS pointer loop")
            seen_offsets.add(pointer)
            if not jumped:
                next_offset = offset + 2
            offset = pointer
            jumped = True
            continue
        if length == 0:
            offset += 1
            if not jumped:
                next_offset = offset
            break
        offset += 1
        if offset + length > len(response):
            raise ValueError("short DNS label")
        labels.append(response[offset : offset + length].decode("ascii"))
        offset += length
    return ".".join(labels), next_offset


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value or "").strip()


def _completed_process_output(completed: subprocess.CompletedProcess) -> str:
    return "\n".join(
        part
        for part in (
            _completed_text(completed.stdout),
            _completed_text(completed.stderr),
        )
        if part
    )


def _is_transient_compose_network_startup_error(output: str) -> bool:
    lowered = output.lower()
    return (
        "network" in lowered
        and "not found" in lowered
        and "container networking" in lowered
    )


def _is_idempotent_compose_shutdown_error(output: str) -> bool:
    lowered = output.lower()
    return (
        "no such container" in lowered
        or "no container" in lowered
        or "is not running" in lowered
        or ("container" in lowered and "not found" in lowered)
        or ("network" in lowered and "not found" in lowered)
    )


def _redact_public_urls(text: str) -> str:
    return _TRYCLOUDFLARE_URL.sub("[redacted trycloudflare URL]", text)
