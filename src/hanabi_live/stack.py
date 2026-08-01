from __future__ import annotations

import fcntl
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Mapping, TextIO
from urllib import error, request

import yaml

from hanabi_live import timing
from hanabi_live.compose_progress import (
    ComposeProgressEvent,
    ComposeProgressSpanRecorder,
    ComposeRunner,
    is_compose_service_container,
    run_compose_streaming,
)
from hanabi_live.source_identity import source_fingerprint


class DockerStackError(RuntimeError):
    """Raised when the Hanabi.live Docker stack cannot start."""


class DockerHealthError(DockerStackError):
    """Raised when the Hanabi.live Docker stack fails health checks."""


class DockerStackOwnershipError(DockerStackError):
    """Raised when another process owns the resolved Compose project."""


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess]
HealthChecker = Callable[[str], bool]
PortChecker = Callable[[str, int], bool]
Sleeper = Callable[[float], None]
MonotonicClock = Callable[[], float]


def _run_quiet(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


_COMPOSE_STARTUP_SPANS = {
    ("network", "Creating"): "stack.compose.network_create",
    ("volume", "Creating"): "stack.compose.volume_create",
    ("db", "Creating"): "stack.compose.db_create",
    ("db", "Starting"): "stack.compose.db_start",
    ("db", "Waiting"): "stack.compose.db_wait_healthy",
    ("server", "Creating"): "stack.compose.server_create",
    ("server", "Starting"): "stack.compose.server_start",
}

_COMPOSE_SHUTDOWN_SPANS = {
    ("server", "Stopping"): "stack.compose.server_stop",
    ("server", "Removing"): "stack.compose.server_remove",
    ("db", "Stopping"): "stack.compose.db_stop",
    ("db", "Removing"): "stack.compose.db_remove",
    ("cloudflared", "Stopping"): "stack.compose.cloudflared_stop",
    ("cloudflared", "Removing"): "stack.compose.cloudflared_remove",
    ("network", "Removing"): "stack.compose.network_remove",
    ("volume", "Removing"): "stack.compose.volume_remove",
}

_COMPOSE_PROJECT_NAME_PATTERN = re.compile(r"[^a-z0-9_-]+")
_CONTAINER_NAME_CONFLICT_PATTERN = re.compile(
    r'Conflict\. The container name "(?P<name>/[^"\r\n]+)" '
    r'is already in use by container "[^"\r\n]+"\.?'
)
_SOURCE_FINGERPRINT_ENV = "HANABI_LIVE_SOURCE_FINGERPRINT"
_SOURCE_FINGERPRINT_LABEL = "io.llm-hanabi.hanabi-live.source-fingerprint"
_SERVER_SERVICE = "hanabi-live-server"


def _compose_resource_name(resource_id: str) -> str | None:
    if resource_id.startswith("Network ") and resource_id.endswith("_default"):
        return "network"
    if resource_id.startswith("Volume ") and resource_id.endswith(
        "_hanabi_live_pgdata"
    ):
        return "volume"
    for service_name, resource_name in (
        ("hanabi-live-server", "server"),
        ("hanabi-live-db", "db"),
        ("cloudflared", "cloudflared"),
    ):
        if is_compose_service_container(resource_id, service_name):
            return resource_name
    return None


def _compose_startup_span_name(event: ComposeProgressEvent) -> str | None:
    resource_name = _compose_resource_name(event.resource_id)
    if resource_name is None:
        return None
    return _COMPOSE_STARTUP_SPANS.get((resource_name, event.text))


def _compose_shutdown_span_name(event: ComposeProgressEvent) -> str | None:
    resource_name = _compose_resource_name(event.resource_id)
    if resource_name is None:
        return None
    return _COMPOSE_SHUTDOWN_SPANS.get((resource_name, event.text))


@dataclass(frozen=True)
class DockerComposeStack:
    """Start the local Hanabi.live fork through Docker Compose."""

    compose_file: Path
    env_file: Path = Path("configs/hanabi_live/hanabi-live.local.env")
    control_port: int = 8081
    control_host: str = "127.0.0.1"
    command_runner: CommandRunner = _run_quiet
    compose_runner: ComposeRunner = run_compose_streaming
    health_checker: HealthChecker | None = None
    port_checker: PortChecker | None = None
    startup_timeout_seconds: float = 60.0
    poll_interval_seconds: float = 1.0
    sleep: Sleeper = time.sleep
    monotonic: MonotonicClock = time.monotonic
    _ownership_stream: TextIO | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _startup_cleanup_required: bool = field(
        default=False,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def control_base_url(self) -> str:
        """Return the localhost research control API base URL."""

        return f"http://{self.control_host}:{self.control_port}"

    @property
    def compose_project_name(self) -> str:
        """Return the Compose project identity used for lifecycle ownership."""

        configured_name = os.environ.get("COMPOSE_PROJECT_NAME") or _env_file_value(
            self.env_file, "COMPOSE_PROJECT_NAME"
        )
        compose_name = self._compose_definition().get("name")
        source_name = (
            configured_name
            or (compose_name if isinstance(compose_name, str) else None)
            or self.compose_file.resolve().parent.name
        )
        normalized = _COMPOSE_PROJECT_NAME_PATTERN.sub("", source_name.lower())
        normalized = normalized.lstrip("_-")
        return normalized or "default"

    def build(self) -> None:
        """Build the local Hanabi.live images through Docker Compose."""

        command = [
            "docker",
            "compose",
            "--project-name",
            self.compose_project_name,
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "build",
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Docker Compose build failed: {output}")

    def start(self) -> None:
        """Start Docker Compose and verify the research control API health."""

        with timing.span("stack.preflight"):
            if not self.compose_file.exists():
                raise DockerStackError(
                    f"Docker Compose file not found: {self.compose_file}"
                )
            if not self.env_file.exists():
                raise DockerStackError(
                    f"Docker Compose env file not found: {self.env_file}"
                )
        self._acquire_ownership()
        object.__setattr__(self, "_startup_cleanup_required", False)
        try:
            self._start_owned()
        except BaseException as start_error:
            cleanup_error = self._cleanup_after_start_failure(start_error)
            self._release_ownership()
            if cleanup_error is not None:
                raise DockerStackError(
                    f"{start_error} Startup cleanup also failed: {cleanup_error}"
                ) from start_error
            raise

    def _start_owned(self) -> None:
        """Run startup while this process holds Compose project ownership."""

        with timing.span("stack.inspect_existing"):
            has_existing_services = self.has_existing_services()
        if has_existing_services:
            object.__setattr__(self, "_startup_cleanup_required", True)
            with timing.span("stack.stop_existing"):
                self._compose_down()
            self._verify_namespace_empty()
            object.__setattr__(self, "_startup_cleanup_required", False)
        if not self._control_port_is_available():
            raise DockerStackError(
                f"Port {self.control_host}:{self.control_port} is unavailable."
            )

        source_tree = self.compose_file.resolve().parent / "third_party" / "hanabi-live"
        expected_source_fingerprint = source_fingerprint(source_tree)
        command = [
            "docker",
            "compose",
            "--project-name",
            self.compose_project_name,
            "--progress",
            "json",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "up",
            "-d",
            "--build",
        ]
        # Compose can create some resources before returning a failed `up`.
        object.__setattr__(self, "_startup_cleanup_required", True)
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="stack.compose_up",
            span_name_for_working=_compose_startup_span_name,
        )
        with timing.span("stack.compose_up"):
            completed = self._run_compose_up(
                command,
                progress_recorder,
                source_fingerprint_value=expected_source_fingerprint,
            )
            if completed.returncode != 0:
                output = _completed_output(completed)
                collision_name = self._owned_collision_name(output)
                if collision_name is not None:
                    self._compose_down()
                    self._verify_namespace_empty()
                    self._verify_container_absent(collision_name)
                    completed = self._run_compose_up(
                        command,
                        progress_recorder,
                        source_fingerprint_value=expected_source_fingerprint,
                    )
                    if completed.returncode == 0:
                        output = ""
                    else:
                        output = _completed_output(completed)
                        # The retry is still bounded, but its collision owner
                        # can differ from the first attempt and must be proved
                        # again before failure cleanup is allowed to remove
                        # project orphans.
                        self._owned_collision_name(output)
                if completed.returncode != 0:
                    raise DockerStackError(f"Docker Compose startup failed: {output}")

        current_source_fingerprint = source_fingerprint(source_tree)
        if current_source_fingerprint != expected_source_fingerprint:
            raise DockerStackError(
                "Hanabi.live source changed during the image build; refusing to "
                "start a runtime with an ambiguous source identity."
            )
        self._verify_built_source_fingerprint(expected_source_fingerprint)

        with timing.span("stack.wait_control_api"):
            if not self._wait_for_control_api():
                health_url = f"{self.control_base_url}/health"
                raise DockerHealthError(f"Health check failed for {health_url}.")

    def _cleanup_after_start_failure(
        self,
        start_error: BaseException,
    ) -> BaseException | None:
        if not self._startup_cleanup_required:
            return None
        try:
            # A foreign colliding container must not be treated as an orphan.
            self._compose_down(
                remove_orphans=not isinstance(
                    start_error,
                    DockerStackOwnershipError,
                )
            )
            self._verify_namespace_empty()
        except BaseException as cleanup_error:
            return cleanup_error
        finally:
            object.__setattr__(self, "_startup_cleanup_required", False)
        return None

    def has_existing_services(self) -> bool:
        """Return whether this Compose project has previous service containers."""

        command = [
            "docker",
            "compose",
            "--project-name",
            self.compose_project_name,
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "--profile",
            "remote",
            "ps",
            "-a",
            "-q",
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(f"Docker Compose service lookup failed: {output}")
        if _completed_text(completed.stdout).strip():
            return True
        return bool(
            _project_resource_ids(self.command_runner, self.compose_project_name)
        )

    def stop(
        self,
        *,
        include_remote_profile: bool = True,
        remove_orphans: bool = True,
    ) -> None:
        """Stop Docker Compose and remove session volumes."""

        if self._ownership_stream is None:
            self._acquire_ownership()
        try:
            self._compose_down(
                include_remote_profile=include_remote_profile,
                remove_orphans=remove_orphans,
            )
            self._verify_namespace_empty()
        finally:
            self._release_ownership()

    def _compose_down(
        self,
        *,
        include_remote_profile: bool = True,
        remove_orphans: bool = True,
    ) -> None:
        """Stop Compose without changing this process's ownership lease."""

        command = [
            "docker",
            "compose",
            "--project-name",
            self.compose_project_name,
            "--progress",
            "json",
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
        ]
        if include_remote_profile:
            command.extend(["--profile", "remote"])
        command.append("down")
        if remove_orphans:
            command.append("--remove-orphans")
        command.append("-v")
        progress_recorder = ComposeProgressSpanRecorder(
            parent_name="stack.compose_down",
            span_name_for_working=_compose_shutdown_span_name,
            terminal_statuses={"Done", "Warning", "Error"},
        )
        with timing.span("stack.compose_down"):
            completed = self.compose_runner(
                command,
                on_event=progress_recorder.observe,
            )
            if completed.returncode != 0:
                output = _completed_output(completed)
                raise DockerStackError(f"Docker Compose shutdown failed: {output}")

    def _acquire_ownership(self) -> None:
        if self._ownership_stream is not None:
            raise DockerStackOwnershipError(
                f"Docker Compose project {self.compose_project_name!r} is already "
                "owned by this stack instance."
            )
        lock_root = (
            Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
            / f"llm-hanabi-{os.getuid()}"
            / "compose-locks"
        )
        lock_root.mkdir(parents=True, exist_ok=True)
        lock_path = lock_root / f"{self.compose_project_name}.lock"
        stream = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            try:
                owner = json.load(stream)
            except (json.JSONDecodeError, OSError, TypeError):
                owner = {}
            stream.close()
            owner_pid = owner.get("pid", "unknown")
            owner_command = owner.get("command", "unknown command")
            raise DockerStackOwnershipError(
                f"Docker Compose project {self.compose_project_name!r} is already "
                f"owned by PID {owner_pid}: {owner_command}"
            ) from exc

        owner = {
            "project": self.compose_project_name,
            "pid": os.getpid(),
            "command": " ".join(sys.argv),
        }
        stream.seek(0)
        stream.truncate()
        json.dump(owner, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        object.__setattr__(self, "_ownership_stream", stream)

    def _release_ownership(self) -> None:
        stream = self._ownership_stream
        if stream is None:
            return
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()
            object.__setattr__(self, "_ownership_stream", None)

    def _verify_namespace_empty(self) -> None:
        if self.has_existing_services():
            raise DockerStackError(
                f"Docker Compose project {self.compose_project_name!r} still has "
                "service containers after cleanup."
            )

    def _run_compose_up(
        self,
        command: list[str],
        progress_recorder: ComposeProgressSpanRecorder,
        *,
        source_fingerprint_value: str,
    ) -> subprocess.CompletedProcess:
        with _temporary_environment(
            {_SOURCE_FINGERPRINT_ENV: source_fingerprint_value}
        ):
            return self.compose_runner(
                command,
                on_event=progress_recorder.observe,
            )

    def _verify_built_source_fingerprint(self, expected: str) -> None:
        if _SERVER_SERVICE not in self._expected_compose_services():
            return
        lookup_command = [
            "docker",
            "compose",
            "--project-name",
            self.compose_project_name,
            "--env-file",
            str(self.env_file),
            "-f",
            str(self.compose_file),
            "ps",
            "-q",
            _SERVER_SERVICE,
        ]
        completed = self.command_runner(lookup_command)
        container_ids = _completed_text(completed.stdout).split()
        if completed.returncode != 0 or len(container_ids) != 1:
            output = _completed_output(completed)
            raise DockerStackError(
                "Could not identify exactly one started Hanabi.live server "
                f"container for source verification: {output}"
            )

        inspect_command = [
            "docker",
            "inspect",
            "--format",
            f'{{{{ index .Config.Labels "{_SOURCE_FINGERPRINT_LABEL}" }}}}',
            container_ids[0],
        ]
        completed = self.command_runner(inspect_command)
        actual = _completed_text(completed.stdout).strip()
        if completed.returncode != 0 or actual != expected:
            raise DockerStackError(
                "Hanabi.live built source fingerprint mismatch: "
                f"expected {expected!r}, found {actual or 'missing'!r}."
            )

    def _owned_collision_name(self, output: str) -> str | None:
        match = _CONTAINER_NAME_CONFLICT_PATTERN.search(output)
        if match is None:
            return None
        container_name = match.group("name")
        labels = self._inspect_container_labels(container_name)
        project = labels.get("com.docker.compose.project")
        service = labels.get("com.docker.compose.service")
        if not (
            project == self.compose_project_name
            and isinstance(service, str)
            and service in self._expected_compose_services()
            and _is_compose_container_name(
                container_name,
                project=self.compose_project_name,
                service=service,
            )
        ):
            raise DockerStackOwnershipError(
                f"Container name collision {container_name!r} is not owned by "
                f"Compose project {self.compose_project_name!r} and its expected "
                "service; refusing automatic cleanup."
            )
        return container_name

    def _inspect_container_labels(self, container_name: str) -> dict[str, str]:
        command = [
            "docker",
            "inspect",
            "--format",
            "{{json .Config.Labels}}",
            container_name,
        ]
        completed = self.command_runner(command)
        if completed.returncode != 0:
            raise DockerStackOwnershipError(
                f"Could not prove ownership of colliding container "
                f"{container_name!r}; refusing automatic cleanup."
            )
        try:
            labels = json.loads(_completed_text(completed.stdout))
        except (json.JSONDecodeError, TypeError) as exc:
            raise DockerStackOwnershipError(
                f"Could not prove ownership of colliding container "
                f"{container_name!r}; refusing automatic cleanup."
            ) from exc
        if not isinstance(labels, dict):
            raise DockerStackOwnershipError(
                f"Could not prove ownership of colliding container "
                f"{container_name!r}; refusing automatic cleanup."
            )
        return labels

    def _expected_compose_services(self) -> frozenset[str]:
        services = self._compose_definition().get("services")
        if not isinstance(services, dict):
            raise DockerStackError(
                f"Docker Compose file {self.compose_file} has no services mapping."
            )
        return frozenset(str(service) for service in services)

    def _compose_definition(self) -> dict[str, object]:
        try:
            definition = yaml.safe_load(self.compose_file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise DockerStackError(
                f"Could not read Docker Compose file {self.compose_file}: {exc}"
            ) from exc
        if not isinstance(definition, dict):
            raise DockerStackError(
                f"Docker Compose file {self.compose_file} must contain a mapping."
            )
        return definition

    def _verify_container_absent(self, container_name: str) -> None:
        completed = self.command_runner(["docker", "inspect", container_name])
        if completed.returncode == 0:
            raise DockerStackError(
                f"Owned colliding container {container_name!r} still exists after "
                "project cleanup."
            )

    def is_control_api_running(self) -> bool:
        """Return whether the localhost control API is already healthy."""

        if self._control_port_is_available():
            return False
        health_checker = self.health_checker or _http_health_check
        return health_checker(f"{self.control_base_url}/health")

    def _control_port_is_available(self) -> bool:
        port_checker = self.port_checker or _port_is_available
        return port_checker(self.control_host, self.control_port)

    def _wait_for_control_api(self) -> bool:
        deadline = self.monotonic() + self.startup_timeout_seconds
        while True:
            if self.is_control_api_running():
                return True
            if self.monotonic() >= deadline:
                return False
            self.sleep(self.poll_interval_seconds)


def _http_health_check(url: str) -> bool:
    try:
        with request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, error.URLError, TimeoutError, http.client.HTTPException):
        return False


def _port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) != 0


def _is_compose_container_name(
    container_name: str,
    *,
    project: str,
    service: str,
) -> bool:
    bare_name = container_name.removeprefix("/")
    for separator in ("-", "_"):
        prefix = f"{project}{separator}{service}{separator}"
        if bare_name.startswith(prefix) and bare_name.removeprefix(prefix).isdigit():
            return True
    return False


def _env_file_value(env_file: Path, key: str) -> str | None:
    """Read one simple Compose environment assignment without mutating ``os.environ``."""

    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        candidate, raw_value = stripped.split("=", 1)
        if candidate.strip() != key:
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        return value or None
    return None


def _project_resource_ids(
    command_runner: CommandRunner,
    project: str,
) -> frozenset[str]:
    """Return owned Docker networks and volumes for one Compose project."""

    resources: set[str] = set()
    project_filter = f"label=com.docker.compose.project={project}"
    for resource_type in ("network", "volume"):
        command = [
            "docker",
            resource_type,
            "ls",
            "--filter",
            project_filter,
            "-q",
        ]
        completed = command_runner(command)
        if completed.returncode != 0:
            output = _completed_output(completed)
            raise DockerStackError(
                f"Docker {resource_type} ownership lookup failed: {output}"
            )
        resources.update(
            f"{resource_type}:{resource_id}"
            for resource_id in _completed_text(completed.stdout).split()
        )
    return frozenset(resources)


@contextmanager
def _temporary_environment(values: Mapping[str, str]) -> Iterator[None]:
    """Temporarily force subprocess environment values and restore them exactly."""

    previous = {name: os.environ.get(name) for name in values}
    present = {name: name in os.environ for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name in values:
            if present[name]:
                prior_value = previous[name]
                assert prior_value is not None
                os.environ[name] = prior_value
            else:
                os.environ.pop(name, None)


def _completed_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "").strip()


def _completed_output(completed: subprocess.CompletedProcess) -> str:
    parts = [
        _completed_text(completed.stdout),
        _completed_text(completed.stderr),
    ]
    return "\n".join(part for part in parts if part) or "no command output"
