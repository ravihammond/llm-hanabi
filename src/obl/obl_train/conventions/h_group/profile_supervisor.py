"""Process supervision and structured protocol for HSM Profiler Runs."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence

from .profile_protocol import INPUT_FD_ENV, PROTOCOL_FD_ENV, PROTOCOL_VERSION


class ProfileWorkerPhase(Enum):
    """Machine-readable phases emitted by an HSM profiler worker."""

    STARTUP = "startup"
    PREPARATION = "preparation"
    LOWERING = "lowering"
    COMPILATION = "compilation"
    EVALUATION = "evaluation"
    SYNCHRONIZATION = "synchronization"
    REPORT_MATERIALIZATION = "report_materialization"


class ProfileWorkerFailureKind(Enum):
    """Typed terminal failures understood by the parent command."""

    HSM_EVALUATION = "hsm_evaluation"
    RUN_FAILURE = "run_failure"
    UNEXPECTED_EXCEPTION = "unexpected_exception"
    UNEXPECTED_EXIT = "unexpected_exit"
    MALFORMED_PROTOCOL = "malformed_protocol"


@dataclass(frozen=True)
class SupervisedProfileRun:
    """Terminal state returned to the parent profiler command."""

    success: bool
    report: str
    phases: tuple[ProfileWorkerPhase, ...]
    worker_exit_code: int
    failure_kind: ProfileWorkerFailureKind | None = None
    worker_stdout: str = ""
    worker_stderr: str = ""


class _ProtocolError(ValueError):
    """A worker message violated the profiler protocol."""


def _malformed_run(
    message: str,
    *,
    phases: list[ProfileWorkerPhase],
    worker_exit_code: int,
    worker_stdout: str = "",
    worker_stderr: str = "",
) -> SupervisedProfileRun:
    return SupervisedProfileRun(
        success=False,
        report=f"profiler worker protocol failure: {message}\n",
        phases=tuple(phases),
        worker_exit_code=worker_exit_code,
        failure_kind=ProfileWorkerFailureKind.MALFORMED_PROTOCOL,
        worker_stdout=worker_stdout,
        worker_stderr=worker_stderr,
    )


def _read_message(line: str) -> dict[str, Any]:
    try:
        message = json.loads(line)
    except json.JSONDecodeError as error:
        raise _ProtocolError("worker emitted malformed JSON") from error
    if not isinstance(message, dict) or message.get("version") != PROTOCOL_VERSION:
        raise _ProtocolError("worker emitted an unsupported protocol message")
    return message


def _close_descriptors(*descriptors: int) -> None:
    """Close owned descriptors while preserving the original failure."""

    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError:
            pass


def supervise_profile_worker(
    command: Sequence[str],
    *,
    input_fn: Callable[[str], str] = input,
) -> SupervisedProfileRun:
    """Run one protocol-speaking profiler worker in a new process session."""

    read_fd, write_fd = os.pipe()
    input_read_fd, input_write_fd = os.pipe()
    environment = os.environ.copy()
    environment[PROTOCOL_FD_ENV] = str(write_fd)
    environment[INPUT_FD_ENV] = str(input_read_fd)
    phases: list[ProfileWorkerPhase] = []
    report: str | None = None
    failure_kind: ProfileWorkerFailureKind | None = None
    orderly_exit = False
    protocol_error: str | None = None

    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as worker_stdout,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as worker_stderr,
    ):
        try:
            process = subprocess.Popen(
                tuple(command),
                env=environment,
                pass_fds=(write_fd, input_read_fd),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=worker_stdout,
                stderr=worker_stderr,
                close_fds=True,
            )
        except OSError as error:
            _close_descriptors(read_fd, write_fd, input_read_fd, input_write_fd)
            return SupervisedProfileRun(
                success=False,
                report=(
                    "profiler worker failed to start "
                    f"({type(error).__name__}: {error})\n"
                ),
                phases=(),
                worker_exit_code=-1,
                failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION,
            )
        _close_descriptors(write_fd, input_read_fd)
        try:
            with (
                os.fdopen(read_fd, mode="r", encoding="utf-8") as stream,
                os.fdopen(
                    input_write_fd, mode="w", encoding="utf-8", buffering=1
                ) as input_stream,
            ):
                for line in stream:
                    message = _read_message(line)
                    kind = message.get("kind")
                    if kind == "phase":
                        if orderly_exit or report is not None:
                            raise _ProtocolError(
                                "worker emitted a phase after completion"
                            )
                        phase = ProfileWorkerPhase(message.get("phase"))
                        # Declaration order is the protocol's monotonic phase order.
                        phase_order = tuple(ProfileWorkerPhase)
                        if phases and phase_order.index(phase) <= phase_order.index(
                            phases[-1]
                        ):
                            raise _ProtocolError("worker phases are out of order")
                        phases.append(phase)
                    elif kind == "input_request":
                        if orderly_exit or report is not None:
                            raise _ProtocolError(
                                "worker requested input after completion"
                            )
                        prompt = message.get("prompt")
                        if not isinstance(prompt, str):
                            raise _ProtocolError("worker input prompt is not text")
                        try:
                            response = input_fn(prompt)
                        except (EOFError, KeyboardInterrupt) as error:
                            input_message = {
                                "version": PROTOCOL_VERSION,
                                "kind": "input_error",
                                "message": str(error),
                            }
                        else:
                            if not isinstance(response, str):
                                raise _ProtocolError(
                                    "parent input response is not text"
                                )
                            input_message = {
                                "version": PROTOCOL_VERSION,
                                "kind": "input_response",
                                "value": response,
                            }
                        input_stream.write(
                            json.dumps(input_message, separators=(",", ":")) + "\n"
                        )
                    elif kind == "result":
                        if (
                            orderly_exit
                            or report is not None
                            or failure_kind is not None
                        ):
                            raise _ProtocolError("worker repeated its terminal result")
                        value = message.get("report")
                        if not isinstance(value, str):
                            raise _ProtocolError("worker result report is not text")
                        report = value
                    elif kind == "failure":
                        if (
                            orderly_exit
                            or report is not None
                            or failure_kind is not None
                        ):
                            raise _ProtocolError("worker repeated its terminal result")
                        try:
                            failure_kind = ProfileWorkerFailureKind(
                                message.get("failure_type")
                            )
                        except ValueError as error:
                            raise _ProtocolError(
                                "worker emitted an unknown failure type"
                            ) from error
                        value = message.get("report")
                        if not isinstance(value, str):
                            raise _ProtocolError("worker failure report is not text")
                        report = value
                    elif kind == "exception":
                        if (
                            orderly_exit
                            or report is not None
                            or failure_kind is not None
                        ):
                            raise _ProtocolError("worker repeated its terminal result")
                        exception_type = message.get("exception_type")
                        exception_message = message.get("message")
                        traceback_text = message.get("traceback")
                        if not all(
                            isinstance(value, str)
                            for value in (
                                exception_type,
                                exception_message,
                                traceback_text,
                            )
                        ):
                            raise _ProtocolError(
                                "worker exception fields must contain text"
                            )
                        failure_kind = ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION
                        report = (
                            f"{exception_type}: {exception_message}\n"
                            f"{traceback_text}\n"
                        )
                    elif kind == "exit":
                        if orderly_exit:
                            raise _ProtocolError("worker repeated its orderly exit")
                        if report is None:
                            raise _ProtocolError(
                                "worker exited before a terminal result"
                            )
                        orderly_exit = True
                    else:
                        raise _ProtocolError("worker emitted an unknown message kind")
        except (OSError, TypeError, ValueError) as error:
            protocol_error = str(error)
        finally:
            worker_exit_code = process.wait()
        worker_stdout.seek(0)
        captured_stdout = worker_stdout.read()
        worker_stderr.seek(0)
        captured_stderr = worker_stderr.read()

    if protocol_error is not None:
        return _malformed_run(
            protocol_error,
            phases=phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
        )
    if worker_exit_code != 0:
        report = f"profiler worker exited unexpectedly with status {worker_exit_code}\n"
        return SupervisedProfileRun(
            success=False,
            report=report,
            phases=tuple(phases),
            worker_exit_code=worker_exit_code,
            failure_kind=ProfileWorkerFailureKind.UNEXPECTED_EXIT,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
        )
    if not orderly_exit:
        return _malformed_run(
            "worker closed without an orderly exit message",
            phases=phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
        )
    if report is None:
        return _malformed_run(
            "worker exited without a result",
            phases=phases,
            worker_exit_code=worker_exit_code,
            worker_stdout=captured_stdout,
            worker_stderr=captured_stderr,
        )
    return SupervisedProfileRun(
        success=failure_kind is None,
        report=report,
        phases=tuple(phases),
        worker_exit_code=worker_exit_code,
        failure_kind=failure_kind,
        worker_stdout=captured_stdout,
        worker_stderr=captured_stderr,
    )
