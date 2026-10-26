"""Release live session resources and report bounded shutdown progress."""

from __future__ import annotations

import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from hanabi_live import timing
from hanabi_live.cli_links import RemoteJoinAccess
from hanabi_live.cli_output import _print_shutdown_section, _SetupReporter, _SetupTask
from hanabi_live.stack import DockerComposeStack
from hanabi_live.willflame import DockerComposeWillflameRuntime


@dataclass(frozen=True)
class _ShutdownTask:
    task: _SetupTask
    running_detail: str
    done_detail: str
    warning: str
    action: Callable[[], None]


def _cleanup_play_session(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None = None,
    stack: DockerComposeStack,
    interrupted: bool,
    owns_stack: bool,
) -> None:
    """Release every owned session resource, retaining the first failure."""
    if interrupted:
        _cleanup_play_session_after_interrupt(
            tunnel=tunnel,
            willflame_runtime=willflame_runtime,
            stack=stack,
            owns_stack=owns_stack,
        )
        return

    first_base_exception: BaseException | None = None
    for resource in (tunnel, willflame_runtime):
        if resource is None:
            continue
        try:
            resource.shutdown()
        except BaseException as exc:
            if first_base_exception is None:
                first_base_exception = exc
    if owns_stack:
        try:
            with timing.span("shutdown.stack"):
                stack.stop(
                    include_remote_profile=tunnel is None,
                    remove_orphans=willflame_runtime is None,
                )
        except BaseException as exc:
            if first_base_exception is None:
                first_base_exception = exc
    if first_base_exception is not None:
        raise first_base_exception


def _cleanup_play_session_after_interrupt(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> None:
    """Finish session cleanup while ignoring further interrupt signals."""
    prior_sigint_handler = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        _cleanup_play_session_with_shutdown_reporter(
            tunnel=tunnel,
            willflame_runtime=willflame_runtime,
            stack=stack,
            owns_stack=owns_stack,
        )
    finally:
        signal.signal(signal.SIGINT, prior_sigint_handler)


def _cleanup_play_session_with_shutdown_reporter(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> None:
    """Release independent resources concurrently and report their completion."""
    shutdown_tasks = _shutdown_tasks(
        tunnel=tunnel,
        willflame_runtime=willflame_runtime,
        stack=stack,
        owns_stack=owns_stack,
    )
    if not shutdown_tasks:
        return

    _print_shutdown_section(file=sys.stderr)
    reporter = _SetupReporter(
        [shutdown_task.task for shutdown_task in shutdown_tasks],
        file=sys.stderr,
    )
    reporter.start()
    first_base_exception: BaseException | None = None
    try:
        with ThreadPoolExecutor(max_workers=len(shutdown_tasks)) as executor:
            futures = [
                executor.submit(_run_shutdown_task, reporter, shutdown_task)
                for shutdown_task in shutdown_tasks
            ]
            for future in futures:
                try:
                    task_exception = future.result()
                except BaseException as exc:
                    task_exception = exc
                if first_base_exception is None and task_exception is not None:
                    first_base_exception = task_exception
    finally:
        reporter.finish()
    if first_base_exception is not None:
        raise first_base_exception


def _shutdown_tasks(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> list[_ShutdownTask]:
    """Build cleanup tasks for the resources this session owns."""
    tasks = []
    if tunnel is not None:
        tasks.append(
            _ShutdownTask(
                task=_SetupTask("tunnel", "Stop Cloudflare tunnel"),
                running_detail="Ctrl-C received",
                done_detail="stopped",
                warning="failed to stop Cloudflare tunnel",
                action=tunnel.shutdown,
            )
        )
    if willflame_runtime is not None:
        tasks.append(
            _ShutdownTask(
                task=_SetupTask("willflame", "Stop Willflame bots"),
                running_detail="stopping services",
                done_detail="stopped",
                warning="failed to stop Willflame bots",
                action=willflame_runtime.shutdown,
            )
        )
    if owns_stack:

        def stop_stack() -> None:
            # Dedicated cleanup tasks own those services; stack down must avoid
            # racing them through the remote profile or orphan removal.
            """Stop the stack without racing separately owned service cleanup."""
            with timing.span("shutdown.stack"):
                stack.stop(
                    include_remote_profile=tunnel is None,
                    remove_orphans=willflame_runtime is None,
                )

        tasks.append(
            _ShutdownTask(
                task=_SetupTask("stack", "Stop Hanabi.live stack"),
                running_detail="stopping stack",
                done_detail="stopped",
                warning="failed to stop local Hanabi.live stack",
                action=stop_stack,
            )
        )
    return tasks


def _run_shutdown_task(
    reporter: _SetupReporter,
    shutdown_task: _ShutdownTask,
) -> BaseException | None:
    """Execute and report one resource cleanup operation."""
    task_id = shutdown_task.task.task_id
    reporter.update(task_id, "running", shutdown_task.running_detail)
    try:
        shutdown_task.action()
    except KeyboardInterrupt as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "interrupted")
        return exc
    except Exception as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "cleanup failed")
        print(f"warning: {shutdown_task.warning}: {exc}", file=sys.stderr)
        return None
    except BaseException as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "cleanup failed")
        return exc
    reporter.update(task_id, "done", shutdown_task.done_detail)
    return None


def _stop_stack_after_setup_failure(
    stack: DockerComposeStack,
) -> None:
    """Release an owned stack after an incomplete session startup."""
    _stop_stack_with_shutdown_reporter(
        stack,
        running_detail="setup failed",
    )


def _stop_stack_with_shutdown_reporter(
    stack: DockerComposeStack,
    *,
    running_detail: str,
) -> None:
    """Stop the stack and report its ordinary cleanup result."""
    _print_shutdown_section(file=sys.stderr)
    reporter = _SetupReporter(
        [_SetupTask("stack", "Stop Hanabi.live stack")],
        file=sys.stderr,
    )
    reporter.start()
    try:
        reporter.update("stack", "running", running_detail)
        stack.stop()
        reporter.update("stack", "done", "stopped")
    except Exception as exc:
        reporter.update("stack", "failed", "cleanup failed")
        print(
            f"warning: failed to stop local Hanabi.live stack: {exc}", file=sys.stderr
        )
    finally:
        reporter.finish()
