"""Keep guarded commands from starting without trustworthy memory readings."""

from unittest.mock import Mock
from types import SimpleNamespace

import psutil
import pytest

from scripts import run_with_memory_guard


def test_unreadable_memory_prevents_command_start(monkeypatch, capsys):
    """Refuse to start a command when process inspection is denied.

    Args:
        monkeypatch: Replace only operating-system-facing third-party calls.
        capsys: Capture the command's explanation for the refusal.
    """
    # The OS denies measurement. A workload must never start in this condition.
    monkeypatch.setattr(
        psutil, "Process", Mock(side_effect=psutil.AccessDenied(42))
    )
    monkeypatch.setattr(
        run_with_memory_guard.subprocess,
        "Popen",
        Mock(
            side_effect=AssertionError(
                "Started a workload without readable memory"
            )
        ),
    )

    result = run_with_memory_guard.main(
        ["--limit-gib", "1", "--", "unused-command"]
    )

    assert result == 2
    assert "cannot monitor memory" in capsys.readouterr().err.lower()


def _simulated_workload(monkeypatch):
    """Provide an owned command and OS process records without launching anything.

    Args:
        monkeypatch: Replace external process, signal, and waiting operations.

    Returns:
        The workload's process record and its externally visible running flag.
    """
    # The fake operating system accepts termination and exposes that outcome.
    running = {"value": True}
    record = Mock()
    record.pid = 42
    record.create_time.return_value = 1.0
    record.children.return_value = []
    record.is_running.side_effect = lambda: running["value"]
    record.status.return_value = psutil.STATUS_RUNNING
    record.kill.side_effect = lambda: running.update(value=False)
    guard = Mock(pid=43)
    guard.create_time.return_value = 2.0
    guard.children.return_value = []
    guard.is_running.return_value = True
    guard.status.return_value = psutil.STATUS_RUNNING
    guard.memory_info.return_value = SimpleNamespace(rss=1024)
    monkeypatch.setattr(
        psutil, "Process", lambda pid: record if pid == 42 else guard
    )
    monkeypatch.setattr(psutil, "wait_procs", Mock(return_value=([], [])))
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        Mock(return_value=SimpleNamespace(available=16 * 1024**3)),
    )
    owned = Mock(pid=42)
    owned.poll.side_effect = lambda: None if running["value"] else -15
    owned.wait.side_effect = lambda **unused: -15
    monkeypatch.setattr(
        run_with_memory_guard.subprocess, "Popen", Mock(return_value=owned)
    )
    monkeypatch.setattr(
        run_with_memory_guard.os,
        "killpg",
        lambda *unused: running.update(value=False),
    )
    return record, running


def test_losing_memory_access_stops_the_owned_workload(monkeypatch, capsys):
    """Terminate the command when memory stops being observable after startup.

    Args:
        monkeypatch: Simulate OS process monitoring and termination.
        capsys: Read the guard's failure report.
    """
    # Startup is measurable, but the OS refuses to report the workload's RAM.
    record, running = _simulated_workload(monkeypatch)
    record.memory_info.side_effect = psutil.AccessDenied(record.pid)
    monkeypatch.setattr(
        run_with_memory_guard.time,
        "sleep",
        Mock(
            side_effect=AssertionError(
                "Continued a workload after losing memory readings"
            )
        ),
    )

    result = run_with_memory_guard.main(
        ["--limit-gib", "1", "--", "unused-command"]
    )

    assert result == 2
    assert running["value"] is False
    error = capsys.readouterr().err.lower()
    assert "cannot monitor memory" in error
    assert "peak combined rss 0" not in error


def test_cleanup_stops_unreadable_children_after_parent_exits(monkeypatch):
    """Stop the original process group even when children ignore the first signal.

    Args:
        monkeypatch: Simulate denied child discovery and process-group signals.
    """
    # An unobservable child survives TERM after its parent exits. KILL must follow.
    record, running = _simulated_workload(monkeypatch)
    record.children.side_effect = psutil.AccessDenied(record.pid)
    child = {"running": True}

    def signal_group(pid, requested_signal):
        """Model the parent's exit and the child's refusal to stop politely."""
        # Only the forced group signal reaches the child that resisted TERM.
        running["value"] = False
        if requested_signal == run_with_memory_guard.signal.SIGKILL:
            child["running"] = False

    monkeypatch.setattr(run_with_memory_guard.os, "killpg", signal_group)

    assert (
        run_with_memory_guard.main(["--limit-gib", "1", "--", "unused-command"])
        == 2
    )
    assert child["running"] is False


def test_command_requires_an_explicit_memory_budget(monkeypatch):
    """Require a chosen ceiling instead of silently allowing eight GiB.

    Args:
        monkeypatch: Simulate measurable processes and reject any command launch.
    """
    # The caller has not established a safe budget for this machine.
    _simulated_workload(monkeypatch)
    monkeypatch.setattr(
        run_with_memory_guard.subprocess,
        "Popen",
        Mock(
            side_effect=AssertionError(
                "Started without an explicit memory budget"
            )
        ),
    )

    with pytest.raises(SystemExit) as result:
        run_with_memory_guard.main(["--", "unused-command"])

    assert result.value.code == 2


def test_insufficient_system_headroom_prevents_start(monkeypatch, capsys):
    """Leave at least the chosen budget available for the user's other work.

    Args:
        monkeypatch: Simulate low available system RAM without querying the host.
        capsys: Read the explanation for refusing the command.
    """
    # Spending one GiB out of 1.5 GiB would leave less than the reserved one GiB.
    _simulated_workload(monkeypatch)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        Mock(return_value=SimpleNamespace(available=1610612736)),
    )
    monkeypatch.setattr(
        run_with_memory_guard.subprocess,
        "Popen",
        Mock(
            side_effect=AssertionError("Started without enough system headroom")
        ),
    )

    result = run_with_memory_guard.main(
        ["--limit-gib", "1", "--", "unused-command"]
    )

    assert result == 2
    assert "headroom" in capsys.readouterr().err.lower()


def test_falling_system_headroom_stops_a_small_workload(monkeypatch, capsys):
    """Stop even a small command when other applications need the reserved RAM.

    Args:
        monkeypatch: Simulate falling headroom without allocating any memory.
        capsys: Capture the reason for stopping the command.
    """
    # Startup has room, but other applications consume the reserve during work.
    record, running = _simulated_workload(monkeypatch)
    record.memory_info.return_value = SimpleNamespace(rss=1024)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        Mock(
            side_effect=[
                SimpleNamespace(available=4 * 1024**3),
                SimpleNamespace(available=512 * 1024**2),
            ]
        ),
    )
    monkeypatch.setattr(
        run_with_memory_guard.time,
        "sleep",
        Mock(
            side_effect=AssertionError(
                "Continued after system headroom was exhausted"
            ),
        ),
    )

    result = run_with_memory_guard.main(
        ["--limit-gib", "1", "--", "unused-command"]
    )

    assert result == 137
    assert running["value"] is False
    assert "headroom" in capsys.readouterr().err.lower()


def test_budget_counts_parent_and_child_memory_together(monkeypatch, capsys):
    """Stop when individually small parent and child allocations exceed the total.

    Args:
        monkeypatch: Simulate two process RSS readings without allocating buffers.
        capsys: Capture the combined observed peak.
    """
    # Neither 400 MiB nor 700 MiB exceeds one GiB, but their total does.
    parent, running = _simulated_workload(monkeypatch)
    parent.memory_info.return_value = SimpleNamespace(rss=400 * 1024**2)
    child = Mock(pid=44)
    child.create_time.return_value = 3.0
    child.is_running.side_effect = lambda: running["value"]
    child.status.return_value = psutil.STATUS_RUNNING
    child.memory_info.return_value = SimpleNamespace(rss=700 * 1024**2)
    parent.children.return_value = [child]

    result = run_with_memory_guard.main(
        ["--limit-gib", "1", "--", "unused-command"]
    )

    assert result == 137
    assert running["value"] is False
    assert "1153433600 bytes" in capsys.readouterr().err


def test_unreadable_system_headroom_prevents_start(monkeypatch, capsys):
    """Refuse a command when only per-process memory can be observed.

    Args:
        monkeypatch: Deny the system-memory API without consulting the host.
        capsys: Read the guard's refusal message.
    """
    # Process RAM alone cannot establish that the user's machine has room.
    _simulated_workload(monkeypatch)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        Mock(side_effect=PermissionError("headroom denied")),
    )
    monkeypatch.setattr(
        run_with_memory_guard.subprocess,
        "Popen",
        Mock(
            side_effect=AssertionError("Started with unknown system headroom"),
        ),
    )

    assert (
        run_with_memory_guard.main(["--limit-gib", "1", "--", "unused-command"])
        == 2
    )
    assert "headroom denied" in capsys.readouterr().err


def test_interrupted_guard_stops_its_workload(monkeypatch):
    """Clean up owned processes when the guard itself is interrupted.

    Args:
        monkeypatch: Interrupt a simulated wait, without sending real signals.
    """
    # A terminal interrupt must not leave a computation running in the background.
    record, running = _simulated_workload(monkeypatch)
    record.memory_info.return_value = SimpleNamespace(rss=1024)
    monkeypatch.setattr(
        run_with_memory_guard.time, "sleep", Mock(side_effect=KeyboardInterrupt)
    )

    with pytest.raises(KeyboardInterrupt):
        run_with_memory_guard.main(["--limit-gib", "1", "--", "unused-command"])

    assert running["value"] is False


@pytest.mark.parametrize(
    "option,value", [("--sample-seconds", "nan"), ("--grace-seconds", "inf")]
)
def test_nonfinite_limits_are_rejected_before_start(monkeypatch, option, value):
    """Reject settings that cannot support a finite sampling or cleanup delay.

    Args:
        monkeypatch: Simulate monitoring and refuse any workload launch.
        option: The invalid timing option supplied by the caller.
        value: A nonfinite textual number accepted by Python's float parser.
    """
    # A nonfinite delay must be rejected before it can disable the safety loop.
    _simulated_workload(monkeypatch)
    monkeypatch.setattr(
        run_with_memory_guard.subprocess,
        "Popen",
        Mock(
            side_effect=AssertionError(
                "Started with a nonfinite safety setting"
            ),
        ),
    )

    with pytest.raises(SystemExit) as result:
        run_with_memory_guard.main(
            ["--limit-gib", "1", option, value, "--", "unused-command"]
        )

    assert result.value.code == 2


def test_command_exiting_between_samples_reports_unknown_peak(
    monkeypatch, capsys
):
    """Preserve a quick command's status without inventing a zero-memory peak.

    Args:
        monkeypatch: Simulate a command that finishes before its first sample.
        capsys: Read the memory report returned with the command status.
    """
    # No workload sample exists even though the guard's own preflight succeeded.
    _, running = _simulated_workload(monkeypatch)
    running["value"] = False
    finished = Mock(pid=42)
    finished.poll.return_value = 7
    finished.wait.return_value = 7
    monkeypatch.setattr(
        run_with_memory_guard.subprocess, "Popen", Mock(return_value=finished)
    )

    assert (
        run_with_memory_guard.main(["--limit-gib", "1", "--", "unused-command"])
        == 7
    )
    report = capsys.readouterr().err.lower()
    assert "peak combined rss unknown" in report
    assert "peak combined rss 0" not in report
