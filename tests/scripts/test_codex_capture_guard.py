"""Exercise capture policy with command strings only, never real captures."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / ".codex/hooks/deny_hsm_capture.py"
SPEC = importlib.util.spec_from_file_location("capture_guard", HOOK)
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


@pytest.mark.parametrize("command", [
    "uv run hsm-profiler --capture-game sample",
    "uv run hsm-profiler --seed 1 --capture-game sample --players 3",
    "uv run hsm-profiler --capture-game=sample --seed 1",
    "uv --offline run --no-sync hsm-profiler --seed 1 --capture-game sample",
    "uv run --project /tmp/example -- hsm-profiler --capture-game sample",
    "FOO=1 BAR='two words' uv run hsm-profiler --capture-game sample",
    "env FOO=1 uv run hsm-profiler --capture-game sample",
    "env -u PYTHONPATH FOO=1 uv run hsm-profiler --capture-game sample",
    "command /opt/homebrew/bin/uv run hsm-profiler --capture-game sample",
    "uv run /tmp/bin/hsm-profiler '--capture-game' sample",
    "uv run hsm-profiler \\\n --capture-game sample",
    "pwd && uv run hsm-profiler --capture-game sample",
    "pwd\nuv run hsm-profiler --capture-game sample",
    "uv run hsm-profiler --capture-game sample | cat",
    "(uv run hsm-profiler --capture-game sample)",
    "bash -lc 'FOO=1 uv run hsm-profiler --capture-game sample'",
    "uv run hsm-profiler --capture-game 'unterminated",
])
def test_capture_is_denied(command):
    """Cover argument ordering, wrappers, compound commands, and quoting."""
    assert GUARD.blocks_capture(command)


@pytest.mark.parametrize("command", [
    "uv run hsm-profiler --help",
    "uv run hsm-profiler --seed 1 --players 3",
    "FOO=1 env BAR=2 uv run --no-sync hsm-profiler --seed 1",
    "uv run verify-hgroup",
    "uv run pytest tests/scripts/test_codex_capture_guard.py",
    "echo 'uv run hsm-profiler --capture-game sample'",
    "rg -- '--capture-game' src/rl/hsm_profiler",
    "uv run hsm-profiler --help # --capture-game sample",
    "uv run hsm-profiler --help; echo --capture-game",
    "printf '%s' --capture-game && uv run hsm-profiler --help",
])
def test_ordinary_commands_are_allowed(command):
    """Keep profiling and discussion of capture flags available."""
    assert not GUARD.blocks_capture(command)


@pytest.mark.parametrize("key", ["command", "cmd"])
def test_hook_protocol_denies_before_execution(key):
    """Feed JSON to the hook process; the supplied shell text stays inert."""
    event = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {
        key: "FOO=1 uv run hsm-profiler --seed 1 --capture-game sample",
    }}
    result = subprocess.run(
        [sys.executable, "-I", str(HOOK)], input=json.dumps(event),
        text=True, capture_output=True, check=True,
    )
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"


def test_hook_allows_normal_profiler():
    """An allowed command receives no permission override."""
    event = {"tool_name": "Bash", "tool_input": {"command": "uv run hsm-profiler --help"}}
    result = subprocess.run(
        [sys.executable, "-I", str(HOOK)], input=json.dumps(event),
        text=True, capture_output=True, check=True,
    )
    assert result.stdout == ""


def test_malformed_input_is_denied():
    """A malformed shell event must not silently pass the policy."""
    result = subprocess.run(
        [sys.executable, "-I", str(HOOK)], input='{"tool_name":"Bash"}',
        text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
