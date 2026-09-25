"""Reject literal profiler capture commands submitted through Codex shell tools.

This is a command guard, not a complete shell interpreter or security boundary.
It never executes the inspected command and has no effect on manual terminals.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import PurePosixPath

ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "\n"}
REASON = (
    "Codex may not run hsm-profiler with --capture-game. "
    "Approved games are maintained by the user; run captures manually outside Codex."
)


def command_start(words: list[str]) -> list[str]:
    """Strip common command wrappers and environment assignment prefixes."""
    while words:
        name = PurePosixPath(words[0]).name
        if ASSIGNMENT.match(words[0]) or name in {"command", "exec", "nohup"}:
            words = words[1:]
        elif name == "env":
            words = words[1:]
            while words and words[0].startswith("-"):
                option = words.pop(0)
                if option in {"-u", "--unset", "-C", "--chdir"} and words:
                    words.pop(0)
        else:
            break
    return words


def is_capture(words: list[str], depth: int) -> bool:
    """Recognize a uv invocation or a literal shell command-string wrapper."""
    words = command_start(words)
    if not words:
        return False
    name = PurePosixPath(words[0]).name
    if name in {"sh", "bash", "zsh", "dash"} and depth < 8:
        for index, word in enumerate(words[1:], 1):
            if word.startswith("-") and "c" in word[1:] and index + 1 < len(words):
                return blocks_capture(words[index + 1], depth + 1)
    if name != "uv" or "run" not in words[1:]:
        return False
    arguments = words[words.index("run") + 1 :]
    # Options may occur before the executable and capture arguments in any order.
    profiler = any(PurePosixPath(word).name == "hsm-profiler" for word in arguments)
    capture = any(word.split("=", 1)[0] == "--capture-game" for word in arguments)
    return profiler and capture


def blocks_capture(command: str, depth: int = 0) -> bool:
    """Inspect shell words without expanding variables or running any code."""
    lexer = shlex.shlex(command.replace("\\\n", ""), posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        # Malformed quoting must not let an otherwise obvious capture through.
        return all(part in command for part in ("uv", "run", "hsm-profiler", "--capture-game"))
    segment: list[str] = []
    for word in [*words, ";"]:
        if word in SEPARATORS or (word and all(char in ";&|()\n" for char in word)):
            if is_capture(segment, depth):
                return True
            segment = []
        else:
            segment.append(word)
    return False


def main() -> int:
    """Read a Codex hook event and return an explicit pre-execution denial."""
    try:
        event = json.load(sys.stdin)
        if event.get("tool_name") not in {"Bash", "exec_command", "shell", "shell_command"}:
            return 0
        tool_input = event["tool_input"]
        command = tool_input.get("command", tool_input.get("cmd"))
        if not isinstance(command, str):
            raise ValueError("Expected a shell command string")
        if not blocks_capture(command):
            return 0
        reason = REASON
    except (ValueError, KeyError, TypeError, AttributeError):
        reason = "Capture guard could not read the shell hook input; command rejected."
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
