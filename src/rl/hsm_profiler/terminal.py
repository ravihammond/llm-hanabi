"""Own final interactive and redirected terminal presentation."""

from __future__ import annotations

import os
import re
import sys
import textwrap
from typing import Any

MAJOR_REPORT_SECTIONS = (
    "RUN CONTEXT",
    "GAME STATE",
    "BELIEF",
    "ACTIONS",
    "TIMED TURNS",
    "TIMING SUMMARY",
    "GAME COMPLETION",
    "TECHNICAL APPENDIX",
)

ANSI_RESET = "\033[0m"
_CARD_CODES = {
    "R": "1;31",
    "Y": "1;33",
    "G": "1;32",
    "W": "1;97",
    "B": "1;34",
}


def _presentation_enabled(stream: Any) -> bool:
    """Return whether the receiving terminal permits styled output.

    Args:
        stream: Destination receiving the formatted report.

    Returns:
        Whether this destination supports the configured presentation.
    """

    # Honor the receiving terminal and environment before enabling styled output.
    return bool(
        hasattr(stream, "isatty")
        and stream.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
        and "CI" not in os.environ
        and "NO_COLOR" not in os.environ
    )


def _report_width(stream: Any) -> int:
    """Determine the receiving terminal's available report width.

    Args:
        stream: Destination receiving the formatted report.

    Returns:
        Report width in characters using the established terminal bounds.
    """

    # Use the terminal width with the existing fallback when it cannot be queried.
    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 80
    return max(20, columns - 1)


def _ansi(text: str, code: str) -> str:
    """Wrap text in one ANSI style and restore the default afterward.

    Args:
        text: Text to format without altering its literal contents.
        code: ANSI color or style code.

    Returns:
        Styled text followed by an ANSI reset.
    """

    # Surround the content with the requested style and an explicit reset.
    return f"\033[{code}m{text}{ANSI_RESET}"


def _style_card_shorthand(content: str) -> str:
    """Apply consistent suit colours to card and knowledge shorthand.

    Args:
        content: Report text containing card identities or literal knowledge.

    Returns:
        Text with ANSI suit colours applied to recognized shorthand.
    """

    # Apply the same suit mapping to every recognized identity and color hint.

    def style_match(match: re.Match[str]) -> str:
        """Style one identity, possibility sequence, or colour hint.

        Args:
            match: Matched identity or color shorthand.

        Returns:
            Matched shorthand with its existing suit or hint styling.
        """
        symbols, suffix = match.groups()
        # Keep a complete identity's rank in the same colour as its suit.
        if len(symbols) == len(suffix) == 1 and suffix != "X":
            return _ansi(match.group(0), _CARD_CODES[symbols])
        return (
            "".join(_ansi(symbol, _CARD_CODES[symbol]) for symbol in symbols) + suffix
        )

    return re.sub(
        r"(?<![A-Za-z0-9])([RYGWB]+)([0-5]+|X(?=\|))(?![A-Za-z0-9])",
        style_match,
        content,
    )


def _style_content(content: str, *, section: str | None) -> str:
    """Style one report line according to its semantic section.

    Args:
        content: Plain report line before terminal styling.
        section: Current report section, or None outside a panel.

    Returns:
        Report text with section labels and semantic checks colored.
    """
    if not content:
        return content

    # Clue markers share the muted labels and colored ticks used by rule checks.
    if (section == "ACTIONS" and content.startswith(" ")) or (
        section == "BELIEF" and content.lstrip() == "Clued ✓"
    ):
        return "".join(
            (
                _ansi(part, "32" if part == "✓" else "31")
                if part in {"✓", "✗"}
                else _ansi(part, "2;37")
            )
            for part in re.split(r"([✓✗])", content)
            if part
        )

    # Keep action IDs quiet while highlighting cards, headings, and verdicts.
    if section == "ACTIONS":
        content = re.sub(
            r"\(\d+\)(?=(?:  (?:✓ FOLLOWS|✗ VIOLATES|⚠ CAPACITY OVERFLOW))?$)",
            lambda match: _ansi(match.group(0), "2;37"),
            content,
        )
    if (
        content.isupper()
        and any(character.isalpha() for character in content)
        and not any(character.isdigit() for character in content)
        and "|" not in content
    ):
        return _ansi(content, "1;37")
    if set(content.strip()) == {"─"}:
        return _ansi(content, "34")
    if section == "BELIEF" and content.startswith("Hand: "):
        return _ansi(content, "1;37")
    if section == "BELIEF" and re.match(r"Card \d+ \(", content):
        return _style_card_shorthand(_ansi(content, "1;37"))
    follow_marker = "\0HSM_FOLLOWS\0"
    violation_marker = "\0HSM_VIOLATES\0"
    styled = content.replace("✓ FOLLOWS", follow_marker)
    styled = styled.replace("✗ VIOLATES", violation_marker)
    styled = styled.replace("✓", _ansi("✓", "32"))
    styled = styled.replace("✗", _ansi("✗", "31"))
    styled = styled.replace(follow_marker, _ansi("✓ FOLLOWS", "32"))
    styled = styled.replace(violation_marker, _ansi("✗ VIOLATES", "31"))
    if styled != content:
        return _style_card_shorthand(styled)
    if ":" in content and not content.lstrip().startswith(("├", "└", "│", "↓")):
        label, value = content.split(":", 1)
        label_code = "34" if section == "RUN CONTEXT" else "2;37"
        styled = f"{_ansi(label + ':', label_code)}{_ansi(value, '1;37')}"
    return _style_card_shorthand(styled)


def _wrapped_lines(line: str, width: int) -> tuple[str, ...]:
    """Wrap a line while preserving identity lists and indentation.

    Args:
        line: Original report line to wrap.
        width: Available output width in characters.

    Returns:
        Wrapped lines preserving the established report indentation.
    """

    # Wrap report text using the existing indentation and identity-list boundaries.
    if not line:
        return ("",)
    leading = line[: len(line) - len(line.lstrip())]
    continuation = leading + ("  " if leading else "")
    identity_list = re.fullmatch(
        r"(?P<prefix>\s*[^:]+: )(?P<identities>[RYGWB][1-5](?:,[RYGWB][1-5])*)",
        line,
    )
    if identity_list is not None:
        prefix = identity_list.group("prefix")
        identities = identity_list.group("identities").split(",")
        pieces = tuple(
            identity + ("," if index < len(identities) - 1 else "")
            for index, identity in enumerate(identities)
        )
        rows: list[str] = []
        current = prefix
        for piece in pieces:
            if len(current) + len(piece) > width and current != prefix:
                rows.append(current)
                current = continuation + piece
            else:
                current += piece
        rows.append(current)
        return tuple(rows)
    wrapped = textwrap.wrap(
        line,
        width=max(1, width),
        subsequent_indent=continuation,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=False,
        drop_whitespace=True,
    )
    return tuple(wrapped or ("",))


def _panel_heading(section: str, width: int) -> str:
    """Render the shared opening border for one terminal report section.

    Args:
        section: Current report section, if any.
        width: Available output width in characters.

    Returns:
        Opening panel border containing the section heading.
    """

    # Fit the section title into the opening border for this report width.
    suffix = max(1, width - len(section) - 4)
    return _ansi("╭─ ", "34") + _ansi(section, "1;37") + _ansi(" " + "─" * suffix, "34")


def _interactive_report(report: str, stream: Any) -> str:
    """Render report sections as panels sized for the receiving terminal.

    Args:
        report: Complete plain-text report to present.
        stream: Destination receiving the formatted report.

    Returns:
        Complete report formatted as terminal-width panels.
    """

    # Accumulate each section into a panel and preserve meaningful interior blank lines.
    width = _report_width(stream)
    content_width = max(1, width - 2)
    rendered: list[str] = []
    current_section: str | None = None
    pending_blank_lines = 0
    skip_rule = False

    def close_panel() -> None:
        """Close the current panel without trailing empty rows.
        """

        # Flush the current panel without retaining trailing empty rows.
        nonlocal pending_blank_lines
        pending_blank_lines = 0
        if current_section is not None:
            rendered.append(_ansi("╰" + "─" * (width - 1), "34"))

    def flush_blank_lines() -> None:
        """Retain meaningful empty rows inside the current panel.
        """

        # Emit pending blank rows only when the current panel already has content.
        nonlocal pending_blank_lines
        rendered.extend(_ansi("│", "34") for _ in range(pending_blank_lines))
        pending_blank_lines = 0

    for raw_line in report.splitlines():
        if raw_line in MAJOR_REPORT_SECTIONS:
            close_panel()
            if rendered and rendered[-1] != "":
                rendered.append("")
            current_section = raw_line
            rendered.append(_panel_heading(raw_line, width))
            skip_rule = True
            continue
        if skip_rule and set(raw_line) == {"─"}:
            skip_rule = False
            continue
        skip_rule = False
        if current_section is None:
            for wrapped in _wrapped_lines(raw_line, width):
                rendered.append(
                    _ansi(wrapped, "1;37")
                    if wrapped == "HANABI CONVENTION PROFILER"
                    else wrapped
                )
            continue
        if not raw_line:
            pending_blank_lines += 1
            continue
        flush_blank_lines()
        for wrapped in _wrapped_lines(raw_line, content_width):
            rendered.append(
                _ansi("│ ", "34") + _style_content(wrapped, section=current_section)
            )
    close_panel()
    return "\n".join(rendered) + "\n"


def present(report: str, *, success: bool, worker_stdout: str = "") -> None:
    """Publish exactly one final report on the success-appropriate stream.

    Args:
        report: Complete plain-text report to present.
        success: Whether the report describes successful execution.
        worker_stdout: Captured worker output to preserve before the report.
    """

    # Choose the result stream first, then preserve worker output before the final report.

    stream = sys.stdout if success else sys.stderr
    rendered = (
        _interactive_report(report, stream) if _presentation_enabled(stream) else report
    )
    if success and worker_stdout:
        print(worker_stdout, end="", file=sys.stdout)
    print(rendered, end="", file=stream)
