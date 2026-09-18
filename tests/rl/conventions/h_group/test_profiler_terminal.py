# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check terminal coloring of physical cards and card knowledge.

Render a range of knowledge strings into a fake color-enabled terminal. Compare
the emitted color codes and verify that removing them leaves the original
knowledge text unchanged.
"""

import io
import re
import sys

import pytest

from rl.conventions.h_group.profiler import terminal

_ALL_COLOURS = (
    ("31", "R"),
    ("33", "Y"),
    ("32", "G"),
    ("97", "W"),
    ("34", "B"),
)


@pytest.mark.parametrize(
    ("knowledge", "expected"),
    (
        ("XX|RYGWB12345", _ALL_COLOURS),
        ("XX|RYGWB2345", _ALL_COLOURS),
        ("X1|RYGWB1", _ALL_COLOURS),
        ("XX|RGWB12345", (("31", "R"), ("32", "G"), ("97", "W"), ("34", "B"))),
        ("RX|R12345", (("31", "R"), ("31", "R"))),
        ("YX|Y12345", (("33", "Y"), ("33", "Y"))),
        ("GX|G12345", (("32", "G"), ("32", "G"))),
        ("WX|W12345", (("97", "W"), ("97", "W"))),
        ("BX|B12345", (("34", "B"), ("34", "B"))),
        ("Y3|Y3", (("33", "Y3"), ("33", "Y3"))),
        ("XX|B1", (("34", "B1"),)),
        ("XX|", ()),
    ),
)
def test_terminal_colours_knowledge_consistently(
    monkeypatch: pytest.MonkeyPatch,
    knowledge: str,
    expected: tuple[tuple[str, str], ...],
) -> None:
    """Check the color codes applied to each knowledge string.

    Replace stdout with a fake terminal and enable color output. Render the
    supplied knowledge beside a physical white three, compare the colored
    fragments with expected, and check both unchanged plain text and the
    physical card's white styling.

    Args:
        monkeypatch: Pytest fixture used to replace stdout and the terminal
            environment.
        knowledge: Knowledge text covering unknown, partial, exact, or empty
            possibilities.
        expected: Ordered pairs of ANSI color numbers and the card fragments
            they should color.
    """

    # Render each knowledge string and compare its assigned terminal color codes.
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    row = f"  0 W3 || {knowledge}"

    terminal.present(f"GAME STATE\n──────────\n{row}\n", success=True)

    rendered_row = next(
        line for line in stream.getvalue().splitlines() if "|| " in line
    )
    suffix = rendered_row.split("|| ", maxsplit=1)[1]
    assert (
        tuple(re.findall(r"\x1b\[1;(\d+)m([RYGWB][0-5]?)\x1b\[0m", suffix))
        == expected
    )
    assert re.sub(r"\x1b\[[0-9;]*m", "", suffix) == knowledge
    assert "\x1b[1;97mW3\x1b[0m" in rendered_row
