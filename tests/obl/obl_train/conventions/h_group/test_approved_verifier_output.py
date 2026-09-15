"""Keep approved comparison reports concise without hiding changed values."""

import io
import json

from tests.obl.obl_train.conventions.h_group import (
    approved_verifier_test_support as cases,
)


class TerminalStream(io.StringIO):
    """Capture output while advertising ordinary terminal color support."""

    def isatty(self) -> bool:
        """Identify this stream as a color-capable terminal.

        Returns:
            True so the public reporter exercises its terminal presentation.
        """
        # Only the destination changes; all verification decisions remain real.
        return True


def test_normal_output_preserves_the_end_of_a_changed_deck(
    tmp_path, monkeypatch
):
    """Show every card in a changed Deck Order even in the normal report.

    Args:
        tmp_path: Isolated approved-data stand-in.
        monkeypatch: Replace only the shared generation dependency.
    """
    from tests.obl.obl_train.conventions.h_group.approved import verify

    # A long deck mismatch must not hide the last reviewed identity behind ellipses.
    cases.install_fake_replay(monkeypatch)
    path = cases.write_game(tmp_path)
    document = json.loads(path.read_text())
    document["deck_order"] = ["R1"] * 49 + ["B5"]
    path.write_text(json.dumps(document))
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    assert json.dumps(document["deck_order"]) in output.getvalue()
    assert "\033[" not in output.getvalue()


def test_terminal_color_and_verbose_context_preserve_failure_details(
    tmp_path, monkeypatch
):
    """Distinguish passing games, differences, and operational errors visually.

    Args:
        tmp_path: Isolated fixture corpus with a failing and a healthy game.
        monkeypatch: Replace only the shared generation dependency.
    """
    from tests.obl.obl_train.conventions.h_group.approved import verify

    # Keep a visible belief difference before a later illegal recorded move.
    cases.install_fake_replay(monkeypatch)
    path = cases.write_game(tmp_path, actions=(99,))
    document = json.loads(path.read_text())
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    path.write_text(json.dumps(document))
    cases.write_game(tmp_path, seed=1)
    output = TerminalStream()
    assert verify.run_suite(tmp_path, verbose=True, stream=output) == 1

    # Verbose output adds context and traceback while preserving concise statuses.
    text = output.getvalue()
    assert "\033[31mFAIL" in text and "\033[32mPASS" in text
    assert "\033[33mValueError" in text
    assert "actual boundary 0:" in text and "Traceback" in text
