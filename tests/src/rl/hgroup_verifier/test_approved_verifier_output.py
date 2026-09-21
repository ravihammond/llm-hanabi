"""Keep approved comparison reports concise without hiding changed values."""

import io
import json
from copy import deepcopy
from pathlib import Path

import pytest


def _action_report_result(action_ids, num_players=5):
    """Build comparison evidence without replaying or writing an approved game.

    Args:
        action_ids: Canonical IDs in their original catalogue array order.
        num_players: Number of players determining the action geometry.

    Returns:
        A result containing one changed verdict for each candidate action.
    """
    from rl.hgroup_verifier.command import Diagnostic, GameResult
    from rl.hgroup_verifier.comparison import compare_value

    # Keep array positions separate from IDs so ordering cannot rewrite paths.
    approved = {
        "observer_seat": 1,
        "actions": [
            {"action_id": action_id, "legal": False, "follows": False}
            for action_id in action_ids
        ],
    }
    current = deepcopy(approved)
    for action in current["actions"]:
        action["follows"] = True

    # Supply ordinary report inputs, with comparison performed by the real comparator.
    return GameResult(
        name="ordering.json",
        game={
            "num_players": num_players,
            "game_seed": 0,
            "actions": [0],
            "boundaries": [{}, approved],
        },
        current_boundaries={1: current},
        differences=[
            Diagnostic(mismatch, boundary=1, observer=1, context=current)
            for mismatch in compare_value(approved, current, "boundaries[1]")
        ],
    )


def test_compact_report_groups_clues_in_recipient_turn_order():
    """Keep each recipient's colour and rank clues together with original paths."""
    from rl.hgroup_verifier.report import print_compact

    # Bob's Donald and Alice clues reproduce the reported ordering problem.
    result = _action_report_result([14, 25, 33, 43])
    original = deepcopy(result)
    output = io.StringIO()
    print_compact(result, output)

    # Assert literal user-visible labels and source indices in the desired order.
    text = output.getvalue()
    headers = [line for line in text.splitlines() if line.startswith("Clue ")]
    assert headers == [
        "Clue Yellow to Donald (14) · ✓ FOLLOWS",
        "Clue 1 to Donald (33) · ✓ FOLLOWS",
        "Clue Green to Alice (25) · ✓ FOLLOWS",
        "Clue 1 to Alice (43) · ✓ FOLLOWS",
    ]
    assert [line for line in text.splitlines() if line.startswith("Path:")] == [
        "Path: boundaries[1].actions[0]",
        "Path: boundaries[1].actions[2]",
        "Path: boundaries[1].actions[1]",
        "Path: boundaries[1].actions[3]",
    ]
    assert text.count("false → true") == 4
    assert result == original


def test_verbose_report_groups_clues_in_recipient_turn_order():
    """Use the same recipient order for verbose evidence and exact source pointers."""
    from rl.hgroup_verifier.verbose import print_verbose

    # Render the same changed clues through the other production report interface.
    result = _action_report_result([14, 25, 33, 43])
    original = deepcopy(result)
    output = io.StringIO()
    print_verbose(result, output)

    # Verbose headings and pointers must move together, without rewriting evidence.
    lines = output.getvalue().splitlines()
    assert [line for line in lines if line.startswith("Boundary 1 ›")] == [
        "Boundary 1 › Bob › Clue Yellow to Donald (14)",
        "Boundary 1 › Bob › Clue 1 to Donald (33)",
        "Boundary 1 › Bob › Clue Green to Alice (25)",
        "Boundary 1 › Bob › Clue 1 to Alice (43)",
    ]
    assert [line for line in lines if line.startswith("Pointer:")] == [
        "Pointer:  /boundaries/1/actions/0/follows",
        "Pointer:  /boundaries/1/actions/2/follows",
        "Pointer:  /boundaries/1/actions/1/follows",
        "Pointer:  /boundaries/1/actions/3/follows",
    ]
    assert output.getvalue().count("CHANGED · Follows") == 4
    assert result == original


@pytest.mark.parametrize(
    "num_players, action_ids, expected_indices",
    [
        (2, [15, 10, 5, 0], [3, 2, 1, 0]),
        (3, [25, 20, 15, 10, 5, 0], [5, 4, 3, 1, 2, 0]),
        (4, [33, 28, 23, 18, 13, 8, 4, 0], [7, 6, 5, 2, 4, 1, 3, 0]),
        (
            5,
            [47, 43, 33, 28, 27, 25, 17, 14, 8, 7, 4, 3, 0],
            [12, 11, 10, 9, 8, 3, 7, 6, 2, 5, 4, 1, 0],
        ),
    ],
)
def test_report_orders_card_actions_before_each_recipients_clues(
    num_players, action_ids, expected_indices
):
    """Keep slot, recipient, colour and rank order for every standard game size.

    Args:
        num_players: Standard game size under test.
        action_ids: Deliberately reversed canonical action IDs.
        expected_indices: Worked display order of the original catalogue positions.
    """
    from rl.hgroup_verifier.report import print_compact

    # Reversed inputs expose every ordering level without relying on snapshot order.
    result = _action_report_result(action_ids, num_players)
    output = io.StringIO()
    print_compact(result, output)

    # Literal expected positions specify discard, play, then recipient clue order.
    assert [
        line for line in output.getvalue().splitlines() if line.startswith("Path:")
    ] == [f"Path: boundaries[1].actions[{index}]" for index in expected_indices]


def test_report_order_preserves_unavailable_actions_and_boundary_facts():
    """Retain malformed, NOOP and removed records alongside unchanged fact positions."""
    from rl.hgroup_verifier.command import Diagnostic
    from rl.hgroup_verifier.comparison import compare_value
    from rl.hgroup_verifier.report import print_compact

    # Mix sortable clues with unavailable identities and a removed current record.
    result = _action_report_result([43, None, 14, 48, 33, 25])
    approved = result.game["boundaries"][1]
    current = result.current_boundaries[1]
    approved["board"] = {"clue_tokens": 7}
    current["board"] = {"clue_tokens": 6}
    current["actions"][2]["legal"] = True
    current["actions"].pop()
    result.differences = [
        Diagnostic(mismatch, boundary=1, observer=1, context=current)
        for mismatch in compare_value(approved, current, "boundaries[1]")
    ]
    result.differences.insert(1, result.differences.pop())
    original_differences = list(result.differences)
    output = io.StringIO()
    print_compact(result, output)

    # Only recognised action slots move; every literal difference survives.
    text = output.getvalue()
    assert [line for line in text.splitlines() if line.startswith("Path:")] == [
        f"Path: boundaries[1].actions[{index}]" for index in [2, 1, 4, 3, 5, 0]
    ]
    assert (
        text.index("Path: boundaries[1].actions[2]")
        < text.index("boundaries[1].board.clue_tokens")
        < text.index("Path: boundaries[1].actions[1]")
    )
    assert "Unavailable action (48)" in text
    assert "Clue Green to Alice (25)" in text
    assert "<absent>" in text
    rows = [line for line in text.splitlines() if line.startswith(("CHANGED", "REMOVED"))]
    assert len(rows) == 8
    assert "follows" in rows[0] and "legal" in rows[1]
    assert result.differences == original_differences


def memory_corpus(monkeypatch, directory, documents):
    """Supply approved source bytes at the filesystem boundary without JSON writes.

    Args:
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
        directory: Directory whose JSON entries are supplied in memory.
        documents: Mapping from virtual filenames to their literal JSON source text.
    """

    # Keep the supplied documents in memory and intercept only their normal read and
    # discovery calls.
    contents = {directory / name: text for name, text in documents.items()}
    original_open, original_glob = Path.open, Path.glob

    def open_source(path, mode="r", *args, **kwargs):
        """Open controlled approvals read-only and pass other filesystem reads through.

        Args:
            path: Path requested through the substituted filesystem method.
            mode: Read mode requested by the caller.
            *args: Additional positional arguments accepted by the substituted interface.
            **kwargs: Additional keyword arguments accepted by the substituted interface.

        Returns:
            Read-only text stream for the requested virtual or real source.
        """

        # Serve controlled approval text from memory and delegate unrelated reads
        # unchanged.
        if path in contents:
            assert mode == "r"
            return io.StringIO(contents[path])
        return original_open(path, mode, *args, **kwargs)

    def discover(path, pattern):
        """Discover the in-memory corpus through the normal directory interface.

        Args:
            path: Path requested through the substituted filesystem method.
            pattern: Discovery pattern passed to the directory interface.

        Returns:
            Iterator over virtual corpus paths or the original directory matches.
        """

        # Expose virtual corpus entries only for the controlled directory.
        return iter(contents) if path == directory else original_glob(path, pattern)

    monkeypatch.setattr(Path, "open", open_source)
    monkeypatch.setattr(Path, "glob", discover)


def approved_example():
    """Read the user's approved example into memory without changing its file.

    Returns:
        The committed approved game decoded into a fresh in-memory mapping.
    """

    # Load the committed approval through the verifier’s locator without writing to its
    # directory.
    from rl.hgroup_verifier.command import GAMES_DIRECTORY

    return json.loads((GAMES_DIRECTORY / "0-5-28-7-9.json").read_text())


@pytest.mark.jax
def test_default_report_names_actions_and_preserves_every_difference(capsys):
    """Scan real seed-zero failures without losing values or convention status.

    Args:
        capsys: Pytest fixture capturing unexpected standard output from verification.
    """

    # Run the real comparison and inspect its complete counts, action context, and
    # plain-text details.
    from rl.hgroup_verifier.command import GAMES_DIRECTORY, run_suite

    output = io.StringIO()
    assert run_suite(GAMES_DIRECTORY, stream=output) == 1
    assert capsys.readouterr().out == ""
    text = output.getvalue()
    assert "H-Group verification" in text
    assert "32 differences" in text
    assert "21 added · 0 removed · 11 changed · 0 type" in text
    assert "Boundary 3 · Donald, seat 3 · After 3 completed actions" in text
    assert "Clue 2 to Bob (39) · ✗ VIOLATES" in text
    assert "Path: boundaries[3].actions[39]" in text
    assert "rules.save_principle.follows" in text
    assert "false → true" in text
    assert "immediate_play=[G2]" in text
    assert text.count("ADDED ") == 21
    assert text.count("CHANGED ") == 11
    assert "0 replay errors" in text
    assert "Profiler context" not in text
    assert "\033[" not in text


class TerminalStream(io.StringIO):
    """Capture output while advertising ordinary terminal color support."""

    def isatty(self) -> bool:
        """Identify this stream as a color-capable terminal.

        Returns:
            True so the public reporter exercises its terminal presentation.
        """
        # Only the destination changes; all verification decisions remain real.
        return True


@pytest.mark.jax
def test_verbose_report_links_literal_assertions_to_profiler_context():
    """Investigate action 39 at its exact pre-action boundary and approved lines."""

    # Render the real verbose comparison and check literal source coordinates beside
    # replay context.
    from rl.hgroup_verifier.command import GAMES_DIRECTORY, run_suite

    output = io.StringIO()
    assert run_suite(GAMES_DIRECTORY, verbose=True, stream=output) == 1
    text = output.getvalue()
    assert "actual boundary" not in text
    assert "[4/4] CHANGED · Meaning / 2 Save" in text
    assert "Pointer:  /boundaries/3/actions/39/two_save_meaning" in text
    assert "0-5-28-7-9.json:18449:11" in text
    assert '> 18449 | "two_save_meaning": false,' in text
    assert "Expected: false  (boolean)" in text
    assert "Received: true  (boolean)" in text
    assert "Approved parent:" in text
    assert "0-5-28-7-9.json:18380:9" in text
    assert "The field is absent." in text
    assert "Donald — seat 3 — Player 0" in text
    assert "After 3 completed actions; before Donald's next action" in text
    assert "Candidate at this boundary; not played in the prefix" in text
    assert "Bob — Card 0 (Y2) · seat 1 · stable card ID 4" in text
    assert "1  Alice  Clue 1 to Bob (28)" in text
    assert "2  Bob  Play card 3 (7) · G1" in text
    assert "3  Cathy  Clue Yellow to Donald (9)" in text
    assert text.count("Reproduce — Profiler") == 4
    assert "--seed 0 --turn 3 --preset-actions 28,7,9" in text
    assert "--seed 0 --preset-actions 28,7,9" in text
    assert "--preset-actions 28,7,9,39" not in text
    assert text.count("Profiler context — Approved") == 21
    assert text.count("Profiler context — Current") == 21
    assert "Identity detail: <absent from approved JSON>" in text
    assert "Play ✓ (G2; delayed R2,Y2,W2,B2)" in text
    assert "2 Save ✓ (R2,B2)" in text
    assert "Classification changed: no" in text
    assert "Exit code      1" in text


@pytest.mark.jax
def test_selected_step_uses_approved_catalogue_location(tmp_path, monkeypatch):
    """Keep a selected-step comparison distinct at the actual pre-action source.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Change one in-memory catalogue verdict, then check the selected step points back
    # to that source entry.
    from rl.hgroup_verifier.command import run_suite

    document = approved_example()
    document["actions"] = [28]
    document["boundaries"] = document["boundaries"][:2]
    document["boundaries"][0]["actions"][28]["follows"] = False
    memory_corpus(
        monkeypatch, tmp_path, {"selected.json": json.dumps(document, indent=2)}
    )
    output = io.StringIO()
    assert run_suite(tmp_path, verbose=True, stream=output) == 1
    text = output.getvalue()
    assert "Comparison: Selected-step result against approved catalogue" in text
    assert text.count("Pointer:  /boundaries/0/actions/28/follows\n") == 2
    assert "actions[action_id=" not in text
    assert (
        "Selected next in the recorded prefix; inspected before it was played" in text
    )
    assert "Selected-step classification: ✓ FOLLOWS" in text
    assert "--turn 0 --preset-actions ''" in text


@pytest.mark.jax
def test_selected_action_id_is_distinct_from_its_reordered_approved_index(
    tmp_path, monkeypatch
):
    """Identify the actual selected clue when its approval occupies another index.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Reorder the in-memory catalogue and confirm action identity remains separate from
    # array position.
    from rl.hgroup_verifier.command import run_suite

    document = approved_example()
    document["actions"] = [28]
    document["boundaries"] = document["boundaries"][:2]
    actions = document["boundaries"][0]["actions"]
    actions[28]["follows"] = False
    actions[27], actions[28] = actions[28], actions[27]
    memory_corpus(
        monkeypatch, tmp_path, {"reordered.json": json.dumps(document, indent=2)}
    )
    output = io.StringIO()
    assert run_suite(tmp_path, verbose=True, stream=output) == 1
    text = output.getvalue()
    selected = text.split(
        "Comparison: Selected-step result against approved catalogue\n", 1
    )[1]
    assert "Selected action: Alice — Clue 1 to Bob (28)" in selected
    assert "Pointer:  /boundaries/0/actions/27/follows" in selected
    assert "Catalogue array index: 27" in text
    assert "Action: Clue Blue to Emily (27)" in text


@pytest.mark.jax
def test_play_candidate_identifies_its_owner_slot_and_stable_card(
    tmp_path, monkeypatch
):
    """Give card actions the same complete physical references as clue focuses.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Change the candidate’s in-memory value and inspect its owner, current slot, and
    # stable card references.
    from rl.hgroup_verifier.command import run_suite

    document = approved_example()
    document["actions"] = []
    document["boundaries"] = document["boundaries"][:1]
    document["boundaries"][0]["actions"][4]["follows"] = 0
    memory_corpus(monkeypatch, tmp_path, {"play.json": json.dumps(document, indent=2)})
    output = io.StringIO()
    assert run_suite(tmp_path, verbose=True, stream=output) == 1
    text = output.getvalue()
    assert "Play card 0 (4)" in text
    assert "Card:         Alice — Card 0 (W3) · seat 0 · stable card ID 0" in text
    assert "Candidate at this boundary; not played in the prefix" in text
    assert "--turn 0 --preset-actions ''" in text


@pytest.mark.jax
def test_beliefs_and_ordered_decks_keep_literal_values_and_source_coordinates(
    tmp_path, monkeypatch
):
    """Investigate named cards and ordered values using their real approved source.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Alter the in-memory belief and deck values, then require their literal values and
    # coordinates in the report.
    from rl.hgroup_verifier.command import run_suite

    document = approved_example()
    document["actions"] = []
    document["boundaries"] = document["boundaries"][:1]
    document["deck_order"].reverse()
    document["seat_order"].reverse()
    card = document["boundaries"][0]["hands"][0]["cards"][0]
    card["grounded"] = None
    del card["meanings"]["play"]
    card["ready"]["prompt"] = ["B5"]
    card["a.b/~"] = 'two  spaces and a quoted "field"'
    source = "\n\n" + json.dumps(document, indent=4)
    line = source[: source.index('"a.b/~"')].count("\n") + 1
    memory_corpus(monkeypatch, tmp_path, {"beliefs.json": source})
    output = io.StringIO()
    assert run_suite(tmp_path, verbose=True, stream=output) == 1
    text = output.getvalue()
    assert "Beliefs — Alice's hand" in text
    assert "Perspective: Alice — seat 0 — Player 4" in text
    assert "Perspective: Alice — seat 0 — Player 2" in text
    assert "Alice — Card 0 (W3) · seat 0 · stable card ID 0" in text
    assert "TYPE · Beliefs / Grounded" in text
    assert "ADDED · Meaning / Play" in text
    assert "CHANGED · Ready / Prompt" in text
    assert "Pointer:  /boundaries/0/hands/0/cards/0/a.b~1~0" in text
    assert f"beliefs.json:{line}:29" in text
    assert 'Expected: "two  spaces and a quoted \\"field\\""  (string)' in text
    assert "Expected: null  (null)" in text
    assert "Received: <absent>  (absent)" in text
    assert "Differing positions (zero-based)" in text
    assert '[0] "G2" → "W3"' in text
    assert '[49] "W3" → "G2"' in text
    assert json.dumps(document["deck_order"], indent=2) in text
    assert "Investigation starting points" in text
    assert "profiler/snapshot.py:" in text


@pytest.mark.jax
def test_normal_output_preserves_the_end_of_a_changed_deck(tmp_path, monkeypatch):
    """Show every card in a changed Deck Order even in the normal report.

    Args:
        tmp_path: Isolated approved-data stand-in.
        monkeypatch: Supply the read-only corpus at the filesystem boundary.
    """
    from rl.hgroup_verifier import command as verify

    # A long deck mismatch must not hide the last reviewed identity behind ellipses.
    document = approved_example()
    document["actions"] = []
    document["boundaries"] = document["boundaries"][:1]
    document["deck_order"] = ["R1"] * 49 + ["B5"]
    document["literal_text"] = 'two  spaces and "quotes" ' * 12
    memory_corpus(monkeypatch, tmp_path, {"deck.json": json.dumps(document)})
    output = io.StringIO()
    assert verify.run_suite(tmp_path, stream=output) == 1
    assert json.dumps(document["deck_order"]) in " ".join(output.getvalue().split())
    assert json.dumps(document["literal_text"]) in output.getvalue()
    assert "\033[" not in output.getvalue()


@pytest.mark.jax
def test_replay_error_preserves_mismatches_and_continues_to_a_passing_game(
    tmp_path, monkeypatch
):
    """Identify the failed action and incomplete replay without dropping differences.

    Args:
        tmp_path: Isolated fixture corpus with a failing and a healthy game.
        monkeypatch: Supply the read-only corpus at the filesystem boundary.
    """
    from rl.hgroup_verifier import command as verify

    # Keep a visible belief difference before a later illegal recorded move.
    document = approved_example()
    document["actions"] = [32]
    document["boundaries"] = document["boundaries"][:1]
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = ["Y2"]
    healthy = approved_example()
    healthy["actions"] = []
    healthy["boundaries"] = healthy["boundaries"][:1]
    # Literal evidence from the handed-over audit, used only in memory as test data.
    for action, meanings in {
        10: {"immediate_play": ["G1"]},
        12: {"immediate_play": ["B1"]},
        19: {"immediate_play": ["Y1"]},
        28: {"immediate_play": ["R1", "Y1", "G1", "W1", "B1"]},
        29: {"two_save": ["R2", "Y2", "G2"]},
        38: {"immediate_play": ["R1", "Y1", "G1", "W1", "B1"]},
    }.items():
        healthy["boundaries"][0]["actions"][action]["meaning_identities"] = meanings
    memory_corpus(
        monkeypatch,
        tmp_path,
        {
            "a-error.json": json.dumps(document, indent=2),
            "b-healthy.json": json.dumps(healthy, indent=2),
        },
    )
    output = io.StringIO()
    assert verify.run_suite(tmp_path, verbose=True, stream=output) == 1

    text = output.getvalue()
    assert "ERROR  Replay incomplete" in text
    assert "Attempted: Alice — Clue 5 to Bob (32)" in text
    assert "Last completed boundary: 0" in text
    assert "ValueError" in text and "Traceback" in text
    assert "CHANGED · Beliefs / Grounded" in text
    assert "PASS  b-healthy.json" in text
    assert "1 passed · 1 failed" in text
    assert "Replay errors  1" in text
    assert "Exit code      1" in text


@pytest.mark.jax
def test_terminal_categories_and_no_color_keep_the_same_differences(
    tmp_path, monkeypatch
):
    """Use restrained color with textual categories, and honor NO_COLOR in verbose logs.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Render through the terminal and no-color paths while retaining the same
    # categorized differences.
    from rl.hgroup_verifier.command import run_suite

    document = approved_example()
    document["actions"] = []
    document["boundaries"] = document["boundaries"][:1]
    document["boundaries"][0]["board"]["clue_tokens"] = 7
    document["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = None
    document["extra"] = False
    memory_corpus(
        monkeypatch,
        tmp_path,
        {
            "categories.json": json.dumps(document),
            "invalid.json": "{invalid",
        },
    )
    monkeypatch.delenv("NO_COLOR", raising=False)
    terminal = TerminalStream()
    assert run_suite(tmp_path, stream=terminal) == 1
    colored = terminal.getvalue()
    for label, color in (
        ("FAIL", 31),
        ("ERROR", 31),
        ("ADDED", 33),
        ("REMOVED", 31),
        ("CHANGED", 36),
        ("TYPE", 35),
    ):
        assert f"\033[{color}m{label}" in colored
    monkeypatch.setenv("NO_COLOR", "1")
    plain = TerminalStream()
    assert run_suite(tmp_path, verbose=True, stream=plain) == 1
    assert "\033[" not in plain.getvalue()
    assert "6 added · 1 removed · 1 changed · 1 type" in colored
    assert "6 added · 1 removed · 1 changed · 1 type" in plain.getvalue()


@pytest.mark.jax
def test_absent_records_and_minified_sources_have_honest_small_locations(
    tmp_path, monkeypatch
):
    """Locate actual parents, including duplicate keys, without inventing replay state.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.
    """

    # Compare virtual missing and compact records, then check that reported locations
    # stay within their real source.
    from rl.hgroup_verifier.command import run_suite

    parent_line = _supply_absent_and_minified_records(tmp_path, monkeypatch)
    output = io.StringIO()
    assert run_suite(tmp_path, verbose=True, stream=output) == 1
    text = output.getvalue()
    assert 'Parent pointer: "" (document root)' in text
    assert "This location identifies its containing array." in text
    play = text.split("Pointer:  /boundaries/0/hands/0/cards/0/meanings/play\n", 1)[1]
    assert f"duplicate.json:{parent_line}:15" in play.split("Expected:", 1)[0]
    assert (
        "State:        Approved-only boundary; current replay did not produce it"
        in text
    )
    assert "Approved observer: Bob — seat 1 — Player 3" in text
    assert "Reproduction unavailable: boundary exceeds the recorded prefix." in text
    excerpts = [line for line in text.splitlines() if " | " in line]
    assert excerpts and max(map(len, excerpts)) <= 150
    assert "Replay errors  0" in text


def _supply_absent_and_minified_records(tmp_path, monkeypatch):
    """Supply the original missing, duplicate-key, and compact records in memory.

    Args:
        tmp_path: Isolated temporary directory used as the virtual corpus location.
        monkeypatch: Pytest fixture restoring the controlled filesystem or environment substitutions.

    Returns:
        The original source line identifying the duplicate-key parent.
    """

    # Prepare missing, duplicate-key, and compact documents through the in-memory
    # filesystem boundary.
    added = approved_example()
    added["actions"], added["boundaries"] = [], []
    del added["deck_order"]
    removed = approved_example()
    removed["actions"] = []
    removed["boundaries"] = removed["boundaries"][:2]
    duplicate = approved_example()
    duplicate["actions"] = []
    duplicate["boundaries"] = duplicate["boundaries"][:1]
    del duplicate["boundaries"][0]["hands"][0]["cards"][0]["meanings"]["play"]
    source = json.dumps(duplicate, indent=2).replace(
        '"meanings": {',
        '"meanings": {"play": ["obsolete"]},\n              "meanings": {',
        1,
    )
    parent_line = source[: source.index('"obsolete"')].count("\n") + 2
    minified = approved_example()
    minified["actions"] = []
    minified["boundaries"] = minified["boundaries"][:1]
    minified["boundaries"][0]["hands"][0]["cards"][0]["grounded"] = None
    memory_corpus(
        monkeypatch,
        tmp_path,
        {
            "added.json": json.dumps(added, indent=2),
            "duplicate.json": source,
            "minified.json": json.dumps(minified),
            "removed.json": json.dumps(removed, indent=2),
        },
    )
    return parent_line
