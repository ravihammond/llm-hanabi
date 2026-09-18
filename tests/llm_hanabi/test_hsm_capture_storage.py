"""Protect reviewed game prefixes when the CLI saves directly to approved storage."""

import copy
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from obl.obl_train.hsm_profiler import output


def _game(actions=(), *, seed=0, players=5):
    """Build small independent documents for testing storage behavior.

    Args:
        actions: Exact ordered action history.
        seed: Resolved Game Seed.
        players: Number of players in the document.

    Returns:
        A document with stable layout and deterministic boundary facts.
    """
    # Keep the old boundary facts stable while appending a requested history.
    return {
        "game_seed": seed,
        "num_players": players,
        "deck_order": ["R1", "Y2"],
        "seat_order": list(range(players)),
        "actions": list(actions),
        "boundaries": [
            {"boundary": boundary, "follow": True}
            for boundary in range(len(actions) + 1)
        ],
    }


@pytest.fixture
def games(tmp_path, monkeypatch):
    """Redirect approved saves into an isolated directory.

    Args:
        tmp_path: Temporary test workspace.
        monkeypatch: Replace the production approval location.

    Returns:
        The directory where this test's approved games will be saved.
    """
    # Point the real writer at temporary storage without creating it in advance.
    approved = tmp_path / "approved"
    monkeypatch.setattr(output, "APPROVED_DIRECTORY", approved)
    return approved / "games"


def test_empty_prefix_creates_the_default_directory_and_filename(games):
    """Save boundary zero using only the generated game coordinates.

    Args:
        games: Isolated approved-game directory.
    """
    # A first save creates its directory and exactly one readable game document.
    document = _game()
    assert output.write_capture(document) == 0
    path = games / "0-5.json"
    assert list(games.iterdir()) == [path]
    assert path.read_text() == json.dumps(document, indent=2, allow_nan=False) + "\n"


@pytest.mark.parametrize("actions", [(), (18,), (18, 18)])
def test_existing_longer_prefix_is_left_untouched(games, capsys, actions):
    """Reuse a covering trajectory without rewriting its reviewed values.

    Args:
        games: Isolated approved-game directory.
        capsys: Captured status messages.
        actions: A covered requested prefix, including an identical history.
    """
    # Save the longer game once and remember both its bytes and modification time.
    output.write_capture(_game((18, 18)))
    path = games / "0-5-18-18.json"
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert output.write_capture(_game(actions)) == 0

    # Repeating or shortening the request only identifies the covering file.
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(games.iterdir()) == [path]
    assert f"Already covered by {path}" in capsys.readouterr().out


def test_extension_preserves_boundaries_and_retires_the_shorter_file(games):
    """Replace the longest exact prefix only after saving its complete extension.

    Args:
        games: Isolated approved-game directory.
    """
    # A stale shorter ancestor must not displace the longest matching approval.
    original = _game((18,))
    output.write_capture(original)
    ancestor = games / "0-5.json"
    ancestor.write_text(json.dumps(_game()))
    extended = _game((18, 18, 7))
    assert output.write_capture(extended) == 0

    # The replacement includes every old boundary and only the longest is retired.
    path = games / "0-5-18-18-7.json"
    saved = json.loads(path.read_text())
    assert saved == extended
    assert saved["boundaries"][:2] == original["boundaries"]
    assert not (games / "0-5-18.json").exists()
    assert set(games.iterdir()) == {ancestor, path}


@pytest.mark.parametrize(
    "other", [_game((7,)), _game((18,), seed=1), _game((18,), players=3)]
)
def test_divergent_histories_and_other_games_remain_separate(games, other):
    """Keep unrelated trajectories and game coordinates in their own files.

    Args:
        games: Isolated approved-game directory.
        other: An unrelated game document that must survive the new save.
    """
    # Save an unrelated approval before adding a repeated-action trajectory.
    output.write_capture(other)
    before = {path: path.read_bytes() for path in games.iterdir()}
    output.write_capture(_game((18, 18)))

    # Only the requested trajectory is added; existing bytes stay identical.
    assert len(list(games.iterdir())) == 2
    assert (games / "0-5-18-18.json").exists()
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("deck_order", ["Y2", "R1"]),
        ("seat_order", [4, 3, 2, 1, 0]),
        ("boundaries", [{"boundary": 0, "follow": False}]),
        ("boundaries", [{"boundary": 0, "follow": 1}]),
        ("boundaries", [{"boundary": 0.0, "follow": True}]),
        ("boundaries", [{"boundary": 0}]),
        ("boundaries", [{"boundary": 0, "follow": True, "extra": []}]),
        ("extra", "unexpected field"),
    ],
)
def test_extension_rejects_changed_values_types_and_fields(games, field, replacement):
    """Refuse an extension that would alter any previously approved fact.

    Args:
        games: Isolated approved-game directory.
        field: Document field to change in the fresh capture.
        replacement: A regression, including type-only or structural changes.
    """
    # Keep a reviewed opening on disk before introducing a fresh-capture regression.
    output.write_capture(_game())
    path = games / "0-5.json"
    before = path.read_bytes()
    document = _game((18,))
    document[field] = copy.deepcopy(replacement)
    with pytest.raises(ValueError, match="Approved prefix differs"):
        output.write_capture(document)

    # Comparison fails before either the old file or its replacement is touched.
    assert path.read_bytes() == before
    assert list(games.iterdir()) == [path]


def test_extension_ignores_json_object_key_order(games):
    """Compare facts independently of an existing file's JSON formatting.

    Args:
        games: Isolated approved-game directory.
    """
    # Existing approvals can have different object key order and indentation.
    output.write_capture(_game())
    path = games / "0-5.json"
    path.write_text(json.dumps(_game(), sort_keys=True))
    assert output.write_capture(_game((18,))) == 0
    assert not path.exists()
    assert json.loads((games / "0-5-18.json").read_text()) == _game((18,))


@pytest.mark.parametrize("invalid", [float("nan"), object()])
def test_serialization_failure_leaves_approved_files_unchanged(games, invalid):
    """Finish strict JSON serialization before making any storage changes.

    Args:
        games: Isolated approved-game directory.
        invalid: A value that strict JSON cannot represent.
    """
    # Attempt an extension with a value that cannot be safely written as JSON.
    output.write_capture(_game())
    before = {path: path.read_bytes() for path in games.iterdir()}
    document = _game((18,))
    document["boundaries"][1]["invalid"] = invalid
    with pytest.raises((ValueError, TypeError)):
        output.write_capture(document)
    assert {path: path.read_bytes() for path in games.iterdir()} == before


def test_failed_destination_creation_preserves_the_shorter_prefix(games):
    """Keep the old approval when exclusive creation of its extension fails.

    Args:
        games: Isolated approved-game directory.
    """
    # An unrelated document occupying the canonical filename cannot be replaced.
    output.write_capture(_game())
    path = games / "0-5.json"
    before = path.read_bytes()
    destination = games / "0-5-18.json"
    occupied = json.dumps(_game(seed=1))
    destination.write_text(occupied)
    with pytest.raises(FileExistsError):
        output.write_capture(_game((18,)))
    assert path.read_bytes() == before
    assert destination.read_text() == occupied


def test_failed_write_preserves_the_shorter_prefix(games, monkeypatch):
    """Retain prior approval until the new document has been completely written.

    Args:
        games: Isolated approved-game directory.
        monkeypatch: Interrupt the exclusive write before it can complete.
    """
    # Save a valid prefix, then fail only the writer used for its extension.
    output.write_capture(_game())
    path = games / "0-5.json"
    before = path.read_bytes()
    original_open = Path.open

    @contextmanager
    def fail_write(path, mode="r", **kwargs):
        """Fail when closing an exclusive write while preserving normal reads.

        Args:
            path: Path being opened by the output layer.
            mode: Requested file access mode.
            **kwargs: Remaining arguments forwarded for ordinary reads.

        Yields:
            The real file stream for the requested read or write.

        Raises:
            OSError: An exclusive write cannot be closed successfully.
        """
        # Let bytes reach disk before simulating a failure while closing the file.
        with original_open(path, mode, **kwargs) as stream:
            yield stream
            if mode == "x":
                raise OSError("simulated write failure")

    monkeypatch.setattr(Path, "open", fail_write)
    with pytest.raises(OSError, match="simulated write failure"):
        output.write_capture(_game((18,)))
    assert path.read_bytes() == before
    assert list(games.iterdir()) == [path]
