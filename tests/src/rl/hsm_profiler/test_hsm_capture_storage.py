"""Protect reviewed game prefixes when the CLI saves directly to approved storage."""

import copy
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from rl.hsm_profiler import output
from rl.hsm_profiler.configuration import parse_args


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


def _save(document):
    """Resolve and write one document through the public storage interfaces.

    Args:
        document: Freshly generated game document to save.

    Returns:
        The capture writer's successful exit status.
    """
    # Give storage the same coordinates as the command before supplying results.
    arguments = [
        "--capture-game",
        "--seed",
        str(document["game_seed"]),
        "--num-players",
        str(document["num_players"]),
        "--preset-actions",
        ",".join(map(str, document["actions"])),
    ]
    target = output.resolve_capture_target(parse_args(arguments))
    return output.write_capture(document, target)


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
    assert _save(document) == 0
    path = games / "0-5.json"
    assert list(games.iterdir()) == [path]
    assert path.read_text() == json.dumps(document, indent=2, allow_nan=False) + "\n"


@pytest.mark.parametrize("actions", [(), (18,)])
def test_existing_longer_prefix_rejects_a_shorter_request(games, actions):
    """Reject a covered trajectory without rewriting its reviewed values.

    Args:
        games: Isolated approved-game directory.
        actions: A strictly shorter requested prefix.
    """
    # Save the longer game and an exact match whose filename sorts before it.
    _save(_game((18, 18)))
    (games / "0-0-exact.json").write_text(json.dumps(_game(actions)))
    before = {path: path.read_bytes() for path in games.iterdir()}

    # A covering game wins even when discovery encounters an exact match first.
    with pytest.raises(ValueError, match="0-5-18-18.json.*already contains"):
        _save(_game(actions))
    assert {path: path.read_bytes() for path in games.iterdir()} == before


def test_extension_preserves_boundaries_and_retires_the_shorter_file(games):
    """Replace the longest exact prefix only after saving its complete extension.

    Args:
        games: Isolated approved-game directory.
    """
    # A stale shorter ancestor must not displace the longest matching approval.
    original = _game((18,))
    _save(original)
    ancestor = games / "0-5.json"
    ancestor.write_text(json.dumps(_game()))
    extended = _game((18, 18, 7))
    assert _save(extended) == 0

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
    _save(other)
    before = {path: path.read_bytes() for path in games.iterdir()}
    _save(_game((18, 18)))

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
def test_extension_replaces_changed_values_types_and_fields(games, field, replacement):
    """Save the complete fresh extension after its replacement was selected.

    Args:
        games: Isolated approved-game directory.
        field: Document field to change in the fresh capture.
        replacement: A newly accepted value, including type or structure changes.
    """
    # Keep a reviewed opening on disk before accepting changed calculation results.
    _save(_game())
    path = games / "0-5.json"
    document = _game((18,))
    document[field] = copy.deepcopy(replacement)
    assert _save(document) == 0

    # The earlier file is retired only after every fresh value has been saved.
    destination = games / "0-5-18.json"
    assert json.loads(destination.read_text()) == document
    assert not path.exists()
    assert list(games.iterdir()) == [destination]


def test_extension_ignores_json_object_key_order(games):
    """Compare facts independently of an existing file's JSON formatting.

    Args:
        games: Isolated approved-game directory.
    """
    # Existing approvals can have different object key order and indentation.
    _save(_game())
    path = games / "0-5.json"
    path.write_text(json.dumps(_game(), sort_keys=True))
    assert _save(_game((18,))) == 0
    assert not path.exists()
    assert json.loads((games / "0-5-18.json").read_text()) == _game((18,))


@pytest.mark.parametrize("invalid", [float("nan"), object()])
@pytest.mark.parametrize("actions", [(), (18,)])
def test_serialization_failure_leaves_approved_files_unchanged(games, invalid, actions):
    """Finish strict JSON serialization before making any storage changes.

    Args:
        games: Isolated approved-game directory.
        invalid: A value that strict JSON cannot represent.
        actions: Exact replacement or extension of the existing game.
    """
    # Attempt a replacement with a value that cannot be safely written as JSON.
    _save(_game())
    before = {path: path.read_bytes() for path in games.iterdir()}
    document = _game(actions)
    document["boundaries"][0]["invalid"] = invalid
    with pytest.raises((ValueError, TypeError)):
        _save(document)
    assert {path: path.read_bytes() for path in games.iterdir()} == before


@pytest.mark.parametrize("stage", ["write", "close", "replace"])
def test_failed_replacement_preserves_the_existing_file(games, monkeypatch, stage):
    """Keep the approved document intact if any replacement operation fails.

    Args:
        games: Isolated approved-game directory.
        monkeypatch: Interrupt a filesystem operation during replacement.
        stage: The temporary write, close, or final replacement to fail.
    """
    # Start from a saved approval whose exact bytes must survive the failure.
    _save(_game())
    path = games / "0-5.json"
    before = path.read_bytes()
    original_temporary = output.tempfile.NamedTemporaryFile

    def fail_operation(*args, **kwargs):
        """Interrupt the selected filesystem operation.

        Args:
            *args: Positional arguments of the intercepted operation.
            **kwargs: Keyword arguments of the intercepted operation.

        Raises:
            OSError: The selected filesystem operation fails.
        """
        # Stop before the operation can replace the approved file.
        raise OSError(f"simulated {stage} failure")

    @contextmanager
    def failing_temporary(**kwargs):
        """Create a real temporary file and interrupt its selected operation.

        Args:
            **kwargs: Arguments forwarded to the real temporary file factory.

        Yields:
            A real temporary stream with the selected failure attached.
        """
        # Leave a real partial file so cleanup is checked as well as preservation.
        with original_temporary(**kwargs) as stream:
            if stage == "write":
                monkeypatch.setattr(stream, "write", fail_operation)
            yield stream
            if stage == "close":
                fail_operation()

    monkeypatch.setattr(output.tempfile, "NamedTemporaryFile", failing_temporary)
    if stage == "replace":
        monkeypatch.setattr(Path, "replace", fail_operation)
    document = _game()
    document["boundaries"][0]["follow"] = False
    with pytest.raises(OSError, match=f"simulated {stage} failure"):
        _save(document)

    # A failed operation must leave neither changed bytes nor temporary files.
    assert path.read_bytes() == before
    assert list(games.iterdir()) == [path]


def test_failed_destination_creation_preserves_the_shorter_prefix(games):
    """Keep the old approval when exclusive creation of its extension fails.

    Args:
        games: Isolated approved-game directory.
    """
    # An unrelated document occupying the canonical filename cannot be replaced.
    _save(_game())
    path = games / "0-5.json"
    before = path.read_bytes()
    target = output.resolve_capture_target(
        parse_args(["--capture-game", "--preset-actions", "18"])
    )
    destination = games / "0-5-18.json"
    occupied = json.dumps(_game(seed=1))
    destination.write_text(occupied)
    with pytest.raises(FileExistsError):
        output.write_capture(_game((18,)), target)
    assert path.read_bytes() == before
    assert destination.read_text() == occupied


@pytest.mark.parametrize("destination_kind", ["directory", "unrelated_game"])
def test_invalid_destination_is_rejected_before_capture(games, destination_kind):
    """Reject unusable destinations while resolving the requested capture.

    Args:
        games: Isolated approved-game directory.
        destination_kind: An export directory or occupied canonical game name.
    """
    # Establish an unusable destination before any fresh result is calculated.
    games.mkdir(parents=True)
    arguments = ["--capture-game", "--preset-actions", "18"]
    if destination_kind == "directory":
        destination = games.parent.parent / "export"
        destination.mkdir()
        arguments.extend(["--json-output", str(destination)])
    else:
        destination = games / "0-5-18.json"
        destination.write_text(json.dumps(_game(seed=1)))

    # Preflight must fail without requiring a freshly generated document.
    before = {path: path.read_bytes() for path in games.glob("*.json")}
    with pytest.raises(OSError, match=str(destination)):
        output.resolve_capture_target(parse_args(arguments))
    assert {path: path.read_bytes() for path in games.glob("*.json")} == before


def test_failed_write_preserves_the_shorter_prefix(games, monkeypatch):
    """Retain prior approval until the new document has been completely written.

    Args:
        games: Isolated approved-game directory.
        monkeypatch: Interrupt the exclusive write before it can complete.
    """
    # Save a valid prefix, then fail only the writer used for its extension.
    _save(_game())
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
        _save(_game((18,)))
    assert path.read_bytes() == before
    assert list(games.iterdir()) == [path]
