"""Keep the complete agreed six-game terminal transcript stable."""

from copy import deepcopy
import io
import json

from rl.hgroup_verifier.command import run_suite
from tests.src.rl.hgroup_verifier import approved_verifier_test_support as cases

FILENAMES = (
    "0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-13-0-20-7-2-32-1-47-4-4-5-1-4-0-6-4-4-5-19-4-36-32-7-26-0-0-7.json",
    "0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-13-0-29.json",
    "0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-17.json",
    "0-5-28-7-9-4-34-39.json",
    "0-5-28-7-9-4-34-46.json",
    "1-5-28-4.json",
)

EXPECTED_SIX_GAME_REPORT = """────────────────────────────────────────────────────────────────────────────────
FAIL · seed 0 · 5 players · 9 differences
0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-13-0-20-7-2-32-1-47-4-4-5-1-4-0-6-4-4-5-19-4-36-32-7-26-0-0-7.json

────────────────────────────────────────
Turn 40 (boundary 39), Emily’s turn

uv run hanabi-live --hsm-profiler --unified --num-players 5 --seed 0 --preset-actions '28,7,9,4,14,46,4,12,5,26,16,5,0,7,4,23,31,6,2,7,29,7,5,2,13,0,20,7,2,32,1,47,4,4,5,1,4,0,6'

Card Beliefs

Alice card 0 (G5)
Good Touch: {Y5,G5} → {G5}
Play meaning: {Y5,G5} → {G5}
Ready to play: {Y5,G5} → {G5}

Actions

Clue 5 to Alice
  Meaning: Play identities {Y5,G5} → {G5}

────────────────────────────────────────
Turn 41 (boundary 40), Alice’s turn

uv run hanabi-live --hsm-profiler --unified --num-players 5 --seed 0 --preset-actions '28,7,9,4,14,46,4,12,5,26,16,5,0,7,4,23,31,6,2,7,29,7,5,2,13,0,20,7,2,32,1,47,4,4,5,1,4,0,6,4'

Card Beliefs

Alice card 0 (G5)
Good Touch: {Y5,G5} → {G5}
Play meaning: {Y5,G5} → {G5}
Ready to play: {Y5,G5} → {G5}

Actions

Clue 5 to Bob
  Meaning: Play identities {G5,W5} → {W5}

Clue Yellow to Cathy
  Bad Touch:
    Side: Card 1 (Y1) yes → no

────────────────────────────────────────────────────────────────────────────────
PASS · seed 0 · 5 players · 0 differences
0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-13-0-29.json

────────────────────────────────────────────────────────────────────────────────
PASS · seed 0 · 5 players · 0 differences
0-5-28-7-9-4-14-46-4-12-5-26-16-5-0-7-4-23-31-6-2-7-29-7-5-2-17.json

────────────────────────────────────────────────────────────────────────────────
PASS · seed 0 · 5 players · 0 differences
0-5-28-7-9-4-34-39.json

────────────────────────────────────────────────────────────────────────────────
PASS · seed 0 · 5 players · 0 differences
0-5-28-7-9-4-34-46.json

────────────────────────────────────────────────────────────────────────────────
PASS · seed 1 · 5 players · 0 differences
1-5-28-4.json

FAIL  5 games passed · 1 failed · 9 differences · 0 replay errors
"""


def transcript_boundary(number, num_players=5):
    """Supply independent current evidence for the six transcript trajectories.

    Args:
        number: Completed actions locating the boundary.
        num_players: Player count supplied through the ordinary replay adapter.

    Returns:
        A deterministic snapshot containing the two differing decision boundaries.
    """
    # The current authority knows its own facts and receives no approved document.
    actions = [
        {"action_id": action, "follows": action == 6, "violations": action == 5}
        for action in range(48)
    ]
    if number in (39, 40):
        actions[32]["meaning_identities"] = {
            "immediate_play": ["G5"] if number == 39 else ["W5"]
        }
    if number == 40:
        actions[14]["side_bad_touch_cards"] = []
    return {
        "observer_seat": number % num_players,
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {
                        "card_id": 34,
                        "hand_slot": 0,
                        "physical_identity": "G5",
                        "meanings": {"good_touch": ["G5"], "play": ["G5"]},
                        "ready": {"play": ["G5"]},
                    }
                ],
            },
            {
                "seat": 2,
                "cards": [
                    {
                        "card_id": 35,
                        "hand_slot": 1,
                        "physical_identity": "Y1",
                    }
                ],
            },
        ],
        "actions": actions,
    }


def reviewed_transcript_game(filename):
    """Build literal reviewed evidence for one filename in the requested transcript.

    Args:
        filename: Canonical seed, player count, and action-prefix filename.

    Returns:
        Temporary expectations with exactly the nine requested differences.
    """
    # All short games agree; only the long game contains the reviewed older beliefs.
    seed, players, *actions = map(int, filename.removesuffix(".json").split("-"))
    boundaries = [
        transcript_boundary(turn, players) for turn in range(len(actions) + 1)
    ]
    if len(actions) > 40:
        for turn in (39, 40):
            card = boundaries[turn]["hands"][0]["cards"][0]
            card["meanings"] = {"good_touch": ["Y5", "G5"], "play": ["Y5", "G5"]}
            card["ready"] = {"play": ["Y5", "G5"]}
        boundaries[39]["actions"][32]["meaning_identities"] = {
            "immediate_play": ["Y5", "G5"]
        }
        boundaries[40]["actions"][32]["meaning_identities"] = {
            "immediate_play": ["G5", "W5"]
        }
        boundaries[40]["actions"][14]["side_bad_touch_cards"] = [
            {"card_id": 35, "seat": 2, "hand_slot": 1}
        ]
    return {
        **cases.game_identity(cases.FakeRuntime(players, seed)),
        "actions": actions,
        "boundaries": boundaries,
    }


def test_suite_prints_the_agreed_six_game_report(tmp_path, monkeypatch):
    """Print every line of the requested report without changing its input evidence.

    Args:
        tmp_path: Isolated virtual game directory.
        monkeypatch: Scoped filesystem and replay dependency substitutions.
    """
    # Existing test boundaries replace only filesystem storage and semantic replay.
    cases.install_memory_game_files(monkeypatch, tmp_path)
    cases.install_fake_replay(monkeypatch)
    monkeypatch.setattr(cases, "boundary", transcript_boundary)
    documents = {name: reviewed_transcript_game(name) for name in FILENAMES}
    original = deepcopy(documents)
    for name, document in documents.items():
        (tmp_path / name).write_text(json.dumps(document))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    output = io.StringIO()
    exit_code = run_suite(tmp_path, stream=output)

    # The expected text is copied literally from the agreed example, including spacing.
    assert exit_code == 1
    assert output.getvalue() == EXPECTED_SIX_GAME_REPORT
    assert output.getvalue().count(" → ") == 9
    assert documents == original
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
