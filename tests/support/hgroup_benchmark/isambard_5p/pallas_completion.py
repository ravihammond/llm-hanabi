"""Audit terminal actions for every game in a Pallas comparison."""

import csv
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
WIDTH = 1024
REPLAYS = ("reference", *(f"{pair}-{mode}" for pair in ("warm", "trained", "reverse", "repeat")
                          for mode in ("plain", "hsm")))
PROFILES = ("profile-plain", "profile-hsm")


def _recordings(folder):
    """Require both raw profile histories when the frozen runner records them."""
    # Older profiles logged every GPU turn but saved no individual lane masks.
    # Check the submitted source so missing records cannot downgrade a new job.
    runner = (folder / "measure.py").read_text()
    if "profile-{label}.npz" in runner:
        return REPLAYS + PROFILES
    return REPLAYS


def terminals(active, done):
    """Return each game's final turn after checking its entire active history.

    Args:
        active: Games live before each synchronized step.
        done: Environment terminal flags returned by each step.

    Returns:
        One-based turn of the unique live terminal action in each lane.
    """
    # A frozen lane can retain a terminal flag. Count only the action that
    # actually ended its game and check that the lane stayed frozen thereafter.
    if active.shape != done.shape or active.ndim != 2 or active.shape[1] != WIDTH:
        raise ValueError("Expected one active and terminal flag per turn and game")
    if not len(active) or not active[0].all() or not active[-1].any():
        raise ValueError("Expected all games at the start and live play on the final turn")
    ended = active & done
    if not np.all(ended.sum(axis=0) == 1):
        raise ValueError("Each of the 1,024 games must end exactly once")
    if not np.array_equal(active[1:], (active & ~done)[:-1]):
        raise ValueError("A game disappeared before ending or resumed after finishing")
    return ended.argmax(axis=0) + 1


def audit(folder):
    """Compare the independent replay with every rehearsal and measured pair."""
    # Reconstruct the schedule from raw game outcomes independently of elapsed time.
    expected = None
    for replay in _recordings(folder):
        with np.load(folder / f"{replay}.npz") as data:
            turns = terminals(data["active"], data["done"])
        if expected is None:
            expected = turns
        elif not np.array_equal(turns, expected):
            raise ValueError(f"{folder.name} has different final actions in {replay}")
    for mode in ("plain", "hsm"):
        with (folder / f"events-{mode}.csv").open() as stream:
            profile = [int(row["turn"]) for row in csv.DictReader(stream)]
        if profile != list(range(1, int(expected.max()) + 1)):
            raise ValueError(f"{folder.name} has an incomplete {mode} profile")
    return expected


def export(runs):
    """Record the number of games ending on each turn from the raw replays."""
    # Include the source digest so a different build cannot inherit a result.
    rows = []
    with (ROOT / "portable/summary.csv").open() as stream:
        for trial in csv.DictReader(stream):
            if trial["backend"] != "Pallas" or trial["status"] != "matched":
                continue
            folder = runs / trial["name"]
            final = audit(folder)
            if int(final.sum()) != int(trial["live_moves"]) or final.max() != int(trial["turns"]):
                raise ValueError(f"{folder.name} has incomplete timing coverage")
            counts = " ".join(map(str, np.bincount(final)[1:]))
            rows.append((trial["job"], folder.name, trial["manifest_sha256"], len(_recordings(folder)), counts))
    with (ROOT / "pallas-completion.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("job", "name", "manifest_sha256", "replays", "finished_by_turn"))
        writer.writerows(rows)
    print(f"Checked {len(rows)} jobs, {sum(row[3] for row in rows)} replays of {WIDTH} complete games")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
