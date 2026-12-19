"""Build a Pallas-only scorecard from the checked GH200 trial files."""

import csv
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
TRIALS = ROOT / "portable"
WIDTH = 1024
DESIGN_MS = 0.2


def _rows(path):
    """Return all recorded rows from one benchmark CSV."""
    # The files retain their original headers for later independent analysis.
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _milliseconds(row):
    """Check all three complete pairs and return their mean added time."""
    # The original files round seconds to nanoseconds. Keep negative samples.
    samples = []
    for trial in range(1, 4):
        prefix = f"trial{trial}_"
        actual = float(row[prefix + "hsm_s"]) - float(row[prefix + "plain_s"])
        delta = float(row[prefix + "increment_s"])
        if abs(actual - delta) > 2e-9:
            raise ValueError(f"Turn {row['turn']} disagrees with pair {trial}")
        samples.append(delta)
    if abs(fmean(samples) - float(row["increment_s"])) > 2e-9:
        raise ValueError(f"Turn {row['turn']} does not reproduce the mean")
    return 1000 * float(row["increment_s"])


def _check_completion(record, certificate, rows):
    """Check each recorded active count against independent terminal actions."""
    # Each entry counts games ending on that turn. A terminal action counts
    # toward the current turn, then its lane freezes for every remaining call.
    name = record["name"]
    for key in ("job", "name", "manifest_sha256"):
        if record[key] != certificate[key]:
            raise ValueError(f"{name} has completion data for a different build")
    # Two additional recordings come from the full plain and tracked profiles.
    if int(certificate["replays"]) not in (9, 11):
        raise ValueError(f"{name} has incomplete replay evidence")
    remaining = WIDTH
    endings = map(int, certificate["finished_by_turn"].split())
    for row, ended in zip(rows, endings, strict=True):
        if remaining <= 0 or int(row["active"]) != remaining or not 0 <= ended <= remaining:
            raise ValueError(f"{name} has an invalid game count at turn {row['turn']}")
        remaining -= ended
    if remaining or sum(int(row["active"]) for row in rows) != int(record["live_moves"]):
        raise ValueError(f"{name} does not cover all 1,024 complete games")


def _design_budget(name, full, counts):
    """Estimate the work affordable in 200 µs at the all-active cost mix."""
    # Only the mapped compiler bodies expose operations. Unknown kernels
    # still consume time, so these are proportional estimates, not limits.
    work = _rows(TRIALS / f"{name}-work.csv")
    active = [r for r in work if int(r["live"]) == WIDTH]
    if len(active) != len(full) or fmean(full) <= 0:
        raise ValueError(f"{name} lacks a positive full-width work sample")
    for i, row in enumerate(active):
        if int(row["turn"]) != i + 1 or int(row["extra_events"]) != counts[i]:
            raise ValueError(f"{name} has inconsistent work on turn {i + 1}")
    scale = DESIGN_MS / fmean(full)
    return dict(
        full_under_200us=sum(t < DESIGN_MS for t in full),
        remaining_full_us=round(1000 * max(0, fmean(full) - DESIGN_MS), 3),
        full_speedup_needed=round(1 / scale, 4),
        full_events_at_200us=round(scale * fmean(counts[:len(full)]), 2),
        full_mapped_ops_at_200us=round(scale * fmean(int(r["extra_array_ops"]) for r in active), 2),
        full_mapped_elements_at_200us=round(
            scale * fmean(int(r["extra_result_elements"]) for r in active)
        ),
    )


def _measure(record, certificate):
    """Check the paired trace and calculate full-width wall and event budgets."""
    # Match every timing row to its own profiling replay, including padding.
    name = record["name"]
    rows = _rows(TRIALS / f"{name}.csv")
    events = _rows(TRIALS / f"{name}-events.csv")
    _check_completion(record, certificate, rows)
    times = []
    counts = []
    full = []
    for i, (sample, trace) in enumerate(zip(rows, events, strict=True), 1):
        if int(sample["turn"]) != i or int(trace["turn"]) != i:
            raise ValueError(f"{name} is missing turn {i}")
        if sample["active"] != trace["active"]:
            raise ValueError(f"{name} activity differs on turn {i}")
        times.append(_milliseconds(sample))
        counts.append(int(trace["extra_events"]))
        if int(sample["active"]) == WIDTH:
            full.append(times[-1])
    if len(full) != int(record["full_turns"]) or len(rows) != int(record["turns"]):
        raise ValueError(f"{name} has incomplete turn coverage")
    if abs(fmean(full) - float(record["full_ms"])) > 2e-6:
        raise ValueError(f"{name} full-width mean differs")
    if abs(fmean(times) - float(record["mean_ms"])) > 2e-6:
        raise ValueError(f"{name} scheduled mean differs")
    peak = times.index(max(times))
    budgets = [count / t for count, t in zip(counts, times, strict=True) if t > 0]
    return dict(
        **_design_budget(name, full, counts),
        finished_games=WIDTH,
        full_under_1ms=sum(t < 1 for t in full),
        turns_under_1ms=sum(t < 1 for t in times),
        full_peak_ms=round(max(full), 6),
        remaining_full_ms=round(max(0, fmean(full) - 1), 6),
        mean_event_budget=round(fmean(counts) / fmean(times), 2),
        peak_turn_event_budget=round(counts[peak] / times[peak], 2),
        min_event_budget=round(min(budgets), 2),
    )


def main():
    """Rank checked Pallas results by fully active timing and retain failures."""
    # A failed allocation cannot improve a time. Keep its ID and source digest.
    completed = {r["name"]: r for r in _rows(ROOT / "pallas-completion.csv")}
    measurements = []
    for row in _rows(TRIALS / "summary.csv"):
        if row["backend"] != "Pallas":
            continue
        if row["status"] == "matched":
            row.update(_measure(row, completed[row["name"]]))
        measurements.append(row)
    measurements.sort(key=lambda row: (
        row["status"] != "matched", float(row["full_ms"] or "inf"), row["job"]
    ))
    with (ROOT / "pallas.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=measurements[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(measurements)


if __name__ == "__main__":
    main()
