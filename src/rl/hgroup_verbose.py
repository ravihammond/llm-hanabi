"""Present source-linked assertions and relevant profiler context for verification."""

import inspect
import json
from pathlib import Path

from rl.hgroup_comparison import MISSING, is_scalar_list
from rl import hgroup_report as report


def heading(title: str, stream) -> None:
    """Separate diagnostic sections without deeply nesting their evidence.

    Args:
        title: Heading identifying the following evidence.
        stream: Destination receiving the formatted report.
    """

    # Start a new section with the same separator used by compact reports.
    print(f"\n{title}\n{report.SEPARATOR}", file=stream)


def field_title(path: str) -> str:
    """Supplement exact paths with established explanation headings.

    Args:
        path: Exact diagnostic field path.

    Returns:
        Human-readable heading supplementing the unchanged field path.
    """

    # Prefer established meaning labels, then fall back to the literal field name.
    labels = {
        "grounded": "Beliefs / Grounded",
        "meaning_identities": "Meaning identities",
        "rules.save_principle.follows": "Checks / Save Principle",
        "rules.good_touch.follows": "Checks / Good Touch",
        "save_principle": "Save Principle evidence",
        "play_meaning": "Meaning / Play",
        "five_save_meaning": "Meaning / 5 Save",
        "two_save_meaning": "Meaning / 2 Save",
        "critical_save_meaning": "Meaning / Critical Save",
        "direct_route": "Play via / Direct",
        "prompt_route": "Play via / Prompt",
        "finesse_route": "Play via / Finesse",
        "focus_good_touch": "Checks / Good Touch Focus",
        "minimum_value": "Checks / Minimum Value",
    }
    for section, title in (("meanings", "Meaning"), ("ready", "Ready")):
        if f".{section}." in path:
            from rl.conventions.h_group.profiler.snapshot import (
                MEANINGS,
                NOTE_LABELS,
            )

            name = path.split(f".{section}.", 1)[1]
            label = dict(zip(MEANINGS, NOTE_LABELS[1:])).get(
                name, name.replace("_", " ").title()
            )
            return f"{title} / {label}"
    for suffix, label in labels.items():
        if path.endswith("." + suffix) or path == suffix:
            return label
    return path.rsplit(".", 1)[-1].replace("_", " ").capitalize()


def value_type(value: object) -> str:
    """Name JSON types while retaining the comparator's integer/float distinction.

    Args:
        value: Literal value, including the explicit missing-value sentinel.

    Returns:
        Exact displayed JSON type or the explicit absent label.
    """

    # Keep absence and exact Python scalar types distinct in the displayed evidence.
    if value is MISSING:
        return "absent"
    return {
        bool: "boolean",
        str: "string",
        list: "array",
        dict: "object",
        int: "number (integer)",
        float: "number (real)",
        type(None): "null",
    }[type(value)]


def literal_value(label: str, value: object, stream) -> None:
    """Show complete literal values, with readable JSON structure for containers.

    Args:
        label: Label identifying the displayed side or value.
        value: Literal value, including the explicit missing-value sentinel.
        stream: Destination receiving the formatted report.
    """

    # Print containers in full before using the scalar formatter for other values.
    if isinstance(value, (list, dict)):
        print(f"{label}: {value_type(value)}", file=stream)
        print(json.dumps(value, ensure_ascii=False, indent=2), file=stream)
    else:
        print(f"{label}: {report.literal(value)}  ({value_type(value)})", file=stream)


def assertion(result, diagnostic, index: int, count: int, stream) -> None:
    """Render one exact comparison with its literal approved source evidence.

    Args:
        result: Verification result containing recorded and current replay evidence.
        diagnostic: One exact difference with its replay coordinates.
        index: One-based position within this group of differences.
        count: Number of differences in this group.
        stream: Destination receiving the formatted report.
    """

    # Locate the approved source before showing both complete typed values.
    mismatch = diagnostic.mismatch
    category = report.color(
        mismatch.category, report.CATEGORY_COLORS[mismatch.category], stream
    )
    heading(f"[{index}/{count}] {category} · {field_title(mismatch.path)}", stream)
    if diagnostic.selected_action is not None:
        print(
            "Comparison: Selected-step result against approved catalogue", file=stream
        )
        print(f"Selected action ID: {diagnostic.selected_action}", file=stream)
        players = result.game["num_players"]
        seat = diagnostic.observer
        name = report.player_names(players)[seat]
        action = report.action_label(diagnostic.selected_action, seat, players)
        print(f"Selected action: {name} — {action}", file=stream)
    print(f"Path:     {mismatch.path}\nPointer:  {mismatch.pointer}", file=stream)
    source = result.source
    if source is not None:
        coordinates = source.nearest(mismatch.coordinates)
        exact = coordinates == mismatch.coordinates and mismatch.expected is not MISSING
        if exact:
            print(f"Source:   {source.location(coordinates)}\n", file=stream)
            print(source.excerpt(coordinates), file=stream)
        else:
            print(f"Approved parent:\n{source.location(coordinates)}", file=stream)
            pointer = "".join(
                "/" + str(part).replace("~", "~0").replace("/", "~1")
                for part in coordinates
            )
            print("Parent pointer: " + (pointer or '"" (document root)'), file=stream)
            parent_type = value_type(report.lookup(result.game, coordinates))
            print(
                f"The field is absent. This location identifies its containing {parent_type}.",
                file=stream,
            )
    print(file=stream)
    literal_value("Expected", mismatch.expected, stream)
    literal_value("Received", mismatch.actual, stream)
    differing_positions(mismatch.expected, mismatch.actual, stream)


def differing_positions(expected, actual, stream) -> None:
    """Explain ordered scalar-list differences without changing list comparison.

    Args:
        expected: Unmodified approved value.
        actual: Unmodified current value.
        stream: Destination receiving the formatted report.
    """

    # Compare every recorded position, including entries missing from either side.
    if not (is_scalar_list(expected) and is_scalar_list(actual)):
        return
    print("Differing positions (zero-based):", file=stream)
    for index in range(max(len(expected), len(actual))):
        left = expected[index] if index < len(expected) else MISSING
        right = actual[index] if index < len(actual) else MISSING
        if type(left) is not type(right) or left != right:
            print(
                f"[{index}] {report.literal(left)} → {report.literal(right)}",
                file=stream,
            )


def belief_context(result, diagnostics, stream) -> None:
    """Name affected hands and stable cards from each side's observer perspective.

    Args:
        result: Verification result containing recorded and current replay evidence.
        diagnostics: Ordered differences for this boundary or action group.
        stream: Destination receiving the formatted report.
    """

    # Describe each affected card once for each available observer perspective.
    names = report.player_names(result.game["num_players"])
    seen = set()
    for diagnostic in diagnostics:
        parts = diagnostic.mismatch.coordinates
        if len(parts) < 6 or parts[2] != "hands" or parts[4] != "cards":
            continue
        coordinates = parts[:6]
        if coordinates in seen:
            continue
        seen.add(coordinates)
        for side, snapshot in (
            ("Approved", report.lookup(result.game, parts[:2])),
            ("Current", diagnostic.context),
        ):
            hand = report.lookup(snapshot, parts[2:4])
            card = report.lookup(snapshot, parts[2:6])
            if not isinstance(hand, dict) or not isinstance(card, dict):
                print(f"{side} card: {report.literal(card)}", file=stream)
                continue
            seat = hand.get("seat")
            name = (
                names[seat]
                if type(seat) is int and 0 <= seat < len(names)
                else "Unknown owner"
            )
            heading(f"Beliefs — {name}'s hand — {side}", stream)
            print(
                f"Perspective: {player_label(result, snapshot.get('observer_seat'), approved=side == 'Approved')}",
                file=stream,
            )
            print(card_label(snapshot, {**card, "seat": seat}, names), file=stream)


def code_references(stream) -> None:
    """Link relevant snapshot and display entry points without asserting a cause.

    Args:
        stream: Destination receiving the formatted report.
    """

    # Resolve actual producer locations so links follow the implementation.
    from rl.conventions.h_group.profiler.action_report import action_rows
    from rl.conventions.h_group.profiler.snapshot import project_snapshot

    heading("Investigation starting points (cause undetermined)", stream)
    for label, producer in (
        ("Snapshot serializer", project_snapshot),
        ("Profiler explanations", action_rows),
    ):
        path = Path(inspect.getsourcefile(producer))
        try:
            path = path.relative_to(Path.cwd())
        except ValueError:
            pass
        line = inspect.getsourcelines(producer)[1]
        print(f"{label}: {path}:{line}", file=stream)


def player_label(result, seat: int, *, approved=False) -> str:
    """Retain the distinction between a starting-order seat and roster Player.

    Args:
        result: Verification result containing recorded and current replay evidence.
        seat: Starting-order seat whose identity is displayed.
        approved: Whether to use the approved roster instead of the current roster.

    Returns:
        Display name, starting-order seat, and roster identity, or an unavailable label.
    """

    # Resolve the roster identity only after checking the starting-order seat.
    names = report.player_names(result.game["num_players"])
    if type(seat) is not int or not 0 <= seat < len(names):
        return "<unavailable>"
    roster = report.lookup(
        result.game if approved else result.actual_header, ("seat_order", seat)
    )
    return f"{names[seat]} — seat {seat} — Player {report.literal(roster)}"


def card_label(snapshot, reference, names) -> str:
    """Resolve a physical overlay without confusing stable IDs and current slots.

    Args:
        snapshot: Recorded boundary facts used for this side of the comparison.
        reference: Card reference containing its seat, hand slot, and stable ID.
        names: Display names indexed by starting-order seat.

    Returns:
        Physical card label with owner, hand slot, and stable ID.
    """

    # Match both the slot and stable ID before displaying a physical identity.
    seat, slot = reference.get("seat"), reference.get("hand_slot")
    identity = "unavailable"
    for hand in snapshot.get("hands", []):
        if hand.get("seat") == seat:
            for card in hand.get("cards", []):
                if card.get("hand_slot") == slot and card.get(
                    "card_id"
                ) == reference.get("card_id"):
                    identity = card.get("physical_identity", "unavailable")
    name = (
        names[seat] if type(seat) is int and 0 <= seat < len(names) else "Unknown owner"
    )
    return (
        f"{name} — Card {slot} ({identity}) · seat {seat} · "
        f"stable card ID {reference.get('card_id', '<absent>')}"
    )


def history(result, boundary: int, stream) -> None:
    """List only completed actions, using their real pre-action hand positions.

    Args:
        result: Verification result containing recorded and current replay evidence.
        boundary: Number of completed actions before this boundary.
        stream: Destination receiving the formatted report.
    """

    # Limit the history to completed actions and recover card names from their prior hands.
    heading("Played actions", stream)
    if boundary not in result.current_boundaries and boundary != result.completed:
        print("Unavailable at this unproduced boundary.", file=stream)
        return
    names = report.player_names(result.game["num_players"])
    prefix = result.game["actions"][:boundary]
    if not prefix:
        print("None — before the first action", file=stream)
    for turn, action_id in enumerate(prefix):
        seat = turn % len(names)
        text = f"{turn + 1}  {names[seat]}  " + report.action_label(
            action_id, seat, len(names)
        )
        snapshot = result.current_boundaries.get(turn, {})
        hand_size = 5 if len(names) <= 3 else 4
        if 0 <= action_id < 2 * hand_size:
            for hand in snapshot.get("hands", []):
                if hand.get("seat") == seat:
                    for card in hand.get("cards", []):
                        if card.get("hand_slot") == action_id % hand_size:
                            text += f" · {card['physical_identity']}"
        print(text, file=stream)


def reproduction(result, boundary: int, stream) -> None:
    """Reproduce exactly N completed actions, without appending an inspected candidate.

    Args:
        result: Verification result containing recorded and current replay evidence.
        boundary: Number of completed actions before this boundary.
        stream: Destination receiving the formatted report.
    """

    # Use only the recorded prefix before the inspected boundary in reproduction commands.
    players, seed = result.game["num_players"], result.game["game_seed"]
    prefix = ",".join(map(str, result.game["actions"][:boundary])) or "''"
    if boundary > len(result.game["actions"]):
        print(
            "Reproduction unavailable: boundary exceeds the recorded prefix.",
            file=stream,
        )
        return
    heading("Reproduce — Profiler", stream)
    print(
        f"uv run hsm-profiler --inspect-boundary --num-players {players} \\\n  --seed {seed} --turn {boundary} --preset-actions {prefix}",
        file=stream,
    )
    heading("Reproduce — Hanabi Live", stream)
    print(
        f"uv run hanabi-live --unified --num-players {players} \\\n  --seed {seed} --preset-actions {prefix}",
        file=stream,
    )


def action_context(result, snapshot, action, label: str, stream) -> None:
    """Adapt one side's recorded evidence through the profiler's own action renderer.

    Args:
        result: Verification result containing recorded and current replay evidence.
        snapshot: Recorded boundary facts used for this side of the comparison.
        action: Recorded action value, or the missing-value sentinel.
        label: Label identifying the displayed side or value.
        stream: Destination receiving the formatted report.
    """

    # Reuse the profiler renderer for recorded facts and report unavailable fields explicitly.
    from rl.conventions.h_group.game_topology import Topology
    from rl.conventions.h_group.profiler.action_report import action_rows
    from rl.conventions.h_group.profiler.report_text import _fact_text

    heading(f"Profiler context — {label}", stream)
    print(f"Classification: {report.classification(action)}", file=stream)
    if not isinstance(action, dict) or not isinstance(snapshot, dict):
        return
    if (
        type(action.get("action_id")) is int
        and type(snapshot.get("observer_seat")) is int
    ):
        print(
            "Action: "
            + report.action_label(
                action["action_id"],
                snapshot["observer_seat"],
                result.game["num_players"],
            ),
            file=stream,
        )
    try:
        rows = action_rows(
            {**snapshot, "actions": [action]},
            topology=Topology.standard(result.game["num_players"]),
            names_by_seat=report.player_names(result.game["num_players"]),
        )
        for row in rows:
            for explanation in row["explanations"]:
                text = ", ".join(_fact_text(fact) for fact in explanation["facts"])
                report.wrapped(
                    f"{explanation['heading'] + ':':16} {text}",
                    stream,
                    continuation="                 ",
                )
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        StopIteration,
        IndexError,
    ) as error:
        print(
            f"Explanation unavailable from recorded fields: {type(error).__name__}: {error}",
            file=stream,
        )
    if "meaning_identities" not in action:
        print(f"Identity detail: <absent from {label.lower()} JSON>", file=stream)


def card_action_context(snapshot, action, players, stream) -> None:
    """Resolve a play or discard target through the profiler's current hand lookup.

    Args:
        snapshot: Recorded boundary facts used for this side of the comparison.
        action: Recorded action value, or the missing-value sentinel.
        players: Number of players in the game.
        stream: Destination receiving the formatted report.
    """

    # Decode only play and discard IDs before resolving the corresponding hand slot.
    from rl.conventions.h_group.profiler.action_report import _hand_card

    hand_size = 5 if players <= 3 else 4
    action_id = action.get("action_id")
    if type(action_id) is not int or not 0 <= action_id < 2 * hand_size:
        return
    try:
        seat = snapshot["observer_seat"]
        card = _hand_card(snapshot, seat, action_id % hand_size)
        label = card_label(
            snapshot, {**card, "seat": seat}, report.player_names(players)
        )
    except (KeyError, TypeError, StopIteration):
        label = "<unavailable from recorded fields>"
    print(f"Card:         {label}", file=stream)


def group_context(result, diagnostics, coordinates, stream) -> tuple:
    """Explain the boundary and inspected action while retaining both source sides.

    Args:
        result: Verification result containing recorded and current replay evidence.
        diagnostics: Ordered differences for this boundary or action group.
        coordinates: Literal dictionary keys and array indexes locating the value.
        stream: Destination receiving the formatted report.

    Returns:
        Approved and current action evidence in that order.
    """

    # Choose the available action evidence, then describe its actual replay boundary.
    diagnostic = diagnostics[0]
    boundary, seat = diagnostic.boundary, diagnostic.observer
    players = result.game["num_players"]
    names = report.player_names(players)
    current = (
        report.lookup(diagnostic.context, coordinates[2:]) if coordinates else MISSING
    )
    approved = report.lookup(result.game, coordinates) if coordinates else MISSING
    action = current if isinstance(current, dict) else approved
    label = (
        report.action_label(action["action_id"], seat or 0, players)
        if isinstance(action, dict) and "action_id" in action
        else "Boundary facts"
    )
    name = (
        names[seat]
        if type(seat) is int and 0 <= seat < players
        else "Observer unavailable"
    )
    heading(f"Boundary {boundary} › {name} › {label}", stream)
    print(
        f"Differences:  {len(diagnostics)}\nGame number:  {result.game['game_seed']}\nPlayers:      {players}",
        file=stream,
    )
    print(f"Seat:         {seat} ({name})", file=stream)
    if boundary in result.current_boundaries:
        print(
            f"State:        After {boundary} completed actions; before {name}'s next action",
            file=stream,
        )
        print(
            f"Observer:     {player_label(result, seat)}\nActing now:   {player_label(result, seat)}",
            file=stream,
        )
    else:
        print(
            "State:        Approved-only boundary; current replay did not produce it",
            file=stream,
        )
        print(
            f"Approved observer: {player_label(result, seat, approved=True)}",
            file=stream,
        )
    if coordinates and isinstance(action, dict):
        _print_catalogue_context(
            result, diagnostic, coordinates, boundary, action, current, players, names, stream
        )
    return approved, current


def _print_catalogue_context(
    result, diagnostic, coordinates, boundary, action, current, players, names, stream
) -> None:
    """Print the selected status, physical card, and focus of a catalogue action.

    Args:
        result: Verification result containing recorded and current replay evidence.
        diagnostic: One exact difference with its replay coordinates.
        coordinates: Literal dictionary keys and array indexes locating the value.
        boundary: Number of completed actions before this boundary.
        action: Recorded action value, or the missing-value sentinel.
        current: Current action evidence, or the missing-value sentinel.
        players: Number of players in the game.
        names: Display names indexed by starting-order seat.
        stream: Destination receiving the formatted report.
    """

    # Identify whether this candidate was selected before printing its card and focus evidence.
    print(f"Catalogue array index: {coordinates[3]}", file=stream)
    selected = boundary < len(result.game["actions"]) and result.game["actions"][
        boundary
    ] == action.get("action_id")
    state = (
        "Selected next in the recorded prefix; inspected before it was played"
        if selected
        else "Candidate at this boundary; not played in the prefix"
    )
    print(f"Action state: {state}", file=stream)
    snapshot = (
        diagnostic.context
        if current is not MISSING
        else report.lookup(result.game, coordinates[:2])
    )
    card_action_context(snapshot, action, players, stream)
    for focus in action.get("focus", []):
        snapshot = (
            diagnostic.context
            if current is not MISSING
            else report.lookup(result.game, coordinates[:2])
        )
        print(f"Focus:        {card_label(snapshot, focus, names)}", file=stream)


def print_verbose(result, stream) -> None:
    """Print assertions and action evidence once, with replay links once per boundary.

    Args:
        result: Verification result containing recorded and current replay evidence.
        stream: Destination receiving the formatted report.
    """

    # Keep grouped assertions in order and print history and reproduction once per boundary.
    seen = set()
    for (boundary, coordinates), diagnostics in report.groups(result).items():
        if boundary is None:
            heading("Game layout and recorded history", stream)
            approved = current = MISSING
        else:
            approved, current = group_context(result, diagnostics, coordinates, stream)
            belief_context(result, diagnostics, stream)
            if boundary not in seen:
                history(result, boundary, stream)
        for index, diagnostic in enumerate(diagnostics, 1):
            assertion(result, diagnostic, index, len(diagnostics), stream)
        if coordinates:
            snapshot = report.lookup(result.game, coordinates[:2])
            action_context(result, snapshot, approved, "Approved", stream)
            action_context(result, diagnostics[0].context, current, "Current", stream)
            changed = report.classification(approved) != report.classification(current)
            print(f"Classification changed: {'yes' if changed else 'no'}", file=stream)
        selected = next(
            (item for item in diagnostics if item.selected_action is not None), None
        )
        if selected is not None:
            print(
                "Selected-step classification: "
                + report.classification(selected.selected_result),
                file=stream,
            )
        if boundary is not None and boundary not in seen:
            code_references(stream)
            reproduction(result, boundary, stream)
            seen.add(boundary)
