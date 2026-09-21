"""Render exact verifier evidence using the profiler's presentation vocabulary."""

from collections import OrderedDict
import os
import re

from rl.hgroup_verifier.comparison import MISSING, format_value

SEPARATOR = "─" * 72
CATEGORY_COLORS = {"ADDED": "33", "REMOVED": "31", "CHANGED": "36", "TYPE": "35"}


def color(text: str, code: str, stream) -> str:
    """Color explicit textual labels on terminals unless NO_COLOR is present.

    Args:
        text: Text to format without altering its literal contents.
        code: ANSI color or style code.
        stream: Destination receiving the formatted report.

    Returns:
        Original text, optionally surrounded by terminal color codes.
    """

    # Enable terminal color only when the destination and environment permit it.
    enabled = stream.isatty() and "NO_COLOR" not in os.environ
    return f"\033[{code}m{text}\033[0m" if enabled else text


def player_names(players: int) -> tuple[str, ...]:
    """Use the profiler's names in starting turn order.

    Args:
        players: Number of players in the game.

    Returns:
        Existing profiler names in starting turn order.
    """

    # Slice the existing profiler names in their starting turn order.
    from rl.hsm_profiler.boundary_inspection import (
        _PLAYER_NAMES,
    )

    return _PLAYER_NAMES[:players]


def action_label(action_id: int, seat: int, players: int) -> str:
    """Describe a canonical action using the same geometry as boundary inspection.

    Args:
        action_id: Canonical action identifier.
        seat: Starting-order seat whose identity is displayed.
        players: Number of players in the game.

    Returns:
        Canonical action description with its ID, or an unavailable label.
    """

    # Validate the canonical ID before asking the profiler for its action description.
    from rl.conventions.h_group.game_topology import Topology
    from rl.hsm_profiler.action_report import (
        _action_description,
    )

    topology = Topology.standard(players)
    if type(action_id) is not int or not 0 <= action_id < topology.noop_action_id:
        return f"Unavailable action ({action_id})"
    return (
        _action_description(action_id, seat, topology, player_names(players))
        + f" ({action_id})"
    )


def classification(action: object) -> str:
    """Keep convention classification separate from verification status.

    Args:
        action: Recorded action value, or the missing-value sentinel.

    Returns:
        Recorded convention classification or literal unavailable evidence.
    """

    # Show the recorded Follow and Violation values without interpreting verification status.
    if not isinstance(action, dict):
        return literal(action)
    if action.get("follows") is True:
        return "✓ FOLLOWS"
    if action.get("violations") is True:
        return "✗ VIOLATES"
    return (
        "follows="
        + literal(action.get("follows", MISSING))
        + (", violations=" + literal(action.get("violations", MISSING)))
    )


def literal(value: object) -> str:
    """Display absence distinctly from every literal JSON value.

    Args:
        value: Literal value, including the explicit missing-value sentinel.

    Returns:
        Complete literal representation, with absence explicitly distinguished.
    """

    # Keep the missing sentinel visible instead of formatting it as a JSON value.
    return "<absent>" if value is MISSING else format_value(value)


def lookup(document: object, coordinates: tuple) -> object:
    """Resolve actual array indexes and literal keys without supplying defaults.

    Args:
        document: Dictionary or list whose literal coordinates are resolved.
        coordinates: Literal dictionary keys and array indexes locating the value.

    Returns:
        Value at the coordinates, or MISSING if any coordinate is absent.
    """

    # Walk actual keys and indexes; stop at the first absent coordinate.
    for part in coordinates:
        if isinstance(document, dict) and part in document:
            document = document[part]
        elif (
            isinstance(document, list)
            and type(part) is int
            and 0 <= part < len(document)
        ):
            document = document[part]
        else:
            return MISSING
    return document


def action_coordinates(diagnostic) -> tuple:
    """Find the containing catalogue record, preserving its array position.

    Args:
        diagnostic: One exact difference with its replay coordinates.

    Returns:
        Coordinates through the catalogue array index, or an empty tuple.
    """

    # Keep only coordinates that identify an actual catalogue record.
    parts = diagnostic.mismatch.coordinates
    if len(parts) >= 4 and parts[0] == "boundaries" and parts[2] == "actions":
        return parts[:4]
    return ()


def _action_record(result, diagnostic, coordinates):
    """Read the displayed action, falling back to approval when it is absent.

    Args:
        result: Verification result containing the approved game.
        diagnostic: Difference carrying the current boundary context.
        coordinates: Original catalogue record coordinates.

    Returns:
        Current or approved action record, or MISSING when neither exists.
    """
    # Use the same evidence for an action's position and its displayed label.
    action = lookup(diagnostic.context, coordinates[2:])
    return lookup(result.game, coordinates) if action is MISSING else action


def groups(result) -> OrderedDict:
    """Group all differences once by boundary and affected action.

    Args:
        result: Verification result containing recorded and current replay evidence.

    Returns:
        Diagnostic groups with each boundary's actions in profiler display order.
    """
    from rl.conventions.h_group.game_topology import Topology
    from rl.hsm_profiler.action_report import action_display_order

    # Append differences to their first-seen boundary and action group in order.
    grouped = OrderedDict()
    for diagnostic in result.differences:
        key = (diagnostic.boundary, action_coordinates(diagnostic))
        grouped.setdefault(key, []).append(diagnostic)

    # Locate sortable actions without moving boundary facts or unavailable records.
    topology = Topology.standard(result.game.get("num_players", 2))
    display_rank = {
        action_id: rank for rank, action_id in enumerate(action_display_order(topology))
    }
    ordered = list(grouped.items())
    action_groups = {}
    for position, (key, diagnostics) in enumerate(ordered):
        boundary, coordinates = key
        if not coordinates:
            continue
        action = _action_record(result, diagnostics[0], coordinates)
        if not isinstance(action, dict):
            continue
        action_id = action.get("action_id")
        if type(action_id) is int and action_id in display_rank:
            action_groups.setdefault(boundary, []).append(
                (display_rank[action_id], position, key)
            )

    # Rearrange only those slots, retaining source coordinates and every difference.
    for entries in action_groups.values():
        for (_, position, _), (_, _, key) in zip(entries, sorted(entries)):
            ordered[position] = (key, grouped[key])
    return OrderedDict(ordered)


def compact_value(value: object, path: str) -> str:
    """Keep complete values while giving clue identities a compact display.

    Args:
        value: Literal value, including the explicit missing-value sentinel.
        path: Exact diagnostic field path.

    Returns:
        Complete value text with compact formatting for identity lists.
    """

    # Compress identity-list layout only; retain every identity and all other literal values.
    if path.endswith("meaning_identities") and isinstance(value, dict):
        if value and all(
            isinstance(items, list) and all(isinstance(item, str) for item in items)
            for items in value.values()
        ):
            return ", ".join(
                f"{key}=[{','.join(items)}]" for key, items in value.items()
            )
    return literal(value)


def wrapped(
    text: str, stream, *, continuation: str = "         ", category=None
) -> None:
    """Wrap complete text without truncating long tokens or literal values.

    Args:
        text: Text to format without altering its literal contents.
        stream: Destination receiving the formatted report.
        continuation: Indentation for wrapped continuation lines.
        category: Optional difference category to color in the output.
    """
    lines, line, spacing = [], "", ""
    # Whitespace inside a JSON string belongs to its value. Only wrap between
    # tokens; an indivisible long string can use the terminal's natural wrapping.
    for chunk in re.findall(r'(?:[^\s"]|"(?:\\.|[^"\\])*")+|\s+', text):
        if chunk.isspace():
            spacing = chunk
        else:
            if line and len(line) + len(spacing) + len(chunk) > 100:
                lines.append(line)
                line, spacing = continuation, ""
            line += spacing + chunk
            spacing = ""
    text = "\n".join([*lines, line])
    if category:
        text = text.replace(
            category, color(category, CATEGORY_COLORS[category], stream), 1
        )
    print(text, file=stream)


def print_compact(result, stream) -> None:
    """Print every comparison in compact boundary and action groups.

    Args:
        result: Verification result containing recorded and current replay evidence.
        stream: Destination receiving the formatted report.
    """

    # Print each changed boundary once, then retain every ordered difference beneath it.
    if not result.differences:
        return
    players = result.game.get("num_players", 2)
    names = player_names(players)
    previous_boundary = None
    for (boundary, coordinates), diagnostics in groups(result).items():
        diagnostic = diagnostics[0]
        if boundary is not None and boundary != previous_boundary:
            seat = diagnostic.observer
            identity = (
                f"{names[seat]}, seat {seat}"
                if type(seat) is int and 0 <= seat < players
                else "observer unavailable"
            )
            state = (
                f"After {boundary} completed actions"
                if boundary in result.current_boundaries
                else "Approved-only boundary; current replay did not produce it"
            )
            print(f"\nBoundary {boundary} · {identity} · {state}", file=stream)
            previous_boundary = boundary
        prefix = ""
        if coordinates:
            action = _action_record(result, diagnostic, coordinates)
            if isinstance(action, dict) and type(action.get("action_id")) is int:
                print(
                    action_label(action["action_id"], diagnostic.observer or 0, players)
                    + " · "
                    + classification(action),
                    file=stream,
                )
            prefix = f"boundaries[{boundary}].actions[{coordinates[3]}]"
            print(f"Path: {prefix}", file=stream)
        _print_difference_rows(diagnostics, prefix, stream)


def _print_difference_rows(diagnostics, prefix, stream) -> None:
    """Print the complete aligned values for one diagnostic group.

    Args:
        diagnostics: Ordered differences for this boundary or action group.
        prefix: Containing action path removed from displayed child paths.
        stream: Destination receiving the formatted report.
    """

    # Build the displayed paths first so every complete value aligns within its group.
    rows = []
    for item in diagnostics:
        mismatch = item.mismatch
        path = mismatch.path.removeprefix(prefix + ".") if prefix else mismatch.path
        if item.selected_action is not None:
            path = "selected." + path
        rows.append((mismatch, path))
    width = max(len(path) for _, path in rows)
    for mismatch, path in rows:
        values = f"{compact_value(mismatch.expected, path)} → {compact_value(mismatch.actual, path)}"
        wrapped(
            f"{mismatch.category:8} {path:<{width}}  {values}",
            stream,
            category=mismatch.category,
        )
    print(file=stream)
