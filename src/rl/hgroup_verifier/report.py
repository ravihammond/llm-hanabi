"""Render exact verifier evidence using the profiler's presentation vocabulary."""

from collections import OrderedDict
import os

from rl.hgroup_verifier.comparison import MISSING, format_value
from rl.hsm_profiler.snapshot_vocabulary import MEANINGS, NOTE_LABELS

LIVE_COMMAND_COLOR = "94"
ERROR_COLOR = "31"
REPRODUCTION_UNAVAILABLE = (
    "Reproduction unavailable: boundary exceeds the recorded prefix."
)
BELIEF_LABELS = {
    ("grounded",): "Grounded",
    ("literal_candidates",): "Literal candidates",
    **{("meanings", name): label for name, label in zip(MEANINGS, NOTE_LABELS[1:])},
    **{
        ("ready", name): f"Ready {name.title()}"
        for name in ("play", "prompt", "finesse")
    },
}
BELIEF_LABELS[("meanings", "play")] = "Play meaning"
BELIEF_LABELS[("ready", "play")] = "Ready to play"
ACTION_IDENTITY_LABELS = {
    "immediate_play": "Play",
    "delayed_play": "Delayed Play",
    "five_save": "5 Save",
    "two_save": "2 Save",
    "critical_save": "Critical Save",
}
REFERENCE_LABELS = {
    "focus": "Focus",
    "focus_bad_touch_cards": "Focus bad touch",
    "side_bad_touch_cards": "Side bad touch",
}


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


def print_error(text: str, stream) -> None:
    """Print difference or error text in red when the destination permits color.

    Args:
        text: Complete error heading or detail to display.
        stream: Terminal or redirected destination receiving the report.
    """
    # All error paths share one color choice and the existing NO_COLOR handling.
    print(color(text, ERROR_COLOR, stream), file=stream)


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
        Canonical action description, or an unavailable label.
    """

    # Validate the canonical ID before asking the profiler for its action description.
    from rl.conventions.h_group.game_topology import Topology
    from rl.hsm_profiler.action_report import (
        _action_description,
    )

    topology = Topology.standard(players)
    if type(action_id) is not int or not 0 <= action_id < topology.noop_action_id:
        return f"Unavailable action ({action_id})"
    return _action_description(action_id, seat, topology, player_names(players))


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
        key = (
            diagnostic.boundary,
            action_coordinates(diagnostic),
            diagnostic.selected_action,
        )
        grouped.setdefault(key, []).append(diagnostic)

    # Locate sortable actions without moving boundary facts or unavailable records.
    topology = Topology.standard(result.game.get("num_players", 2))
    display_rank = {
        action_id: rank for rank, action_id in enumerate(action_display_order(topology))
    }
    ordered = list(grouped.items())
    action_groups = {}
    for position, (key, diagnostics) in enumerate(ordered):
        boundary, coordinates, selected = key
        if not coordinates and selected is None:
            continue
        action = _action_record(result, diagnostics[0], coordinates)
        action_id = (
            selected
            if selected is not None
            else (action.get("action_id") if isinstance(action, dict) else None)
        )
        if type(action_id) is int and action_id in display_rank:
            action_groups.setdefault(boundary, []).append(
                (display_rank[action_id], position, key)
            )

    # Rearrange only those slots, retaining source coordinates and every difference.
    for entries in action_groups.values():
        for (_, position, _), (_, _, key) in zip(entries, sorted(entries)):
            ordered[position] = (key, grouped[key])
    return OrderedDict(ordered)


def reproduction_command(game: dict, boundary: int) -> str | None:
    """Build a live command for one recorded decision boundary.

    Args:
        game: Approved metadata and ordered action history.
        boundary: Number of completed actions before inspection.

    Returns:
        Live command, or None when the recorded history is too short.
    """
    # Refuse to open an earlier turn when the expected boundary has no full history.
    if boundary > len(game["actions"]):
        return None

    # Replay only the completed history, leaving the next candidate unplayed.
    prefix = ",".join(map(str, game["actions"][:boundary]))
    arguments = f"--num-players {game['num_players']} --seed {game['game_seed']}"
    return (
        f"uv run hanabi-live --hsm-profiler --unified {arguments} "
        f"--preset-actions '{prefix}'"
    )


def print_replay_command(result, boundary: int, stream) -> None:
    """Print a live command beside the differences for its decision boundary.

    Args:
        result: Verification result containing approved replay coordinates.
        boundary: Number of completed actions before inspection.
        stream: Destination receiving the formatted report.
    """
    # Keep the highlighted command with its boundary instead of collecting a summary.
    command = reproduction_command(result.game, boundary)
    command = (
        color(command, LIVE_COMMAND_COLOR, stream)
        if command
        else REPRODUCTION_UNAVAILABLE
    )
    print(command, file=stream)


def identity_text(value: object) -> str:
    """Render identity lists without changing the compared evidence.

    Args:
        value: Literal value of a known identity field.

    Returns:
        Braced identities or the complete literal value for other types.
    """
    # Keep the recorded order and duplicates, including an explicitly empty mask.
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "{" + ",".join(value) + "}"
    return literal(value)


def card_label(hand, card, players, *, possessive=False) -> str | None:
    """Name a recorded card when its physical coordinates are available.

    Args:
        hand: Recorded owner and cards.
        card: Recorded stable identity, slot, and physical overlay.
        players: Number of named seats in the game.
        possessive: Whether to use a possessive owner in a sentence.

    Returns:
        Readable card description, or None for incomplete evidence.
    """
    # Belief headings and action references share the same identity checks.
    if not isinstance(hand, dict) or not isinstance(card, dict):
        return None
    seat, slot = hand.get("seat"), card.get("hand_slot")
    if type(seat) is not int or not 0 <= seat < players:
        return None
    if type(slot) is not int or slot < 0 or type(card.get("card_id")) is not int:
        return None
    if not isinstance(card.get("physical_identity"), str):
        return None
    owner = player_names(players)[seat] + ("’s" if possessive else "")
    return f"{owner} card {slot} ({card['physical_identity']})"


def card_context(result, diagnostic):
    """Resolve a compared card without confusing array positions with its identity.

    Args:
        result: Approved and current evidence for the game.
        diagnostic: Difference whose coordinates may identify a card.

    Returns:
        Card coordinates, hand and card records, or None for ambiguous evidence.
    """
    # Only a real card record can supply the owner, slot and physical overlay.
    parts = diagnostic.mismatch.coordinates
    if len(parts) < 6 or parts[2] != "hands" or parts[4] != "cards":
        return None
    coordinates = parts[:6]
    approved = lookup(result.game, coordinates)
    current = lookup(diagnostic.context, coordinates[2:])
    if isinstance(approved, dict) and isinstance(current, dict):
        if approved.get("card_id") != current.get("card_id"):
            return None
    card = approved if current is MISSING else current
    hand = (
        lookup(result.game, coordinates[:4])
        if current is MISSING
        else lookup(diagnostic.context, coordinates[2:4])
    )
    if card_label(hand, card, result.game["num_players"]) is None:
        return None
    return coordinates, hand, card


def _print_card_group(result, context, diagnostics, stream) -> None:
    """Print one card's complete changed beliefs in profiler vocabulary order.

    Args:
        result: Game metadata supplying player names.
        context: Compared card coordinates, hand and card records.
        diagnostics: All differences belonging to this card.
        stream: Destination receiving the report.
    """
    # Name the recorded card before showing its changed meaning masks.
    coordinates, hand, card = context
    print_error(card_label(hand, card, result.game["num_players"]), stream)
    ranks = {field: index for index, field in enumerate(BELIEF_LABELS)}
    ordered = sorted(
        diagnostics,
        key=lambda item: ranks.get(item.mismatch.coordinates[6:], len(ranks)),
    )
    for diagnostic in ordered:
        print_error(difference_line(diagnostic, coordinates, BELIEF_LABELS), stream)
    print(file=stream)


def _print_card_differences(result, diagnostics, stream) -> None:
    """Group known cards and retain exact fallback evidence for everything else.

    Args:
        result: Game supplying approved records and player count.
        diagnostics: Boundary differences outside the action catalogue.
        stream: Destination receiving the report.
    """
    # Collect cards by their original record coordinates without losing any row.
    cards, other = OrderedDict(), []
    for diagnostic in diagnostics:
        context = card_context(result, diagnostic)
        if context is None:
            other.append(diagnostic)
        else:
            cards.setdefault(context[0], (context, []))[1].append(diagnostic)
    if cards:
        print("Card Beliefs\n", file=stream)
        players = result.game["num_players"]
        observer = diagnostics[0].observer
        observer = observer if type(observer) is int else 0
        ordered = sorted(
            cards.values(),
            key=lambda entry: (
                (entry[0][1]["seat"] - observer) % players,
                entry[0][2]["hand_slot"],
            ),
        )
        for context, rows in ordered:
            _print_card_group(result, context, rows, stream)
    if other:
        _print_difference_rows(other, stream)


def _print_boundary_heading(result, boundary, diagnostic, stream) -> None:
    """Identify the turn before printing its copyable replay command.

    Args:
        result: Game metadata and available replay boundaries.
        boundary: Number of completed actions at this decision.
        diagnostic: Evidence identifying the acting observer.
        stream: Destination receiving the report.
    """
    # Convert the replay boundary to the turn number displayed by Hanabi Live.
    players = result.game.get("num_players", 2)
    names = player_names(players)
    seat = diagnostic.observer
    identity = (
        f"{names[seat]}’s turn"
        if type(seat) is int and 0 <= seat < players
        else "observer unavailable"
    )
    print("─" * 40, file=stream)
    print(f"Turn {boundary + 1} (boundary {boundary}), {identity}\n", file=stream)
    print_replay_command(result, boundary, stream)
    print(file=stream)
    if boundary not in result.current_boundaries:
        print("Approved-only boundary; current replay did not produce it", file=stream)


def _valid_reference(value) -> bool:
    """Check whether a card reference contains exactly three integer coordinates.

    Args:
        value: Literal reference from an action record.

    Returns:
        Whether membership comparison can use the reference without coercion.
    """
    # Extra fields and booleans need literal evidence rather than an inferred label.
    return (
        isinstance(value, dict)
        and set(value) == {"seat", "hand_slot", "card_id"}
        and all(type(item) is int and item >= 0 for item in value.values())
    )


def _reference_label(snapshot, reference, players) -> str | None:
    """Resolve a unique card using its owner, slot, and stable identifier.

    Args:
        snapshot: Boundary containing the referenced hand.
        reference: Valid card reference from that boundary.
        players: Number of named seats in the game.

    Returns:
        Card label, or None when its physical identity is unavailable.
    """
    # Require all three coordinates before borrowing a physical card overlay.
    hands = lookup(snapshot, ("hands",))
    if not isinstance(hands, list):
        return None
    matches = []
    for hand in hands:
        if not isinstance(hand, dict) or type(hand.get("seat")) is not int:
            continue
        if hand["seat"] != reference["seat"] or not isinstance(hand.get("cards"), list):
            continue
        for card in hand["cards"]:
            if not isinstance(card, dict):
                continue
            if any(type(card.get(key)) is not int for key in ("card_id", "hand_slot")):
                continue
            if all(card[key] == reference[key] for key in ("card_id", "hand_slot")):
                matches.append(card_label(hand, card, players, possessive=True))
    return matches[0] if len(matches) == 1 else None


def _reference_change(result, diagnostic) -> str | None:
    """Describe a reference only when its card really enters or leaves the list.

    Args:
        result: Approved game and player metadata.
        diagnostic: Exact reference addition or removal.

    Returns:
        Readable membership change, or None when literal evidence is needed.
    """
    # A removed array tail can still be present earlier after another card moves.
    mismatch = diagnostic.mismatch
    parts = mismatch.coordinates
    if len(parts) != 6 or parts[4] not in REFERENCE_LABELS:
        return None
    removed, added = mismatch.actual is MISSING, mismatch.expected is MISSING
    if not (removed or added):
        return None
    reference = mismatch.expected if removed else mismatch.actual
    before = lookup(result.game, parts[:5])
    after = lookup(diagnostic.context, parts[2:5])
    if not _valid_reference(reference):
        return None
    if any(not isinstance(items, list) for items in (before, after)):
        return None
    if not all(_valid_reference(item) for items in (before, after) for item in items):
        return None
    if reference in (after if removed else before):
        return None
    snapshot = lookup(result.game, parts[:2]) if removed else diagnostic.context
    label = _reference_label(snapshot, reference, result.game["num_players"])
    if label is None:
        return None
    change = "yes → no" if removed else "no → yes"
    return f"{REFERENCE_LABELS[parts[4]]} on {label}: {change}"


def _print_action_group(result, coordinates, diagnostics, stream) -> None:
    """Print a candidate's heading and every original field difference.

    Args:
        result: Game metadata and approved action records.
        coordinates: Original action catalogue coordinates.
        diagnostics: Differences belonging to this candidate.
        stream: Destination receiving the report.
    """
    # Keep the candidate attached to its exact source record while formatting rows.
    diagnostic = diagnostics[0]
    action = _action_record(result, diagnostic, coordinates)
    action_id = diagnostic.selected_action
    if action_id is None and isinstance(action, dict):
        action_id = action.get("action_id")
    heading = action_label(
        action_id, diagnostic.observer or 0, result.game["num_players"]
    )
    if diagnostic.selected_action is not None:
        heading = "Selected action: " + heading
    print_error(heading, stream)
    labels = {
        ("meaning_identities", key): value
        for key, value in ACTION_IDENTITY_LABELS.items()
    }
    for diagnostic in diagnostics:
        line = _reference_change(result, diagnostic)
        print_error(line or difference_line(diagnostic, coordinates, labels), stream)
    print(file=stream)


def print_compact(result, stream) -> None:
    """Print changed card beliefs before each boundary's action differences.

    Args:
        result: Verification result containing approved and current evidence.
        stream: Destination receiving the report.
    """
    # Gather each boundary once, retaining its first appearance in the evidence.
    boundaries = OrderedDict()
    for (boundary, coordinates, selected), diagnostics in groups(result).items():
        boundaries.setdefault(boundary, OrderedDict())[
            coordinates, selected
        ] = diagnostics

    if boundaries:
        print(file=stream)
    for boundary, entries in boundaries.items():
        if boundary is not None:
            _print_boundary_heading(
                result, boundary, next(iter(entries.values()))[0], stream
            )
        _print_card_differences(result, entries.get(((), None), []), stream)
        actions = [(key[0], rows) for key, rows in entries.items() if key != ((), None)]
        if actions:
            print("Actions\n", file=stream)
        for coordinates, diagnostics in actions:
            _print_action_group(result, coordinates, diagnostics, stream)


def field_value(value, coordinates, labels) -> str:
    """Format a single identity mask or an entire recorded group of masks.

    Args:
        value: Complete compared value, including explicit absence.
        coordinates: Field coordinates relative to its named record.
        labels: Identity vocabulary shared with individual field rows.

    Returns:
        Readable identity notation or complete literal evidence for other values.
    """
    # Sparse snapshots can add or remove the whole group instead of one mask.
    if coordinates in labels:
        return identity_text(value)
    if isinstance(value, dict) and value:
        if all((*coordinates, key) in labels for key in value):
            entries = (
                f"{labels[(*coordinates, key)]}: {identity_text(identities)}"
                for key, identities in value.items()
            )
            return "{" + ", ".join(entries) + "}"
    return literal(value)


def difference_line(diagnostic, prefix=(), labels=None) -> str:
    """Describe any changed field using readable labels and complete values.

    Args:
        diagnostic: Original typed comparison evidence.
        prefix: Coordinates already identified by the containing heading.
        labels: Optional identity-field vocabulary for the containing record.

    Returns:
        A concise field label followed by its approved and current values.
    """
    # Known identity masks share compact notation; other values remain literal.
    mismatch = diagnostic.mismatch
    parts = mismatch.coordinates[len(prefix) :]
    identity_label = (labels or {}).get(parts)
    label = identity_label or " · ".join(
        (
            f"item {part}"
            if type(part) is int
            else str(part).replace("_", " ").capitalize()
        )
        for part in parts
    )
    label = label or ("Record" if prefix else mismatch.path or "Game")
    expected = field_value(mismatch.expected, parts, labels or {})
    actual = field_value(mismatch.actual, parts, labels or {})
    return f"{label}: {expected} → {actual}"


def _print_difference_rows(diagnostics, stream) -> None:
    """Print otherwise ungrouped evidence without losing its containing context.

    Args:
        diagnostics: Ordered differences outside named card and action records.
        stream: Destination receiving the report.
    """
    # The boundary heading already supplies the turn; retain all remaining coordinates.
    for diagnostic in diagnostics:
        prefix = (
            diagnostic.mismatch.coordinates[:2]
            if diagnostic.boundary is not None
            else ()
        )
        print_error(difference_line(diagnostic, prefix), stream)
    print(file=stream)
