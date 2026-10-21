"""Arrange canonical snapshot values for terminal and live presentation."""

from rl.hsm_profiler import snapshot_vocabulary as vocabulary


def _note(label: str, identities: list[str], **extra) -> dict:
    """Format a semantic identity set for the compact belief renderer.

    Args:
        label: Human meaning name.
        identities: Established canonical identity codes.
        **extra: Optional response condition or observer-evidence metadata.

    Returns:
        A transient presentation note, never an approved expectation.
    """
    # Keep the old renderer's packed convenience field out of serialized data.
    mask = sum(
        1 << (vocabulary.COLORS.index(code[0]) * 5 + int(code[1]) - 1)
        for code in identities
    )
    return {
        "label": label,
        "possibilities": ",".join(identities),
        "identity_mask": mask,
        **extra,
    }


def belief_rows(snapshot: dict) -> tuple[dict, ...]:
    """Arrange each card's canonical meanings in the familiar display order.

    Args:
        snapshot: Completed canonical semantic boundary.

    Returns:
        Transient card rows for the terminal renderer.
    """
    # Empty completed meanings need no line; incomplete meanings remain visible.
    rows = []
    for hand in snapshot["hands"]:
        for card in hand["cards"]:
            rows.append(
                {
                    "seat": hand["seat"],
                    "hand_slot": card["hand_slot"],
                    "card_id": card["card_id"],
                    "physical": card["physical_identity"],
                    "known_trash": card["known_trash"],
                    "literal_clued": card["literal_clued"],
                    "ready": card["ready"],
                    "notes": card_notes(card),
                    **({"unresolved_evidence": card["unresolved_evidence"]}
                       if card.get("unresolved_evidence") else {}),
                }
            )
    return tuple(rows)


def _prediction_notes(card: dict) -> tuple[dict, ...]:
    """Show the predicted owner note beside the observer's visible-trash fact.

    Args:
        card: Canonical card with an optional selected owner prediction.

    Returns:
        Display rows for that prediction, or no additional rows when absent.
    """
    # These labels describe two different viewpoints without changing either.
    predicted = card.get("predicted_note")
    if predicted is None:
        return ()
    incomplete = set(card.get("unresolved_evidence", ()))
    note = _note(f"Predicted note ({predicted['kind']})", predicted["identities"],
                 **({"unresolved": True} if "predicted_note" in incomplete else {}))
    truth = {
        "label": "Observer sees trash",
        "possibilities": "yes" if card["observer_sees_trash"] else "no",
        "identity_mask": 0,
        **({"unresolved": True} if "observer_sees_trash" in incomplete else {}),
    }
    return note, truth


def card_notes(card: dict) -> tuple[dict, ...]:
    """Arrange established meanings and their missing proof for presentation.

    Args:
        card: Canonical card facts, including paired conditional identities.

    Returns:
        Display notes that retain each finesse identity's response condition.
    """
    # Keep the familiar order while allowing consumers to show future meanings.
    incomplete = set(card.get("unresolved_evidence", ()))
    notes = [_note("Grounded", card.get("grounded", []),
                   **({"unresolved": True} if "grounded" in incomplete else {}))]
    labels = dict(zip(vocabulary.MEANINGS, vocabulary.NOTE_LABELS[1:]))
    for name in dict.fromkeys((*labels, *card["meanings"])):
        identities = card["meanings"].get(name, [])
        missing = f"meanings.{name}" in incomplete
        if identities or missing:
            label = labels.get(name, name.replace("_", " ").title())
            notes.append(_note(label, identities, **({"unresolved": True} if missing else {})))

        # Keep unresolved alternatives distinct from established card meanings.
        if name == "finesse":
            # The observer's attribution does not replace the owner's knowledge.
            observed = card.get("observed_finesse", [])
            missing = "observed_finesse" in incomplete
            if observed or missing:
                notes.append(_note("Finesse", observed, observation=True,
                                   **({"unresolved": True} if missing else {})))
            missing = "conditions" in incomplete
            notes.extend(
                _note(
                    "Conditional Finesse", entry["identities"],
                    condition=entry["condition"],
                    **({"unresolved": True} if missing else {}),
                )
                for entry in card.get("conditions", [])
            )
            if missing and not card.get("conditions"):
                notes.append(_note("Conditional Finesse", [], unresolved=True))
    return tuple(notes) + _prediction_notes(card)


def finesse_condition_text(condition: dict, names_by_seat: tuple[str, ...]) -> str:
    """Name the current blocking card associated with a displayed finesse.

    Args:
        condition: Original blocker's stable reference and current coordinates.
        names_by_seat: Physical-seat display names, or empty when unavailable.

    Returns:
        The response clause needed to establish the modeled owner's finesse.
    """
    # Coordinates were resolved from the original card before presentation.
    seat = condition["seat"]
    name = names_by_seat[seat] if names_by_seat else f"Player {seat}"
    return f"{name} does not play card {condition['hand_slot']}"


def card_reference(card: dict) -> str:
    """Name a current card while retaining its stable reference.

    Args:
        card: Stable Card ID paired with its current hand slot.

    Returns:
        A compact card label for the surrounding hand or actor context.
    """
    # Slots help readers find the card; its ID survives later hand movement.
    return f"Card {card['hand_slot']} (ID {card['card_id']})"


def finesse_lines(snapshot: dict) -> list[str]:
    """Explain the acting player's required finesse responses and priority.

    Args:
        snapshot: Semantic boundary with required and prioritized card facts.

    Returns:
        A compact response summary from the already-decided semantic facts.
    """
    # Name every established response before highlighting the selected priority.
    required = snapshot["required_finesse_cards"]
    cards = ", ".join(card_reference(card) for card in required) or "none"
    incomplete = set(snapshot.get("unresolved_evidence", ()))
    if "required_finesse_cards" in incomplete:
        cards = f"{cards} (incomplete)" if required else "? UNKNOWN"
    lines = [f"Required Finesse: {cards}"]
    prioritized = snapshot["prioritized_finesse_card_id"]
    if prioritized is not None:
        card = next(card for card in required if card["card_id"] == prioritized)
        text = card_reference(card)
        if "prioritized_finesse_card_id" in incomplete:
            text += " (incomplete)"
        lines.append(f"Prioritized Finesse: {text}")
    elif "prioritized_finesse_card_id" in incomplete:
        lines.append("Prioritized Finesse: ? UNKNOWN")
    return lines


def player_rows(snapshot: dict, names: tuple, roster: tuple) -> tuple:
    """Attach display names to the snapshot's physical hand coordinates.

    Args:
        snapshot: Completed semantic boundary.
        names: Display names indexed by physical seat.
        roster: Stable roster assignments indexed by physical seat.

    Returns:
        Player metadata and transient physical-hand display rows.
    """
    # Names decorate coordinates without changing any card's meaning.
    players = tuple(
        {"name": names[seat], "seat": seat, "roster_player": player}
        for seat, player in enumerate(roster)
    )
    hands = tuple(
        {
            "player_name": names[hand["seat"]],
            "seat": hand["seat"],
            "cards": tuple(
                {
                    "hand_slot": card["hand_slot"],
                    "physical_identity": card["physical_identity"],
                }
                for card in hand["cards"]
            ),
        }
        for hand in snapshot["hands"]
    )
    return players, hands


def _literal_text(card: dict) -> str:
    """Render literal clue marks and possibilities from the canonical card.

    Args:
        card: Occupied card with authority clue marks and literal candidates.

    Returns:
        Compact clue and identity text in the existing terminal notation.
    """
    # Show positive clues separately from the full remaining literal possibilities.
    clues = card["literal_clues"]
    color = "".join(clues["colors"]) or "X"
    rank = "".join(map(str, clues["ranks"])) or "X"
    candidates = card["literal_candidates"]
    possible = ",".join(candidates)
    if len(candidates) > 1:
        colors = "".join(
            color
            for color in vocabulary.COLORS
            if any(code[0] == color for code in candidates)
        )
        ranks = "".join(
            rank
            for rank in "12345"
            if any(code[1] == rank for code in candidates)
        )
        possible = colors + ranks
    return f"{color}{rank}|{possible}"


def game_state_rows(
    snapshot: dict, names: tuple, roster: tuple
) -> tuple[str, ...]:
    """Render the board and physical hands solely from canonical facts.

    Args:
        snapshot: Complete semantic boundary including literal clue facts.
        names: Display names indexed by physical seat.
        roster: Roster player assignments indexed by physical seat.

    Returns:
        The familiar plain game-state rows for terminal styling.
    """
    # Board wording decorates values already present in the reviewed representation.
    board = snapshot["board"]
    fireworks = " ".join(
        f"{color}{rank}" for color, rank in board["fireworks"].items()
    )
    discards = " ".join(board["discards"]) or "none"
    rows = [
        f"Turn {snapshot['boundary']}",
        f"Board: score {board['score']}/25, clues {board['clue_tokens']}/8, "
        f"lives {board['life_tokens']}/3, deck {board['deck_remaining']}",
        f"Fireworks: {fireworks}",
        f"Discards: {discards}",
        "",
    ]

    # Start at the acting observer while preserving each card's canonical slot.
    hands = snapshot["hands"]
    for offset in range(len(hands)):
        seat = (snapshot["observer_seat"] + offset) % len(hands)
        marker = " <- current player" if offset == 0 else ""
        rows.append(
            f"{names[seat]} — Player {roster[seat]} seat {seat}{marker}"
        )
        for card in hands[seat]["cards"]:
            rows.append(
                f"  {card['hand_slot']} {card['physical_identity']} "
                f"|| {_literal_text(card)}"
            )
    return tuple(rows)
