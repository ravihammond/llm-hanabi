"""Project completed profiler verdicts onto frozen native action coordinates."""

from hanabi_live.action_codec import describe_action


def project_action_snapshot(report: dict, hands: tuple) -> dict:
    """Project a completed catalogue without advancing its boundary hands.

    Args:
        report: The cached completed profiler boundary report.
        hands: Frozen boundary hands containing stable card orders.

    Returns:
        The boundary and native actions with their reported verdicts.
    """
    # Read the canonical boundary before mapping its legal choices to live buttons.
    snapshot = report["snapshot"]
    actions = []
    for row in snapshot["actions"]:
        if not row["legal"]:
            continue
        action = describe_action(
            row["action_id"], actor=snapshot["observer_seat"], hands=hands
        )
        actions.append(
            {
                **action,
                "follows": row["follows"],
                "violations": row["violations"],
            }
        )
    return {"boundary": snapshot["boundary"], "actions": actions}
