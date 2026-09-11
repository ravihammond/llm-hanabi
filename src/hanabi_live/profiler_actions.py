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
    actions = []
    for row in report["actions"]:
        action = describe_action(
            row["action_id"], actor=report["acting_seat"], hands=hands
        )
        actions.append(
            {
                **action,
                "follows": row["follows"],
                "violations": row["violations"],
            }
        )
    return {"boundary": report["turn"], "actions": actions}
