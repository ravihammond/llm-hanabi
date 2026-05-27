## Parent

Parent: #6

## What to build

Build the v1 resolved convention classifier for 2-player Hanabi. The classifier should use the pre-action environment state plus the environment-legal action mask to classify each executable action as convention-compatible, explicitly convention-violating, or neutral under the configured convention families.

The v1 clue interpretation should use a mutually exclusive main clue union over play, critical save, 2-save, and 5-save only. Prompt is explicitly out of scope. GTP should act as an orthogonal veto over clue compatibility. Chop should act as the discard-rule path, including known-trash-before-chop priority.

## Acceptance criteria

- [ ] The classifier exposes compatible actions, violating actions, followed, not_followed, explicit_violation, convention_available, explicit_violation_available, and opportunity diagnostics.
- [ ] Main clue compatibility is a union over play, critical save, 2-save, and 5-save, so one valid main interpretation prevents false violations from other main clue families.
- [ ] Prompt is not used by the v1 classifier.
- [ ] GTP-compatible clue actions are required when GTP is configured, and GTP-bad clues become explicit violations.
- [ ] Known-trash discard has priority over chop discard: if a legal known-trash discard exists, all other legal discards are explicit violations.
- [ ] If no clue conventions are configured, legal clue actions are neutral.
- [ ] If chop is not configured, legal discard actions are neutral.
- [ ] Followed, not_followed, and explicit_violation are mutually exclusive for the chosen action.
- [ ] Targeted tests cover the resolver behavior without running full training.

## Blocked by

None - can start immediately.
