## Parent

Parent: #6

## What to build

Aggregate and log constraint metrics at the decision level rather than over duplicated team reward rows. The wrapper should expose an acting-player info field. The training loops should use that field, together with the pre-transition done mask, to count one decision per environment step.

Always compute and log the global normalized rate, conditional normalized rate, balanced max, selected objective, objective error, lambda, and resolver diagnostics.

## Acceptance criteria

- [ ] The wrapper exposes an `is_acting_player` diagnostic with exactly one active row per environment step.
- [ ] Controller aggregation uses acting-player rows and excludes rows whose pre-transition done flag is active.
- [ ] `T` counts actual decisions, not duplicated player reward rows.
- [ ] `O` counts acting decisions where compatible or violating actions were available.
- [ ] `V` sums count-only raw explicit-violation cost on acting decisions.
- [ ] Global normalized rate, conditional normalized rate, and balanced max are always computed.
- [ ] The selected objective is selected from global rate, conditional rate, or balanced max.
- [ ] Logs include selected objective, objective error, lambda, raw counts, and resolver diagnostics.
- [ ] Tests verify decision-level aggregation does not double-count two-player reward rows.

## Blocked by

- #9
