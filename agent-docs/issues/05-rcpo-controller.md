## Parent

Parent: #6

## What to build

Add the RCPO/PPO-Lagrangian adaptive controller. The controller should update a single lambda from the selected normalized objective, target 1, and configured RCPO learning rate. It should clamp adaptive lambda values into the configured range.

Fixed-lambda behavior must remain unchanged.

## Acceptance criteria

- [ ] The controller supports an `rcpo` method.
- [ ] RCPO updates lambda from selected objective error relative to target 1.
- [ ] RCPO uses the configured learning rate.
- [ ] RCPO clamps lambda to `[0, max lambda]` after updates.
- [ ] Controller state is stored outside model parameters.
- [ ] Logs include selected objective, error, lambda before or after update, and controller method.
- [ ] Fixed-lambda mode remains exact and does not update from objective metrics.
- [ ] Targeted tests cover RCPO increase, decrease, and clamp behavior.

## Blocked by

- #10
