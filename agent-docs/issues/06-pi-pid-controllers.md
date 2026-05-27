## Parent

Parent: #6

## What to build

Add PI and PID Lagrangian controller methods with practical anti-windup and real-measurement derivative handling. PI should use proportional and integral terms only. PID should additionally use derivative feedback computed from consecutive real rollout measurements.

The first controller update must set derivative to zero, record the current selected objective, and mark that a previous measurement exists.

## Acceptance criteria

- [ ] The controller supports `pi` and `pid` methods.
- [ ] PI disables derivative feedback regardless of derivative gain.
- [ ] PID derivative is zero on the first real controller update.
- [ ] PID derivative uses the difference between consecutive real selected-objective measurements after the first update.
- [ ] Integral anti-windup caps the integral based on max lambda, integral gain, and epsilon.
- [ ] If integral gain is zero, the integral term remains unused.
- [ ] Adaptive lambda is clamped to `[0, max lambda]`.
- [ ] Logs include integral, derivative, previous measurement state, lambda raw, lambda clamped, selected objective, and error.
- [ ] Targeted tests cover PI behavior, first PID update, later PID update, and integral anti-windup.

## Blocked by

- #10
