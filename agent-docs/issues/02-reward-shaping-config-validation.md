## Parent

Parent: #6

## What to build

Add explicit reward shaping configuration and validation. Reward shaping mode should be selected by config, not inferred from whether a lambda argument happens to be present.

The supported v1 modes are legacy reward mix and adaptive constraint shaping. A no-shaping mode may be added if it is straightforward. Adaptive constraint configuration should live under a nested constraint config and must fail fast for invalid combinations before JIT compilation.

## Acceptance criteria

- [ ] A top-level reward shaping mode selects exactly one reward shaping behavior.
- [ ] Legacy reward-mix behavior remains unchanged when the legacy mode is selected.
- [ ] Adaptive constraint mode defines controller method, controller objective, alpha thresholds, epsilon, initial lambda, max lambda, RCPO learning rate, and PI/PID gains.
- [ ] Adaptive constraint mode rejects non-disabled legacy reward mixing.
- [ ] Adaptive constraint mode rejects enabled policy convention injection.
- [ ] Adaptive constraint mode rejects enabled convention action loss masks.
- [ ] Adaptive constraint mode rejects nonzero convention action masking coefficient.
- [ ] Fixed lambda validates `0 <= initial lambda <= max lambda`.
- [ ] The config defaults match the PRD values.
- [ ] Targeted tests cover valid and invalid config combinations.

## Blocked by

None - can start immediately.
