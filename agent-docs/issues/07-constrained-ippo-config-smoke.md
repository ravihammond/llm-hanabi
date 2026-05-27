## Parent

Parent: #6

## What to build

Add a runnable constrained high-entropy IPPO configuration or documented override path that uses count-only adaptive constraint shaping with the resolved defaults. Include targeted smoke coverage for config composition and the wrapper/controller integration path without running full training.

This slice should make it straightforward to launch the first constrained-RL experiments after the resolver and controllers are in place.

## Acceptance criteria

- [ ] A constrained high-entropy IPPO config or documented override path exists.
- [ ] The config uses the resolved adaptive constraint defaults.
- [ ] The config keeps prompt out of v1.
- [ ] The config uses 2-player Hanabi.
- [ ] The config preserves high-entropy IPPO development settings.
- [ ] Smoke coverage verifies the config composes and passes validation.
- [ ] Smoke coverage exercises the fixed, RCPO, PI, or PID integration path enough to catch wiring errors without full training.
- [ ] Documentation or comments identify full training regression as out of scope for this smoke slice.

## Blocked by

- #11
- #12
