## Parent

Parent: #6

## What to build

Wire fixed-lambda adaptive constraint shaping through the shared convention reward wrapper and the main training entry points. In adaptive constraint mode, the wrapper should compute count-only explicit-violation cost from the resolved classifier and shape cooperative rewards as environment reward minus lambda times that raw cost.

This slice should prove the end-to-end path before adaptive controller updates are added: the lambda is fixed, the resolver drives reward shaping, diagnostics are emitted, and both real and OBL rollout reward paths use the same wrapper behavior.

## Acceptance criteria

- [ ] Adaptive constraint reward shaping runs through the shared wrapper.
- [ ] Fixed lambda is passed from the main OBL/IPPO training path into the wrapper step.
- [ ] Fixed lambda is passed from the IPPO/HDR path into the wrapper step.
- [ ] The same scalar explicit-violation penalty is applied to both agents' rewards.
- [ ] Real rollouts and OBL fictitious rollouts use the same shaped reward path.
- [ ] Legacy reward-mix mode remains unchanged.
- [ ] Wrapper diagnostics include raw explicit-violation cost and resolver flags.
- [ ] Targeted tests or smoke checks verify fixed-lambda shaping without full training.

## Blocked by

- #7
- #8
