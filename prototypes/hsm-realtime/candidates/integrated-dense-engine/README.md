# Integrated dense-engine research candidate

Status: early integration probe, not a finalist and not qualifying.

This directory composes the independently reviewed physical-frame seam with
the existing HSM plan and propagation code through read-only imports. It does
not monkey-patch or modify production. The first adapter preserves literal,
grounded, Decision, Guard, Source, connection-package, and Cardinality
propagation. It uses the width-4 subset DP from `../frontier-subset-dp/` for
the reviewed ONTIC seam and one bounded augmenting-path solve for width 5–8
historical actor frames. The latter is retained because integration timing
showed it faster than the exact width-8 DP; it is invoked once per frame, not
inside the removed Decision/Semantic-Cell/witness nesting.

The adapter returns an explicit `valid_input` and `frontier_within_bound`; an
integrated caller must reject the specialization if either is false. It also
retains the protected `FrameSolution` shape so later chronological compilation
can compare outputs without changing protected code.

Run the bounded five-player Turn-0 differential checks with:

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-dense-engine/test_frame_solver.py \
  -q
```

These tests are not an end-to-end selected-action comparison. Replay,
convention-plan emission, chronological projection, Sources, Mistaken Action,
license rectangle compilation, hierarchy reduction, retained state, complete
games, and simultaneous-game latency remain outside this first probe.

Measure the protected and adaptive frame-solver components on the same fixed
Turn-0 plan with explicit synchronization:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/integrated-dense-engine/benchmark_frame_solver.py \
  --warmups 5 --repetitions 30
```

Plan construction is deliberately outside this component boundary and is
reported as excluded; the result cannot establish the selected-action gate.

`MEASURED` on the declared Apple M3 CPU/JAX 0.4.33 environment: for the same
five-player seed-0 Turn-0 literal plan, 30 synchronized warmed repetitions gave
the protected frame solver p99/max 9.537/9.549 ms and the adaptive solver
p99/max 0.708/0.712 ms. The adaptive output matched the protected output in
the differential test. Raw samples and compilation/memory data are in
`results/frame-solver.json`. This is a frame component after plan construction,
not the complete selected-action path.

`chronological.py` extends the same substitution through all current and
historical actor-relative literal Knowledge Frames while keeping the protected
replay projection and literal-plan compiler unchanged. Its tests compare every
leaf of the resulting protected-compatible compilation at Turn 0 and after a
three-action trusted five-player prefix. This still precedes convention-plan
emission and selected/historical classification.

`normalizer.py` implements the reviewed current-writer rectangle seam. It
turns direct physical conjunctions and at most one expected-true, five-clause
signed DNF set into at most five four-axis boxes per active license. It rejects
non-null Decisions/Guards/formulas, expected-false or multiple set references,
non-singleton omitted cards, high identity bits, and malformed frontier
geometry. A 10,000-world reduced Cartesian test differentially compares every
row with the protected physical predicate evaluators. Captured emitted-plan
coverage and the remaining scope/capacity certificate are still required.
