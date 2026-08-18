# Selected Rollout Timing

Selected Rollout Timing measures the real selected-action HSM integration over
one through ten complete five-player games. It uses the same
`evaluate_selected_action` operation as selected-action training and never
loads a policy or attributes concurrent duration to an individual game.

Each zero-based Timed Turn brackets the vmapped selected-action HSM with one
ordered start/stop callback pair. Compilation and Game Authority advancement
are outside the measured interval. Active Game Seeds and exact integer
nanosecond duration make each concurrent measurement auditable.

HSM is enabled by default. The static HSM-off setting retains callbacks and the
finite compiled lifecycle and labels its measurements as an instrumentation
floor. Both settings validate the same Preset Game Corpus histories and
terminal facts.

Success reports every Timed Turn, exact total and arithmetic mean, and one
completion record per Game Seed. Failure is atomic: partial timings,
aggregates, and completion arrays are not published as a successful result.
The measurement is an instrumented host-observed concurrent selected-action
HSM makespan, not invisible device-kernel time.
