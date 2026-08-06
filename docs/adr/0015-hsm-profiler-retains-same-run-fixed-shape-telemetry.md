---
status: superseded
superseded_by: "0023"
---

# HSM Profiler Retains Same-Run Fixed-Shape Telemetry

ADR 0023 supersedes the selected-action sidecar and the public telemetry shape
described here. Same-solve, bounded profiler telemetry remains authoritative
only through the installed profiler command under ADR 0023.

The selected-action HSM profiler retains a fixed-shape telemetry sidecar from
the same exact evaluation that produces the compact selected-action outcome. It
must not run a second semantic evaluation, switch to full-diagnostic mode, or
stream search events through device callbacks.

The sidecar separates program shape, solver invocations, Mistaken Action
fixed-point work, Decision traversal, physical feasibility, matching, cache
reuse, and Work Arena scheduling. Counts saturate with overflow flags. Aggregate
outer-observer `CardNotes` are included by default as exact Candidate Identity
and convention-reason sets, not probabilities. Individual HSM Diagnosis worlds
and cross-card diagnosis correlations are excluded.

The default report appends aggregate HSM sections to the established timing and
resource report. A bounded per-Decision ledger is available only through
`--hsm-detail decisions`. Exact counters remain pending in live output until
the target computation synchronizes, then become available atomically from the
worker result. Failed evaluations publish no beliefs or classifications;
available counters are labelled partial work telemetry.
