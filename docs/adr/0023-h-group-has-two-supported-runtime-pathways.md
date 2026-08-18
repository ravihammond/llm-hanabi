---
status: superseded
superseded_by: "0024"
---

# H-Group Has Two Supported Runtime Pathways

ADR 0024 supersedes this record because the installed `hsm-profiler` process
now owns two workflows: Boundary Catalogue Inspection and Selected Rollout
Timing. The two-pathway description is historical and is not current
architecture guidance.

This decision originally established selected-action training and read-only
profiler inspection as the only H-Group runtime pathways. It consolidated both
on one canonical semantic engine, removed full diagnostics and selected-action
telemetry sidecars, kept training's `FollowViolation` result narrow, and made
the installed profiler process the sole owner of rich catalogue results.

It superseded ADRs 0013, 0015, 0016, and 0017 and amended ADRs 0018 through
0022. ADR 0024 preserves those removals and narrow external interfaces while
replacing the pathway model with explicit engine, semantic-operation,
workflow, and interface boundaries.
