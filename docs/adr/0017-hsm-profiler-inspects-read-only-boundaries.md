---
status: superseded
superseded_by: "0024"
---

# HSM Profiler Inspects Read-Only Boundaries

ADR 0024 supersedes this record while retaining read-only Replay Boundary
inspection as Boundary Catalogue Inspection. ADR 0023 first removed optional
policy proposals, selected-action evaluation sidecars, and the old public
catalogue-result contract.

ADR 0018 preserves this record's read-only boundary contract while
parameterizing it for two through five players and factoring the internal
complete-action calculation by candidate action.

Preset actions are the complete played history of an HSM Profiler Run. The
profiler replays exactly those actions without convention evaluation and then
inspects the resulting Replay Boundary without executing another environment
step. An empty preset therefore inspects Replay Boundary 0 before any action
has been played.

Boundary inspection uses one diagnosis-free complete-action catalogue
evaluation. This evaluation compiles and projects every authority-legal action
without accepting a selected Canonical Action ID and without producing a
selected-action outcome. The catalogue, aggregate HSM Card Notes, and bounded
work telemetry exist independently of policy inference.

No policy is constructed or sampled by default. An explicitly supplied policy
checkpoint may be evaluated once at the unchanged boundary. Its sampled action
is a hypothetical proposal: it is represented separately by
`policy_action_valid` and `policy_action_id`, is labelled
`POLICY WOULD CHOOSE`, and is never passed to the environment or HSM as an
accepted action. `CHOSEN ACTION` is not part of the profiler report contract.

After the catalogue result and unchanged authority state have synchronized,
the profiler materializes a host-side compact rendering snapshot from that
same state. Its authority turn must equal the requested Replay Boundary. This
snapshot does not execute an environment step and raw hands remain outside
`HSMProfileTelemetry`.

This decision amends ADR 0016's policy-selected compact projection and target
turn execution. ADR 0016's complete-action catalogue, fixed-shape same-run
telemetry, diagnosis-free calculation, five-section report hierarchy, and
presentation decisions remain in force. Ordinary training and live
selected-action evaluation are unchanged unless evaluation explicitly opts
into the same-run lightweight performance sidecar; that sidecar does not
change inference, selection, legality, rewards, transitions, or partners and
does not run a second HSM evaluation.
