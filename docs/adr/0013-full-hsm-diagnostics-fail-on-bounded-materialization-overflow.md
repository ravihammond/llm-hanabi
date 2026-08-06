---
status: superseded
superseded_by: "0023"
---

# Full HSM Diagnostics Fail on Bounded Materialization Overflow

ADR 0023 removes full-diagnostic materialization from the supported H-Group
runtime. The bounds below describe the superseded implementation and impose no
contract on either retained pathway.

Full HSM diagnostics use an operational device contract of at most 96 distinct
semantic diagnoses and 512 exact Physical Guard clauses per diagnosis; these
are explicit materialization bounds, not a proof that the semantic space can
never be larger. The diagnosis bound includes distinct correlated Card Note
identity projections as well as Convention Applications. If exact evaluation
exceeds either bound, it returns one complete typed capacity failure and
publishes no partial diagnosis set. Cache capacity and active-work-window
settings may change execution cost but must never prune, rank, merge, or
otherwise change the exact result, and any change to a correctness-bearing
materialization bound requires a new executable and capacity-manifest
identity.
