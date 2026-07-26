---
status: accepted
---

# Full HSM Diagnostics Fail on Bounded Materialization Overflow

Full HSM diagnostics use an operational device contract of at most 32 distinct semantic diagnoses and 32 exact Physical Guard clauses per diagnosis; these are explicit materialization bounds, not a proof that the semantic space can never be larger. If exact evaluation exceeds either bound, it returns one complete typed capacity failure and publishes no partial diagnosis set. Cache capacity and active-work-window settings may change execution cost but must never prune, rank, merge, or otherwise change the exact result, and any change to a correctness-bearing materialization bound requires a new executable and capacity-manifest identity.
