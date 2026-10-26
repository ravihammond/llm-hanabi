---
status: accepted
---

# Live Model Bots Preserve Evaluation Semantics

Live model bots reuse the same action-selection path as offline evaluation, and bot startup failures, timeouts, invalid actions, mirror mismatches, or unexpected runtime exits fail the session while preserving diagnostic artifacts. The orchestrator does not silently substitute random actions or restart a stateful bot because either response could change policy behavior or corrupt research evidence while appearing successful.
