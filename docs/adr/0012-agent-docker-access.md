---
status: superseded
superseded_by: "0033"
---

# Agent Docker Access

The retired worker environment used a private socket per agent to reach the
host Docker daemon. [ADR 0033](0033-retire-the-agent-runner.md) retires the
worker environment and its socket bridge.
