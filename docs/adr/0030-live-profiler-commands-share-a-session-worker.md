---
status: accepted
---

# Live Profiler Commands Share a Session Worker

Live debugging preserves one interactive shell per turn, each executing the
real installed `hsm-profiler` command. Independent calculation in every command
repeats compilation and prefix traversal, while replacing shells with report
viewers would remove required terminal behavior.

Boundary commands launched inside a live session delegate calculation to one
session-owned profiler worker through a local socket discovered in their child
environment. The worker retains the compiled operations and current forward
state, and serializes calculation. Commands retain terminal presentation and
exit behavior. Without session discovery, the same command runs standalone, so
copied reproduction commands remain independently usable.

The worker is also an independently runnable CLI command. Neither command
depends on the Hanabi.live UI or research control API. Live integration
launches ordinary commands with their connection environment and action
prefixes and displays their terminals. This keeps computation and normal
process failure behavior within the profiler and makes the same worker usable
from external terminals.

Standalone and session execution share profiler initialization, advancement,
inspection, and reporting. The worker preserves ADR 0025's forward HSM and ADR
0026's shared classification evidence; it introduces no additional convention
implementation or rich training interface. Hanabi.live remains the authority
for interactive game actions. Historical reports remain outside `HSMState`.

This decision is accepted. Agreed product behavior, including all-human-only
preset startup and viewed-boundary restart, is recorded in the
[live profiler design](../design/live-hsm-profiler-session.md).
