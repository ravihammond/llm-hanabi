# Architecture Decision Records

This directory records durable architectural choices whose reversal would be costly, whose rationale is not obvious from the code, and which resulted from a real trade-off. Product behavior, configuration fields, protocol schemas, implementation plans, and operational instructions belong in their respective reference documents.

## Decisions

| ADR | Status | Decision |
| --- | --- | --- |
| [0001](0001-game-authority-is-workflow-specific.md) | Accepted | Game Authority Is Workflow-Specific |
| [0002](0002-jaxmarl-owns-seeded-initial-layout.md) | Accepted | JAXMARL Owns the Seeded Initial Layout |
| [0003](0003-live-play-has-two-session-lifecycles.md) | Accepted | Live Play Has Two Session Lifecycles |
| [0004](0004-research-control-plane-is-local.md) | Accepted | The Research Control Plane Is Local |
| [0005](0005-live-bots-use-a-canonical-event-protocol.md) | Accepted | Live Bots Use a Canonical Event Protocol |
| [0006](0006-replays-store-resolved-seeded-initial-layout.md) | Accepted | Replays Store the Resolved Seeded Initial Layout |
| [0007](0007-live-model-bots-preserve-evaluation-semantics.md) | Accepted | Live Model Bots Preserve Evaluation Semantics |
| [0008](0008-use-pinned-jaxmarl-fork-for-seat-order.md) | Accepted | Use a Pinned JAXMARL Fork for Seat Order |
| [0009](0009-player-runtime-stays-outside-hanabi-live.md) | Accepted | Player Runtime Stays Outside Hanabi.live |
| [0010](0010-willflame-live-clients-are-compose-managed.md) | Accepted | Willflame Live Clients Are Compose-Managed Per Player |
| [0011](0011-remote-human-tunnel-uses-cloudflare-quick-tunnel.md) | Accepted | Remote Human Tunnel Uses Cloudflare Quick Tunnel |
| [0012](0012-sandcastle-uses-host-docker-socket-shim.md) | Accepted | Sandcastle Uses Host Docker Through a Per-Agent Socket Shim |
| [0013](0013-full-hsm-diagnostics-fail-on-bounded-materialization-overflow.md) | Superseded by 0024 | Full HSM Diagnostics Fail on Bounded Materialization Overflow |
| [0014](0014-sandcastle-publishes-git-history-as-a-verified-transaction.md) | Accepted | Sandcastle Publishes Git History as a Verified Transaction |
| [0015](0015-hsm-profiler-retains-same-run-fixed-shape-telemetry.md) | Superseded by 0024 | HSM Profiler Retains Same-Run Fixed-Shape Telemetry |
| [0016](0016-hsm-profiler-explains-the-complete-action-space.md) | Superseded by 0024 | HSM Profiler Explains the Complete Action Space |
| [0017](0017-hsm-profiler-inspects-read-only-boundaries.md) | Superseded by 0024 | HSM Profiler Inspects Read-Only Boundaries |
| [0018](0018-hsm-profiler-factors-the-complete-action-catalogue.md) | Accepted; amended by 0025 | HSM Profiler Factors the Complete-Action Catalogue |
| [0019](0019-hsm-profiler-presents-compact-multi-hand-beliefs.md) | Accepted; amended by 0025 | HSM Profiler Presents Compact Multi-Hand Beliefs |
| [0020](0020-hsm-profiler-presents-compact-action-meanings.md) | Accepted; amended by 0021, 0022, and 0025 | HSM Profiler Presents Compact Action Meanings |
| [0021](0021-hsm-profiler-exposes-play-connections-and-urgent-protection.md) | Accepted; amended by 0022 and 0025 | HSM Profiler Exposes Play Connections and Urgent Protection |
| [0022](0022-hsm-profiler-omits-illegal-actions.md) | Accepted; amended by 0025 | HSM Profiler Omits Illegal Actions |
| [0023](0023-h-group-has-two-supported-runtime-pathways.md) | Superseded by 0024 | H-Group Has Two Supported Runtime Pathways |
| [0024](0024-h-group-supports-three-workflows-through-two-semantic-operations.md) | Superseded by 0025 | H-Group Supports Three Workflows Through Two Semantic Operations |
| [0025](0025-forward-hsm-replaces-replay-and-solve-runtime.md) | Accepted; amended by 0026, 0027, 0031, and 0032 | Forward HSM Replaces Replay-and-Solve Runtime |
| [0026](0026-profiler-retains-forward-explanation-evidence.md) | Accepted; amended by 0029 and 0032 | Profiler Retains Forward Explanation Evidence |
| [0027](0027-hsm-retains-bounded-observer-variants.md) | Accepted; amended by 0028, 0031, and 0032 | HSM Retains Bounded Observer Variants |
| [0028](0028-clue-giver-follow-trusts-conventional-meaning.md) | Accepted; amended by 0029 and 0032 | Clue-Giver Follow Trusts Conventional Meaning |
| [0029](0029-hsm-keeps-convention-support-internal.md) | Accepted; amended by 0031 and 0032 | HSM Keeps Convention Support Internal |
| [0030](0030-live-profiler-commands-share-a-session-worker.md) | Accepted; implementation pending | Live Profiler Commands Share a Session Worker |
| [0031](0031-hsm-forbids-combinatorial-runtime-search.md) | Accepted; amended by 0032 | HSM Forbids Combinatorial Runtime Search |
| [0032](0032-hsm-uses-a-small-jax-convention-tracker.md) | Accepted; implemented | HSM Uses a Small JAX Convention Tracker |

The accepted catalogue is numbered contiguously. When a record is removed, update filenames, cross-references, and this table together.

## Current H-Group documentation

- [Current architecture and rules](0032-hsm-uses-a-small-jax-convention-tracker.md)
- [Work-bound requirement](0031-hsm-forbids-combinatorial-runtime-search.md)
- [Convention documentation](../h-group/overview.md)
- [Benchmark commands and accepted measurements](../../tests/support/hgroup_benchmark/README.md)

Run `uv run hsm-profiler --help` for the installed CLI options.
