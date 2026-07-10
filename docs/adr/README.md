# Architecture Decision Records

This directory records durable architectural choices whose reversal would be costly, whose rationale is not obvious from the code, and which resulted from a real trade-off. Product behavior, configuration fields, protocol schemas, implementation plans, and operational instructions belong in their respective reference documents.

## Decisions

| ADR | Status | Decision |
| --- | --- | --- |
| [0001](0001-game-authority-is-workflow-specific.md) | Accepted | Game Authority Is Workflow-Specific |
| [0002](0002-jaxmarl-owns-seeded-initial-layout.md) | Accepted | JAXMARL Owns the Seeded Initial Layout |
| [0004](0004-live-play-has-two-session-lifecycles.md) | Accepted | Live Play Has Two Session Lifecycles |
| [0008](0008-research-control-plane-is-local.md) | Accepted | The Research Control Plane Is Local |
| [0015](0015-live-bots-use-a-canonical-event-protocol.md) | Accepted | Live Bots Use a Canonical Event Protocol |
| [0019](0019-replays-store-resolved-seeded-initial-layout.md) | Accepted | Replays Store the Resolved Seeded Initial Layout |
| [0025](0025-live-model-bots-preserve-evaluation-semantics.md) | Accepted | Live Model Bots Preserve Evaluation Semantics |
| [0029](0029-use-pinned-jaxmarl-fork-for-seat-order.md) | Accepted | Use a Pinned JAXMARL Fork for Seat Order |
| [0050](0050-player-runtime-stays-outside-hanabi-live.md) | Accepted | Player Runtime Stays Outside Hanabi.live |
| [0051](0051-willflame-live-clients-are-compose-managed.md) | Accepted | Willflame Live Clients Are Compose-Managed Per Player |
| [0067](0067-remote-human-tunnel-uses-cloudflare-quick-tunnel.md) | Accepted | Remote Human Tunnel Uses Cloudflare Quick Tunnel |
| [0068](0068-docker-capable-sandcastle-used-dind.md) | Superseded by 0069 | Docker-Capable Sandcastle Used Compose-Owned DinD |
| [0069](0069-sandcastle-uses-host-docker-socket-shim.md) | Accepted | Sandcastle Uses Host Docker Through a Per-Agent Socket Shim |
| [0070](0070-ngrok-agent-sdk-was-remote-exposure.md) | Superseded by 0067 | Ngrok Agent SDK Was Used for Remote Exposure |

Numbering is permanent. Deleted or superseded decisions may leave gaps; existing numbers are never reused.

## Related documentation

- [Hanabi.live architecture](../architecture/hanabi-live.md)
- [Hanabi.live CLI](../reference/hanabi-live-cli.md)
- [Hanabi.live configuration](../reference/hanabi-live-config.md)
- [Live bot protocol](../reference/bot-protocol.md)
- [Live-session lifecycle](../hanabi-live-session-lifecycle.md)
- [Sandcastle modes and operations](../sandcastle.md)
