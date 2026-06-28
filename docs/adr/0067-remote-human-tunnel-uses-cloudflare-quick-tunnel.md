# Remote Human Tunnel Uses Cloudflare Quick Tunnel

Remote-human play exposes only the Hanabi.live UI through a session-scoped Cloudflare Quick Tunnel, replacing the retired token-prompt tunnel setup. The active tunnel manager lives at `src/hanabi_live/cloudflare.py` so the migration can restore and modernize the earlier committed Cloudflare implementation instead of inheriting an aborted host-installed `cloudflared` attempt.

The tunnel is Docker Compose-only: the CLI starts and stops a `cloudflared` sidecar in the Hanabi.live Compose stack and does not ask users to install a host `cloudflared` binary.

Cloudflare Quick Tunnel is the only active provider. The CLI does not retain retired provider-selection or fallback behavior.

Historical retired-provider references are not kept as active project documentation or tests. Existing ADRs, docs, and tests that describe retired tunnel providers should be deleted or rewritten during the migration rather than preserved as current guidance.
