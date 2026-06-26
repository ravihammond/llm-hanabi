# Cloudflare Quick Tunnel Is Remote Exposure

Remote-human play exposes the Hanabi.live UI through an anonymous Cloudflare Quick Tunnel (`cloudflared tunnel --url ...`). We chose this because Quick Tunnels need no account, authtoken, or host install (the user installs nothing but Docker), proxy WebSockets, and print a session-stable random `*.trycloudflare.com` URL, directly serving the "just works locally" bar that account-based tunnel setup blocked.

## Considered Options

- **Account-based tunnel provider** - rejected: requires a per-user account plus authtoken, an extra setup step with no in-repo fallback.
- **Host-installed `cloudflared` binary** - rejected: violates "the user installs nothing in their system."
- **Cloudflare Quick Tunnel as a containerized Compose service** - chosen.

## Consequences

- `cloudflared` runs as a Docker Compose service (official `cloudflare/cloudflared` image), gated behind a `remote` Compose profile so it only starts when the roster has a `location: remote` human. The CLI extracts the public URL from the service logs, verifies HTTP + WebSocket reachability, prints it, and tears it down on game end.
- The tunnel targets **only** the Hanabi.live UI port. The localhost research control API (admin token) is never tunneled, preserving the PRD's "remote users never reach the control API" guarantee without an intermediate public proxy.
- The Hanabi.live fork needs a research-mode setting to trust the `trycloudflare.com` host for WebSocket origin/cookie checks.
- Quick Tunnels are best-effort (occasional latency); acceptable for research play, not a production SLA.
