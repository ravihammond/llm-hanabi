---
status: accepted
---

# Remote Human Tunnel Uses Cloudflare Quick Tunnel

Remote-human play exposes only the Hanabi.live UI through a session-scoped Cloudflare Quick Tunnel running `cloudflared` as a Docker Compose sidecar. It starts only when a remote human is rostered, remains stable for the session, is published only after HTTP and WebSocket verification, and never exposes the localhost research control API. Cloudflare was chosen over the previously tried ngrok integration and a host-installed tunnel binary because it requires neither an account token nor a host installation.
