---
status: superseded by ADR-0067
---

# Ngrok Agent SDK Was Used for Remote Exposure

Remote-human play briefly used an ngrok Agent SDK listener owned by the Python CLI because it offered generated HTTPS and WebSocket endpoints without a separate tunnel process. The mandatory account token and first-run setup made research sessions less self-contained, so ADR-0067 replaced it with a containerized Cloudflare Quick Tunnel. The participant-only exposure and session lifecycle constraints survived the provider change.
