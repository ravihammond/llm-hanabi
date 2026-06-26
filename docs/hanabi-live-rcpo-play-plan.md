# Plan: Play Local-Human vs RCPO Bot in the Real Hanabi.live UI

Outcome of a `grill-with-docs` session. Goal: make four `hanabi-live play` configs work 100% on a local Mac, using the **real Hanabi.live UI** (a fork) as the authoritative engine, with the **RCPO model** as the bot. Glossary terms are defined in `CONTEXT.md`; cross-cutting decisions are in `docs/adr/` (notably 0046–0049).

## Target configs

All four are 2-player `single_game`, bot = the RCPO model. The `players` entry uses `model.path` to point at the **folder** containing the checkpoint; the bot defaults to `IPPO_2P_seed_0.safetensors` and reads architecture + conventions from that folder's `config.yaml`.

RCPO model folder: `src/obl/obl_train/outputs/2026-06-16/06-16-12` (train `config.yaml` has `CONSTRAINT_CONTROLLER: rcpo`).

| Config | Human | Seed | Browser behavior |
|---|---|---|---|
| `single_game_local_human_local_model_bot.yaml` | local | omitted (generated each run) | auto-opens local browser, seated |
| `single_game_local_human_local_model_bot_seeded.yaml` | local | fixed | auto-opens local browser, seated |
| `single_game_remote_human_local_model_bot.yaml` | remote | omitted (generated each run) | prints public `trycloudflare.com` URL; host plays no seat |
| `single_game_remote_human_local_model_bot_seeded.yaml` | remote | fixed | prints public URL; host plays no seat |

## Architecture

- **Authority:** JAXMARL resolves the Seeded Initial Layout (Deck Order + Seat Order) and that exact deck/seat is injected into Hanabi.live; Hanabi.live never reshuffles. Hanabi.live is authoritative during play. (PRD #36; ADR-0001/0002.)
- **Containerized UI stack (Docker Compose):** Hanabi.live fork (Go server + TS client) + Postgres + `cloudflared`. The user installs nothing but Docker.
- **Host via `uv` (unchanged):** the `hanabi-live` CLI and the RCPO bot subprocess (JAX inference). PRD-faithful.
- **Bot brain:** a JAXMARL Bot Game Mirror seeded with the injected deck, advanced by Canonical Public Events; actions chosen via the exact eval path (greedy, no harness knob). ADR-0049/0016.
- **Remote exposure:** Cloudflare Quick Tunnel over only the UI port; control API stays localhost. ADR-0046.
- **Seating:** research magic-join endpoint auto-provisions a guest seat, no lobby/login. ADR-0047.
- **Start:** research tables auto-start when all seats fill. ADR-0048.

## The two repos

- `ravihammond/llm-hanabi` (this repo): orchestration, bot, configs.
- `ravihammond/hanabi-live` (fork): the UI/server changes, vendored as a submodule at `third_party/hanabi-live`.

Fork changes needed: (a) localhost-only research control API that creates a table from an injected Deck Order + Seat Order with validation; (b) research magic-join guest seating; (c) research-mode auto-start when full; (d) research-mode setting to trust the `trycloudflare.com` WS origin/host.

## Delete / keep / rebuild

- **Delete:** `proxy_eval/web_game.py` + `static/game.html`; the FastAPI emulation server from `src/hanabi_live/control_api.py` while keeping a thin client wrapper; the synthetic `_drive_acceptance_smoke_game` path; the replay-inspection HTML; `src/hanabi_live/ngrok.py` + its test + `docs/hanabi-live-ngrok-smoke.md`.
- **Keep / reuse:** inference primitives in `proxy_eval/manual_game.py` (`RLConvPolicy`, `build_policy_from_cfg`, `get_action_encoding`, `init_hidden`) and `sample_crossplay.py`; plus `config.py`, `layout.py` / `adapters/jaxmarl_layout.py`, `bot_protocol.py`, `doctor.py`, `replay.py`.
- **Rebuild:** `cli.py` and `stack.py` around the real fork + new Compose.

## Build stages (de-risk first)

0. Prove the JAXMARL deck/seat ↔ Hanabi.live deck-JSON mapping and the mirror stays in sync over a full scripted game.
1. Fork + vendor Hanabi.live; new Compose (server + Postgres + cloudflared) gets a vanilla game playable in the browser.
2. Fork: deck/seat injection control API + validation.
3. Fork: magic-join guest seating, research-mode auto-start, tunnel-host WS trust.
4. RCPO bot WS client reusing the eval inference path against the Bot Game Mirror.
5. CLI orchestration: resolve layout → inject table → start bot → open browser (local) / print tunnel URL (remote) → save replay on completion → tear down bot + tunnel.

## Verification bar

1. **Automated (must pass):** layout resolution; control-API deck-injection contract (valid/invalid); bot-bridge protocol; eval-parity (bot action == eval action for an obs); parsing of all 4 configs; cloudflared URL extraction.
2. **Automated Playwright smoke (local single_game):** browser opens magic URL → auto-start → bot takes a turn → scripted human move accepted → game completes → replay written.
3. **Automated tunnel check (remote):** cloudflared comes up, URL reachable, WS handshake succeeds through the tunnel (real remote-human play verified by hand).
4. **Final acceptance (Ravi):** run all 4 configs locally; they just work.

## Out of scope for this task (adjacent)

- Stripping Poetry → uv repo-wide (planned separately).
- Reusing the root `Dockerfile` for model running.
- ngrok in any form (removed; PRD #36 to be edited to drop it).
