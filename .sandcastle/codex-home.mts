/**
 * Shell command run inside an agent sandbox before Codex starts.
 *
 * It populates the agent's Codex home (`/home/agent/.codex`) from the read-only
 * host mount (`/home/agent/.codex-host`), fixes permissions where possible, and
 * fails fast if required auth/config files are absent.
 */
export const PREPARE_CODEX_HOME_COMMAND =
  'set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e "/home/agent/.codex-host/$item" ]; then cp -R "/home/agent/.codex-host/$item" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml';
