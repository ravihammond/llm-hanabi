FROM test-base

# Install GitHub CLI
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | gpg --dearmor -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
  && apt-get update && apt-get install -y --no-install-recommends gh \
  && rm -rf /var/lib/apt/lists/*

# Install Docker client tooling. Docker-capable mode talks to the host daemon
# through a per-agent socket shim declared by Compose.
RUN set -eux; \
  apt-get update; \
  apt-get install -y --no-install-recommends ca-certificates curl gnupg; \
  install -m 0755 -d /etc/apt/keyrings; \
  curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc; \
  chmod a+r /etc/apt/keyrings/docker.asc; \
  . /etc/os-release; \
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian ${VERSION_CODENAME} stable" > /etc/apt/sources.list.d/docker.list; \
  apt-get update; \
  apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin; \
  rm -rf /var/lib/apt/lists/*

COPY .sandcastle/docker-socket-shim.mjs /usr/local/lib/sandcastle-docker-socket-shim.mjs
COPY .sandcastle/codex-native-launcher /usr/local/lib/sandcastle-codex-native-launcher
COPY .sandcastle/sandcastle-agent-start /usr/local/bin/sandcastle-agent-start
RUN chmod 0755 /usr/local/bin/sandcastle-agent-start

# Build-args for UID/GID alignment: sandcastle docker build-image
# defaults these to the host user's UID/GID so image-built files
# and bind-mounted files share an owner without runtime chown.
ARG AGENT_UID=1000
ARG AGENT_GID=1000

RUN set -eux; \
  if ! getent group "${AGENT_GID}" > /dev/null; then \
    groupadd --gid "${AGENT_GID}" agent; \
  fi; \
  useradd --uid "${AGENT_UID}" --gid "${AGENT_GID}" --create-home --shell /bin/bash agent; \
  mkdir -p /home/agent/.codex; \
  mkdir -p /run/sandcastle; \
  chown -R "${AGENT_UID}:${AGENT_GID}" /home/agent/.codex /run/sandcastle

# Preserve this affected release so a repeated ARM64 fault produces a useful
# native core instead of a later Node-launcher core under the shared filename.
RUN npm install -g @openai/codex@0.144.5 \
  && mv /usr/local/bin/codex /usr/local/bin/codex-node-launcher \
  && install -m 0755 /usr/local/lib/sandcastle-codex-native-launcher /usr/local/bin/codex \
  && npm cache clean --force

ENV CODEX_HOME=/home/agent/.codex

USER ${AGENT_UID}:${AGENT_GID}

WORKDIR /home/agent

# In worktree sandbox mode, Sandcastle bind-mounts the git worktree and
# overrides the working directory at container start. Host-daemon Docker mode
# mounts that worktree at the same absolute host path inside the agent.
# Keep this as CMD so Compose or Docker callers can override it without appending arguments.
CMD ["sleep", "infinity"]
