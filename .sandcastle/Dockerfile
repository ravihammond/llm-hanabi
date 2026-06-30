FROM test-base

# Install GitHub CLI
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | gpg --dearmor -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
  && apt-get update && apt-get install -y --no-install-recommends gh \
  && rm -rf /var/lib/apt/lists/*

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
  chown -R "${AGENT_UID}:${AGENT_GID}" /home/agent/.codex

# Install Codex CLI (run as root before USER agent)
RUN npm install -g @openai/codex \
  && npm cache clean --force

ENV CODEX_HOME=/home/agent/.codex
ENV UV_PROJECT_ENVIRONMENT=/home/agent/.cache/llm-hanabi/venv \
  UV_CACHE_DIR=/home/agent/.cache/uv

USER ${AGENT_UID}:${AGENT_GID}

WORKDIR /home/agent

COPY --chown=${AGENT_UID}:${AGENT_GID} pyproject.toml uv.lock README.md LICENSE /tmp/llm-hanabi/
RUN cd /tmp/llm-hanabi \
  && uv sync --locked --no-install-project \
  && rm -rf /tmp/llm-hanabi

USER root
RUN chown -R "${AGENT_UID}:${AGENT_GID}" /home/agent/.cache
USER ${AGENT_UID}:${AGENT_GID}

# In worktree sandbox mode, Sandcastle bind-mounts the git worktree at /home/agent/workspace
# and overrides the working directory to /home/agent/workspace at container start.
# Structure your Dockerfile so that /home/agent/workspace can serve as the project root.
ENTRYPOINT ["sleep", "infinity"]
