FROM ghcr.io/astral-sh/uv:0.9.16 AS uv

FROM node:22-bookworm

COPY --from=uv /uv /uvx /bin/

# Install system dependencies
RUN apt-get update && apt-get install -y \
  ca-certificates \
  git \
  curl \
  jq \
  build-essential \
  pkg-config \
  python3-dev \
  libegl1 \
  libfontconfig1 \
  libfreetype6 \
  libgl1 \
  libglib2.0-0 \
  libglx-mesa0 \
  libice6 \
  libosmesa6 \
  libsm6 \
  libx11-6 \
  libxcursor1 \
  libxext6 \
  libxi6 \
  libxinerama1 \
  libxrandr2 \
  libxrender1 \
  libxxf86vm1 \
  && rm -rf /var/lib/apt/lists/*

# Install GitHub CLI
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
  && apt-get update && apt-get install -y gh \
  && rm -rf /var/lib/apt/lists/*

# Build-args for UID/GID alignment: sandcastle docker build-image
# defaults these to the host user's UID/GID so image-built files
# and bind-mounted files share an owner without runtime chown.
ARG AGENT_UID=1000
ARG AGENT_GID=1000

# Rename the base image's "node" user to "agent" and align UID/GID.
RUN groupmod -o -g $AGENT_GID node && usermod -o -u $AGENT_UID -g $AGENT_GID -d /home/agent -m -l agent node

# Install Codex CLI (run as root before USER agent)
RUN npm install -g @openai/codex \
  && uv python install 3.11 \
  && ln -sf /usr/bin/python3.11 /usr/local/bin/python

ENV CODEX_HOME=/home/agent/.codex
ENV JAX_PLATFORMS=cpu
ENV MUJOCO_GL=osmesa
ENV PYGAME_HIDE_SUPPORT_PROMPT=1
ENV WANDB_MODE=disabled

USER ${AGENT_UID}:${AGENT_GID}

WORKDIR /home/agent

# In worktree sandbox mode, Sandcastle bind-mounts the git worktree at /home/agent/workspace
# and overrides the working directory to /home/agent/workspace at container start.
# Structure your Dockerfile so that /home/agent/workspace can serve as the project root.
ENTRYPOINT ["sleep", "infinity"]
