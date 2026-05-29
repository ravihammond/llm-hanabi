FROM ghcr.io/astral-sh/uv:0.9.16 AS uv

FROM node:22-bookworm

ARG AGENT_UID=1000
ARG AGENT_GID=1000

COPY --from=uv /uv /uvx /bin/

RUN apt-get update && apt-get install -y \
  ca-certificates \
  curl \
  git \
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

RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
  && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | tee /etc/apt/sources.list.d/github-cli.list > /dev/null \
  && apt-get update \
  && apt-get install -y gh \
  && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
  if id node >/dev/null 2>&1; then userdel --remove node; fi; \
  if getent group node >/dev/null; then groupdel node; fi; \
  groupadd --gid "${AGENT_GID}" --non-unique agent; \
  useradd --uid "${AGENT_UID}" --non-unique --gid "${AGENT_GID}" --create-home --home-dir /home/agent --shell /bin/bash agent; \
  mkdir -p /home/agent/.codex /home/agent/.config /home/agent/workspace; \
  chown -R agent:agent /home/agent

RUN npm install -g @openai/codex \
  && uv python install 3.11

ENV CODEX_HOME=/home/agent/.codex

USER ${AGENT_UID}:${AGENT_GID}
WORKDIR /home/agent/workspace

ENTRYPOINT ["sleep", "infinity"]
