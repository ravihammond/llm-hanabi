ARG NODE_MAJOR=22
ARG POSTGRES_MAJOR=12

FROM ghcr.io/astral-sh/uv:python3.11-bookworm AS uv-python
FROM node:${NODE_MAJOR}-bookworm AS node
FROM postgres:${POSTGRES_MAJOR}-bookworm

ARG GO_VERSION=1.17.13
ARG NODE_MAJOR=22
ARG POSTGRES_MAJOR=12
ARG PLAYWRIGHT_VERSION=1.49.1

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    gnupg \
    jq \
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
    pkg-config \
    xz-utils \
  && rm -rf /var/lib/apt/lists/*

COPY --from=uv-python /usr/local /usr/local
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules

RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
  && ln -sf ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
  && ln -sf ../lib/node_modules/corepack/dist/corepack.js /usr/local/bin/corepack

RUN set -eux; \
  arch="$(dpkg --print-architecture)"; \
  case "$arch" in \
    amd64) go_arch="amd64" ;; \
    arm64) go_arch="arm64" ;; \
    *) echo "unsupported architecture: $arch" >&2; exit 1 ;; \
  esac; \
  curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-${go_arch}.tar.gz" -o /tmp/go.tgz; \
  tar -C /usr/local -xzf /tmp/go.tgz; \
  rm /tmp/go.tgz

ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

RUN npm install -g playwright@${PLAYWRIGHT_VERSION} \
  && playwright install --with-deps chromium \
  && npm cache clean --force \
  && chmod -R a+rX /ms-playwright

RUN mkdir -p /tmp/postgres-data /var/run/postgresql \
  && chmod 1777 /tmp/postgres-data /var/run/postgresql

ENV PATH="/usr/local/go/bin:/usr/lib/postgresql/${POSTGRES_MAJOR}/bin:${PATH}" \
    UV_LINK_MODE=copy \
    PGDATA=/tmp/postgres-data/data \
    JAX_PLATFORMS=cpu \
    MUJOCO_GL=osmesa \
    PYGAME_HIDE_SUPPORT_PROMPT=1 \
    WANDB_MODE=disabled

ENTRYPOINT []
CMD ["/bin/bash"]
