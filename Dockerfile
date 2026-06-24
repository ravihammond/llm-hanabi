# ====================================
# base layer – shared by every later stage
FROM ghcr.io/astral-sh/uv:python3.11-bookworm AS base
ARG UID
ARG MYUSER
ARG USE_CUDA=false

RUN apt-get update \
 && apt-get install -y --no-install-recommends git tmux \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -u $UID --create-home ${MYUSER}

WORKDIR /home/${MYUSER}/

ENV PATH="/home/${MYUSER}/.local/bin:${PATH}" \
    UV_PROJECT_ENVIRONMENT=/opt/llm-hanabi/.venv \
    UV_LINK_MODE=copy \
    USE_CUDA=${USE_CUDA}


# ====================================
# runtime image used for project
FROM base AS runtime
USER root

WORKDIR /home/${MYUSER}

COPY --chown=root pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY --chown=root . .
RUN uv sync --frozen \
  && rm -rf /root/.cache/uv

# jax/tf memory-management tweaks
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    TF_FORCE_GPU_ALLOW_GROWTH=true

RUN git config --global --add safe.directory /home/${MYUSER}

USER ${MYUSER}
