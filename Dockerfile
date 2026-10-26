# ====================================
# base layer – shared by every later stage
FROM ghcr.io/astral-sh/uv:python3.11-bookworm AS base
ARG UID
ARG MYUSER
ARG USE_CUDA=1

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
RUN if [ "$USE_CUDA" = "0" ] || [ "$USE_CUDA" = "false" ]; then \
      uv sync --frozen --no-install-project; \
    else \
      uv sync --frozen --extra gpu --no-install-project; \
    fi

COPY --chown=root . .
RUN if [ "$USE_CUDA" = "0" ] || [ "$USE_CUDA" = "false" ]; then \
      uv sync --frozen; \
    else \
      uv sync --frozen --extra gpu \
      && "${UV_PROJECT_ENVIRONMENT}/bin/python" -c "import jax, jax_cuda12_plugin"; \
    fi \
  && rm -rf /root/.cache/uv

# jax/tf memory-management tweaks
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    TF_FORCE_GPU_ALLOW_GROWTH=true

RUN git config --global --add safe.directory /home/${MYUSER}

USER ${MYUSER}
