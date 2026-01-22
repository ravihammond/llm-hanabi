# ====================================
# base layer – shared by every later stage
FROM nvcr.io/nvidia/jax:24.10-py3 AS base
ARG UID
ARG MYUSER

# create non-root user that matches the host UID
RUN useradd -u $UID --create-home ${MYUSER}

RUN pip install --no-cache-dir poetry

WORKDIR /home/${MYUSER}/

ENV PATH="/home/${MYUSER}/.local/bin:${PATH}"


# ====================================
# generates poetry.lock if needed
FROM base AS lock
COPY --chown=root . .

# refresh / validate lock file
ENV POETRY_VIRTUALENVS_CREATE=false
RUN poetry check --lock || poetry lock --no-interaction


# ====================================
# exports the poetry.lock back to the host
FROM scratch AS export-lock
ARG MYUSER
COPY --from=lock /home/${MYUSER}/poetry.lock /poetry.lock


# ====================================
# runtime image used for project
FROM base AS runtime
USER root

# RUN apt-get update \
#  && apt-get install -y --no-install-recommends tmux \
#  && rm -rf /var/lib/apt/lists/*

 RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tmux \
      git \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /home/${MYUSER}

# copy the full repository
COPY --chown=root pyproject.toml poetry.lock* ./
COPY --chown=root . .

# install poetry and project dependencies
# USER ${MYUSER}
ENV POETRY_VIRTUALENVS_CREATE=false
RUN poetry install --no-ansi --no-interaction \
  && rm -rf /root/.cache/pypoetry

# jax/tf memory-management tweaks
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    TF_FORCE_GPU_ALLOW_GROWTH=true

RUN git config --global --add safe.directory /home/${MYUSER}

USER ${MYUSER}

