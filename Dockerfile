# ====================================
# Base layer – shared by every later stage
FROM nvcr.io/nvidia/jax:24.10-py3 AS base
ARG UID
ARG MYUSER

# create non-root user that matches the host UID
RUN useradd -u $UID --create-home ${MYUSER}

RUN pip install --no-cache-dir poetry

USER ${MYUSER}
WORKDIR /home/${MYUSER}/

ENV PATH="/home/${MYUSER}/.local/bin:${PATH}"


# ====================================
# Generates poetry.lock if needed
FROM base AS lock
COPY --chown=${MYUSER} . .

# Refresh / validate lock file
ENV POETRY_VIRTUALENVS_IN_PROJECT=true
RUN poetry check --lock || poetry lock --no-interaction


# ====================================
# Exports the poetry.lock back to the host
FROM scratch AS export-lock
ARG MYUSER
COPY --from=lock /home/${MYUSER}/poetry.lock /poetry.lock


# ====================================
# Runtime image used for project
FROM base AS runtime
USER root

# RUN apt-get update && apt-get install -y tmux
RUN apt-get update && apt-get install -y --no-install-recommends tmux \
 && rm -rf /var/lib/apt/lists/*
USER ${MYUSER}
WORKDIR /home/${MYUSER}

# copy the full repository
COPY --chown=${MYUSER} . .
COPY --from=lock /home/${MYUSER}/poetry.lock .

# install Poetry and project dependencies
ENV POETRY_VIRTUALENVS_IN_PROJECT=true
RUN poetry install --no-interaction --no-ansi

# JAX/TF memory-management tweaks
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 \
    TF_FORCE_GPU_ALLOW_GROWTH=true

# Tell git inside the container the bind-mounted repo is safe
RUN git config --global --add safe.directory /home/${MYUSER}
