FROM nvcr.io/nvidia/jax:24.10-py3

# Create a non-root user
ARG UID
ARG MYUSER
RUN useradd -u $UID --create-home ${MYUSER}

# Switch to the non-root user to set up the workspace
USER ${MYUSER}
WORKDIR /home/${MYUSER}/
COPY --chown=${MYUSER} --chmod=765 . .

# Switch back to root for installation steps
USER root

# Install required system packages
RUN apt-get update && apt-get install -y tmux

# --- START CRUCIAL DEBUGGING for the failing RUN step ---
# This RUN step is separate from your previous ls, ensuring it's in the same context as poetry install
RUN echo "--- Debugging Poetry Install Step ---" && \
    echo "Current directory (should be /home/${MYUSER}/):" && \
    pwd && \
    echo "Listing current directory contents:" && \
    ls -lA . && \
    echo "Content of pyproject.toml that Poetry will use:" && \
    cat pyproject.toml && \
    echo "--- End of pyproject.toml content ---"
# --- END CRUCIAL DEBUGGING ---

# Install Poetry and configure it to install globally
RUN pip install poetry \
 && poetry config virtualenvs.create false \
 && poetry install --no-interaction --no-ansi

# Switch back to the non-root user
USER ${MYUSER}

# Set environment variables for JAX/TensorFlow (non-secret settings)
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
ENV TF_FORCE_GPU_ALLOW_GROWTH=true

# Configure git safe directory
RUN git config --global --add safe.directory /home/${MYUSER}

