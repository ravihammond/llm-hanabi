FROM node:22-slim

ARG UID
ARG MYUSER

# Create non-root user matching host UID
RUN useradd -u $UID --create-home ${MYUSER}

WORKDIR /home/${MYUSER}/hanabi-bot

# Copy package files and install dependencies
COPY --chown=${MYUSER} third_party/willflame-bot/package.json third_party/willflame-bot/package-lock.json ./
RUN npm ci

# Copy the rest of the bot source
COPY --chown=${MYUSER} third_party/willflame-bot/ .

USER ${MYUSER}
