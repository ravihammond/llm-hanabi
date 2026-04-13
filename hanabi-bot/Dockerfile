FROM node:22-slim

ARG UID
ARG MYUSER

# Create non-root user matching host UID
RUN useradd -u $UID --create-home ${MYUSER}

WORKDIR /home/${MYUSER}/hanabi-bot

# Copy package files and install dependencies
COPY --chown=${MYUSER} src/obl/obl_train/hanabi-bot/package.json src/obl/obl_train/hanabi-bot/package-lock.json ./
RUN npm install

# Copy the rest of the bot source
COPY --chown=${MYUSER} src/obl/obl_train/hanabi-bot/ .

USER ${MYUSER}

EXPOSE 8765
CMD ["node", "--experimental-strip-types", "src/server.js"]
