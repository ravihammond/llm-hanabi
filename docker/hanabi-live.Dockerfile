ARG NODE_MAJOR=22

FROM postgres:12 AS postgres

COPY third_party/hanabi-live/install/database_schema.sql /docker-entrypoint-initdb.d/init.sql

ENV POSTGRES_USER hanabiuser
ENV POSTGRES_DB hanabi

FROM node:${NODE_MAJOR}-bookworm AS client

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

# Install dependencies before source and revision inputs so local edits reuse them.
COPY third_party/hanabi-live/package.json third_party/hanabi-live/package-lock.json third_party/hanabi-live/.npmrc ./
RUN --mount=type=cache,target=/root/.npm \
    npm install --ignore-scripts --no-audit --no-fund

ARG HANABI_LIVE_COMMIT

COPY third_party/hanabi-live/ .
RUN rm -f .git \
    && git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local container build for ${HANABI_LIVE_COMMIT}"

RUN cp .env.example .env \
    && packages/client/build_client.sh \
    && version="$(cat public/js/bundles/version.txt)" \
    && cp "public/js/bundles/main.${version}.min.js" public/js/bundles/main.min.js

FROM golang:1.17-buster AS server-builder

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

COPY third_party/hanabi-live/server/src/go.mod third_party/hanabi-live/server/src/go.sum server/src/
RUN cd server/src && go mod download

ARG HANABI_LIVE_COMMIT

COPY third_party/hanabi-live/ .
RUN rm -f .git \
    && git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local container build for ${HANABI_LIVE_COMMIT}"

RUN --mount=type=cache,target=/root/.cache/go-build \
    cp .env.example .env && server/build_server.sh

FROM debian:bookworm-slim AS server

ENTRYPOINT ["/root/hanabi-live/hanabi-live"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git wget \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

RUN touch .env
COPY third_party/hanabi-live/packages/data packages/data
COPY third_party/hanabi-live/packages/game packages/game
COPY third_party/hanabi-live/misc misc
RUN mkdir -p logs ongoing_tables
COPY --from=client /root/hanabi-live/public public
COPY --from=server-builder /root/hanabi-live/hanabi-live hanabi-live
RUN chmod +x hanabi-live
RUN mkdir -p server/src packages/server/src
COPY third_party/hanabi-live/server/src/views/ server/src/views/
COPY third_party/hanabi-live/packages/server/src/json/ packages/server/src/json/

ARG HANABI_LIVE_COMMIT

RUN git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local runtime metadata for ${HANABI_LIVE_COMMIT}"

# Identity metadata follows runtime layers so source changes preserve their cache.
ARG HANABI_LIVE_SOURCE_FINGERPRINT
LABEL org.opencontainers.image.revision="${HANABI_LIVE_COMMIT}"
LABEL io.llm-hanabi.hanabi-live.source-fingerprint="${HANABI_LIVE_SOURCE_FINGERPRINT}"
