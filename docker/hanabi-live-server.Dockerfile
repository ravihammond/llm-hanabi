FROM node:16-buster AS client

ARG HANABI_LIVE_COMMIT

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

COPY . .
RUN rm -f .git \
    && git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local container build for ${HANABI_LIVE_COMMIT}"

RUN cp .env.example .env && npm install && packages/client/build_client.sh

FROM golang:1.17-buster AS server

ARG HANABI_LIVE_COMMIT

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

COPY . .
RUN rm -f .git \
    && git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local container build for ${HANABI_LIVE_COMMIT}"

RUN cp .env.example .env && server/build_server.sh

FROM alpine

ARG HANABI_LIVE_COMMIT
LABEL org.opencontainers.image.revision="${HANABI_LIVE_COMMIT}"

ENTRYPOINT ["/bin/sh"]

RUN apk update && apk add --no-cache libc6-compat git

RUN mkdir -p /root/hanabi-live
WORKDIR /root/hanabi-live

RUN touch .env
COPY packages/data packages/data
COPY packages/game packages/game
COPY misc misc
RUN mkdir -p logs ongoing_tables
COPY --from=client /root/hanabi-live/public public
COPY --from=server /root/hanabi-live/hanabi-live hanabi-live
RUN chmod +x hanabi-live
RUN mkdir -p server/src
COPY server/src/views/ server/src/views/

RUN git init \
    && git config user.email "hanabi-live-local@example.invalid" \
    && git config user.name "Hanabi Live Local Build" \
    && git add . \
    && git commit --quiet -m "Local runtime metadata for ${HANABI_LIVE_COMMIT}"

CMD ["-c", "/root/hanabi-live/hanabi-live"]
