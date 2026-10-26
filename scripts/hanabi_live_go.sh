#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
CACHE_DIR="${HANABI_LIVE_GO_CACHE_DIR:-$ROOT_DIR/.local/hanabi-live-go-cache}"
GO_IMAGE="${HANABI_LIVE_GO_IMAGE:-golang:1.17-buster}"

if ! command -v docker >/dev/null 2>&1; then
  echo "error: docker is required when host go is not installed." >&2
  exit 127
fi

case "$PWD" in
  "$ROOT_DIR")
    CONTAINER_WORKDIR="$ROOT_DIR"
    ;;
  "$ROOT_DIR"/*)
    CONTAINER_WORKDIR="$ROOT_DIR/${PWD#"$ROOT_DIR"/}"
    ;;
  *)
    CONTAINER_WORKDIR="$ROOT_DIR"
    ;;
esac

mkdir -p "$CACHE_DIR/go-mod" "$CACHE_DIR/go-build"

docker run \
  --rm \
  --user "$(id -u):$(id -g)" \
  --volume "$ROOT_DIR:$ROOT_DIR" \
  --workdir "$CONTAINER_WORKDIR" \
  --env HOME=/tmp \
  --env "GOMODCACHE=$CACHE_DIR/go-mod" \
  --env "GOCACHE=$CACHE_DIR/go-build" \
  "$GO_IMAGE" \
  go "$@"
