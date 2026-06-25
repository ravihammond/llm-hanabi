#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
FORK_DIR="$ROOT_DIR/third_party/hanabi-live"
STATE_DIR="${HANABI_LIVE_NATIVE_STATE_DIR:-$ROOT_DIR/.local/hanabi-live-native}"
CACHE_DIR="${HANABI_LIVE_NATIVE_CACHE_DIR:-$ROOT_DIR/.local/hanabi-live-native-cache}"
RUN_DIR="$STATE_DIR/run"
PGDATA="$STATE_DIR/postgres"
SOCKET_DIR="${HANABI_LIVE_NATIVE_SOCKET_DIR:-/tmp/hanabi-live-native-socket-${UID:-$(id -u)}}"
LOG_DIR="$STATE_DIR/logs"
SERVER_PID_FILE="$RUN_DIR/server.pid"
POSTGRES_PID_FILE="$RUN_DIR/postgres.pid"
ENV_FILE="${2:-$ROOT_DIR/configs/hanabi_live/hanabi-live.local.env}"
DB_CONTAINER_NAME="${HANABI_LIVE_NATIVE_DB_CONTAINER:-llm-hanabi-native-postgres-${UID:-$(id -u)}}"
GO_IMAGE="${HANABI_LIVE_GO_IMAGE:-golang:1.17-buster}"
POSTGRES_IMAGE="${HANABI_LIVE_POSTGRES_IMAGE:-postgres:12}"

mode="${1:-}"
STARTUP_COMPLETE=0
POSTGRES_BACKEND="host"

usage() {
  echo "usage: $0 {up|api|down} [env-file]" >&2
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command not found: $1" >&2
    return 127
  fi
}

commands_available() {
  local command_name
  for command_name in "$@"; do
    command -v "$command_name" >/dev/null 2>&1 || return 1
  done
}

load_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "error: Hanabi.live env file not found: $ENV_FILE" >&2
    exit 1
  fi
  local inherited_admin_token="${HANABI_LIVE_ADMIN_TOKEN:-}"
  local inherited_localhost_port="${HANABI_LIVE_LOCALHOST_PORT:-}"
  local inherited_fork_localhost_port="${LOCALHOST_PORT:-}"
  set -a
  # shellcheck source=/dev/null
  source "$ENV_FILE"
  set +a

  if [[ -n "$inherited_admin_token" ]]; then
    HANABI_LIVE_ADMIN_TOKEN="$inherited_admin_token"
  fi
  if [[ -n "$inherited_localhost_port" ]]; then
    HANABI_LIVE_LOCALHOST_PORT="$inherited_localhost_port"
  elif [[ -n "$inherited_fork_localhost_port" ]]; then
    HANABI_LIVE_LOCALHOST_PORT="$inherited_fork_localhost_port"
  fi

  export DOMAIN="${DOMAIN:-localhost}"
  export HANABI_LIVE_PORT="${HANABI_LIVE_PORT:-1212}"
  export HANABI_LIVE_LOCALHOST_PORT="${HANABI_LIVE_LOCALHOST_PORT:-${LOCALHOST_PORT:-8081}}"
  export PORT="$HANABI_LIVE_PORT"
  export LOCALHOST_PORT="$HANABI_LIVE_LOCALHOST_PORT"
  export DB_HOST="127.0.0.1"
  export DB_PORT="${HANABI_LIVE_NATIVE_DB_PORT:-${DB_PORT:-5432}}"
  export DB_USER="${DB_USER:-hanabiuser}"
  export DB_PASSWORD="${DB_PASSWORD:-1234567890}"
  export DB_NAME="${DB_NAME:-hanabi}"
  export HANABI_LIVE_ADMIN_TOKEN="${HANABI_LIVE_ADMIN_TOKEN:-local-dev-admin-token}"
}

write_fork_env() {
  cat > "$FORK_DIR/.env" <<EOF
DOMAIN="$DOMAIN"
SESSION_SECRET="$SESSION_SECRET"
PORT="$HANABI_LIVE_PORT"
LOCALHOST_PORT="$HANABI_LIVE_LOCALHOST_PORT"
TLS_CERT_FILE="${TLS_CERT_FILE:-}"
TLS_KEY_FILE="${TLS_KEY_FILE:-}"
DB_HOST="$DB_HOST"
DB_PORT="$DB_PORT"
DB_USER="$DB_USER"
DB_PASSWORD="$DB_PASSWORD"
DB_NAME="$DB_NAME"
DISCORD_TOKEN="${DISCORD_TOKEN:-}"
DISCORD_GUILD_ID="${DISCORD_GUILD_ID:-}"
DISCORD_CHANNEL_SYNC_WITH_LOBBY="${DISCORD_CHANNEL_SYNC_WITH_LOBBY:-}"
DISCORD_CHANNEL_WEBSITE_DEVELOPMENT="${DISCORD_CHANNEL_WEBSITE_DEVELOPMENT:-}"
DISCORD_PING_CREW_ROLE_NAME="${DISCORD_PING_CREW_ROLE_NAME:-}"
DISCORD_TRUSTED_TEACHER_ROLE_NAME="${DISCORD_TRUSTED_TEACHER_ROLE_NAME:-}"
GOOGLE_DRIVE_SERVICE_ACCOUNT_FILENAME="${GOOGLE_DRIVE_SERVICE_ACCOUNT_FILENAME:-}"
GOOGLE_DRIVE_PARENT_DIRECTORY_ID="${GOOGLE_DRIVE_PARENT_DIRECTORY_ID:-}"
HANABI_LIVE_ADMIN_TOKEN="$HANABI_LIVE_ADMIN_TOKEN"
EOF
}

pid_is_alive() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(cat "$pid_file")"
  [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1
}

server_is_alive() {
  pid_is_alive "$SERVER_PID_FILE"
}

stop_pid() {
  local pid_file="$1"
  local label="$2"
  if ! pid_is_alive "$pid_file"; then
    rm -f "$pid_file"
    return
  fi
  local pid
  pid="$(cat "$pid_file")"
  if ! kill "$pid" >/dev/null 2>&1; then
    echo "warning: failed to stop $label pid $pid" >&2
    return 1
  fi
  for _ in $(seq 1 40); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      rm -f "$pid_file"
      return
    fi
    sleep 0.25
  done
  echo "warning: force-stopping $label pid $pid" >&2
  if ! kill -9 "$pid" >/dev/null 2>&1; then
    echo "warning: failed to force-stop $label pid $pid" >&2
    return 1
  fi
  rm -f "$pid_file"
}

stop_orphaned_server_listener() {
  local port="${HANABI_LIVE_PORT:-1212}"
  if [[ -f "$SERVER_PID_FILE" ]] || ! command -v lsof >/dev/null 2>&1; then
    return
  fi

  local pids
  pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -z "$pids" ]]; then
    return
  fi
  local pid
  for pid in $pids; do
    kill "$pid" >/dev/null 2>&1 || {
      echo "warning: failed to stop orphaned Hanabi.live listener pid $pid on port $port" >&2
      return 1
    }
  done
}

down() {
  stop_pid "$SERVER_PID_FILE" "Hanabi.live server"
  stop_orphaned_server_listener
  if [[ -d "$PGDATA" ]]; then
    if command -v pg_ctl >/dev/null 2>&1; then
      pg_ctl -D "$PGDATA" -m fast stop >/dev/null 2>&1 || true
    fi
  fi
  stop_docker_postgres
  rm -rf "$STATE_DIR"
  rm -rf "$SOCKET_DIR"
  rm -f "$FORK_DIR/.env"
}

stop_docker_postgres() {
  if ! command -v docker >/dev/null 2>&1; then
    return
  fi
  if docker container inspect "$DB_CONTAINER_NAME" >/dev/null 2>&1; then
    docker rm -f "$DB_CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
}

start_postgres() {
  if commands_available initdb pg_ctl createdb psql pg_isready; then
    start_host_postgres
  else
    start_docker_postgres
  fi
}

start_host_postgres() {
  POSTGRES_BACKEND="host"
  mkdir -p "$RUN_DIR" "$SOCKET_DIR" "$LOG_DIR"
  if [[ ! -d "$PGDATA/base" ]]; then
    initdb -D "$PGDATA" -U "$DB_USER" --auth=trust > "$LOG_DIR/initdb.log"
    {
      echo "listen_addresses = '127.0.0.1'"
      echo "port = $DB_PORT"
      echo "unix_socket_directories = '$SOCKET_DIR'"
    } >> "$PGDATA/postgresql.conf"
  fi

  if ! pg_ctl -D "$PGDATA" status >/dev/null 2>&1; then
    pg_ctl -D "$PGDATA" -l "$LOG_DIR/postgres.log" start >/dev/null
  fi
  pg_ctl -D "$PGDATA" status | sed -n 's/^pg_ctl: server is running (PID: \([0-9][0-9]*\)).*/\1/p' > "$POSTGRES_PID_FILE" || true

  for _ in $(seq 1 80); do
    if pg_isready -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
  pg_isready -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres >/dev/null
  createdb -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" "$DB_NAME" >/dev/null 2>&1 || true
}

start_docker_postgres() {
  require_command docker

  POSTGRES_BACKEND="docker"
  mkdir -p "$RUN_DIR" "$PGDATA" "$LOG_DIR"
  stop_docker_postgres
  docker run \
    --detach \
    --name "$DB_CONTAINER_NAME" \
    --env "POSTGRES_USER=$DB_USER" \
    --env "POSTGRES_PASSWORD=$DB_PASSWORD" \
    --env "POSTGRES_DB=$DB_NAME" \
    --publish "127.0.0.1:$DB_PORT:5432" \
    --volume "$PGDATA:/var/lib/postgresql/data" \
    "$POSTGRES_IMAGE" >/dev/null

  for _ in $(seq 1 80); do
    if docker exec "$DB_CONTAINER_NAME" pg_isready -h 127.0.0.1 -p 5432 -U "$DB_USER" -d "$DB_NAME" >/dev/null 2>&1; then
      return
    fi
    sleep 0.25
  done
  docker logs "$DB_CONTAINER_NAME" >&2 || true
  echo "error: Docker PostgreSQL did not become ready." >&2
  return 1
}

build_fork() {
  mkdir -p "$CACHE_DIR/go-mod" "$CACHE_DIR/go-build"
  if [[ "${HANABI_LIVE_SKIP_CLIENT_BUILD:-0}" != "1" ]]; then
    require_command npm
    (cd "$FORK_DIR" && npm install --ignore-scripts --omit=dev)
    "$ROOT_DIR/third_party/hanabi-live/packages/client/build_client.sh"
    prepare_dev_client_bundle
  else
    prepare_client_metadata
  fi

  if command -v go >/dev/null 2>&1; then
    export GOMODCACHE="$CACHE_DIR/go-mod"
    export GOCACHE="$CACHE_DIR/go-build"
    "$ROOT_DIR/third_party/hanabi-live/server/build_server.sh"
  else
    build_server_with_docker
  fi
}

prepare_client_metadata() {
  local bundles_dir="$FORK_DIR/public/js/bundles"
  local version
  version="$(git -C "$FORK_DIR" rev-list --count HEAD)"
  mkdir -p "$bundles_dir"
  echo "$version" > "$bundles_dir/version.txt"
  git -C "$FORK_DIR" rev-parse HEAD > "$bundles_dir/git_revision.txt"
  date > "$bundles_dir/date_compiled.txt"
}

prepare_dev_client_bundle() {
  local bundles_dir="$FORK_DIR/public/js/bundles"
  local version
  version="$(<"$bundles_dir/version.txt")"
  if [[ -f "$bundles_dir/main.$version.min.js" ]]; then
    cp "$bundles_dir/main.$version.min.js" "$bundles_dir/main.min.js"
  fi
}

install_schema() {
  if [[ "$POSTGRES_BACKEND" == "docker" ]]; then
    docker exec "$DB_CONTAINER_NAME" \
      createdb \
      --host=127.0.0.1 \
      --port=5432 \
      --username="$DB_USER" \
      "$DB_NAME" >/dev/null 2>&1 || true
    docker exec -i "$DB_CONTAINER_NAME" \
      psql \
      --quiet \
      --variable=ON_ERROR_STOP=1 \
      --host=127.0.0.1 \
      --port=5432 \
      --username="$DB_USER" \
      --dbname="$DB_NAME" \
      < "$ROOT_DIR/third_party/hanabi-live/install/database_schema.sql"
    echo "Successfully installed the database schema."
  else
    "$ROOT_DIR/third_party/hanabi-live/install/install_database_schema.sh"
  fi
}

build_server_with_docker() {
  require_command docker

  local host_goos
  local host_goarch
  case "$(uname -s)" in
    Darwin)
      host_goos="darwin"
      ;;
    Linux)
      host_goos="linux"
      ;;
    *)
      echo "error: unsupported host OS for Docker Go build: $(uname -s)" >&2
      return 1
      ;;
  esac
  case "$(uname -m)" in
    arm64 | aarch64)
      host_goarch="arm64"
      ;;
    x86_64 | amd64)
      host_goarch="amd64"
      ;;
    *)
      echo "error: unsupported host architecture for Docker Go build: $(uname -m)" >&2
      return 1
      ;;
  esac

  docker run \
    --rm \
    --user "$(id -u):$(id -g)" \
    --volume "$ROOT_DIR:$ROOT_DIR" \
    --workdir "$FORK_DIR/server/src" \
    --env HOME=/tmp \
    --env "GOMODCACHE=$CACHE_DIR/go-mod" \
    --env "GOCACHE=$CACHE_DIR/go-build" \
    --env "GOOS=$host_goos" \
    --env "GOARCH=$host_goarch" \
    --env CGO_ENABLED=0 \
    "$GO_IMAGE" \
    go build -o "$FORK_DIR/hanabi-live" .
  echo "Successfully built hanabi-live Golang server with Docker Go for $host_goos/$host_goarch."
}

start_server() {
  mkdir -p "$FORK_DIR/logs" "$FORK_DIR/ongoing_tables" "$LOG_DIR" "$RUN_DIR"
  if pid_is_alive "$SERVER_PID_FILE"; then
    return
  fi
  rm -f "$SERVER_PID_FILE"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$FORK_DIR" "$LOG_DIR/server.log" "$SERVER_PID_FILE" <<'PY'
import os
import sys

fork_dir, log_path, pid_path = sys.argv[1:4]
binary = os.path.join(fork_dir, "hanabi-live")

pid = os.fork()
if pid:
    sys.exit(0)

os.setsid()
pid = os.fork()
if pid:
    with open(pid_path, "w", encoding="utf-8") as handle:
        handle.write(str(pid))
    os._exit(0)

os.chdir(fork_dir)
fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(fd, 1)
os.dup2(fd, 2)
if fd > 2:
    os.close(fd)
os.execv(binary, [binary])
PY
    for _ in $(seq 1 40); do
      [[ -f "$SERVER_PID_FILE" ]] && return
      sleep 0.25
    done
    echo "error: failed to detach Hanabi.live server process." >&2
    return 1
  else
    (
      cd "$FORK_DIR"
      nohup "$FORK_DIR/hanabi-live" > "$LOG_DIR/server.log" 2>&1 &
      echo "$!" > "$SERVER_PID_FILE"
    )
  fi
}

health_gate() {
  require_command curl
  local url="http://127.0.0.1:${HANABI_LIVE_PORT}"
  for _ in $(seq 1 120); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "Hanabi.live native stack is ready at $url"
      return
    fi
    if ! server_is_alive; then
      echo "error: Hanabi.live server exited before health gate passed" >&2
      tail -n 80 "$LOG_DIR/server.log" >&2 || true
      return 1
    fi
    sleep 0.5
  done
  echo "error: Hanabi.live native stack failed health gate: $url" >&2
  tail -n 80 "$LOG_DIR/server.log" >&2 || true
  return 1
}

cleanup_failed_startup() {
  local status=$?
  if [[ "$status" -ne 0 && "$STARTUP_COMPLETE" -eq 0 ]]; then
    echo "error: native startup failed; tearing down" >&2
    down
  fi
  exit "$status"
}

up() {
  load_env
  STARTUP_COMPLETE=0
  trap cleanup_failed_startup EXIT INT TERM
  down
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  write_fork_env
  start_postgres
  install_schema
  build_fork
  start_server
  health_gate
  STARTUP_COMPLETE=1
  trap - EXIT INT TERM
}

case "$mode" in
  up)
    export HANABI_LIVE_SKIP_CLIENT_BUILD=0
    up
    ;;
  api)
    export HANABI_LIVE_SKIP_CLIENT_BUILD=1
    up
    ;;
  down)
    down
    ;;
  *)
    usage
    exit 2
    ;;
esac
