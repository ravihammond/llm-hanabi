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

mode="${1:-}"
STARTUP_COMPLETE=0

usage() {
  echo "usage: $0 {up|api|down} [env-file]" >&2
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command not found: $1" >&2
    return 127
  fi
}

load_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "error: Hanabi.live env file not found: $ENV_FILE" >&2
    exit 1
  fi
  set -a
  # shellcheck source=/dev/null
  source "$ENV_FILE"
  set +a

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

stop_pid() {
  local pid_file="$1"
  local label="$2"
  if ! pid_is_alive "$pid_file"; then
    rm -f "$pid_file"
    return
  fi
  local pid
  pid="$(cat "$pid_file")"
  kill "$pid" >/dev/null 2>&1 || true
  for _ in $(seq 1 40); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      rm -f "$pid_file"
      return
    fi
    sleep 0.25
  done
  echo "warning: force-stopping $label pid $pid" >&2
  kill -9 "$pid" >/dev/null 2>&1 || true
  rm -f "$pid_file"
}

down() {
  stop_pid "$SERVER_PID_FILE" "Hanabi.live server"
  if [[ -d "$PGDATA" ]]; then
    pg_ctl -D "$PGDATA" -m fast stop >/dev/null 2>&1 || true
  fi
  rm -rf "$STATE_DIR"
  rm -rf "$SOCKET_DIR"
  rm -f "$FORK_DIR/.env"
}

start_postgres() {
  require_command initdb
  require_command pg_ctl
  require_command createdb
  require_command psql
  require_command pg_isready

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

build_fork() {
  require_command go
  require_command npm
  mkdir -p "$CACHE_DIR/go-mod" "$CACHE_DIR/go-build"
  export GOMODCACHE="$CACHE_DIR/go-mod"
  export GOCACHE="$CACHE_DIR/go-build"
  if [[ "${HANABI_LIVE_SKIP_CLIENT_BUILD:-0}" != "1" ]]; then
    (cd "$FORK_DIR" && npm install --ignore-scripts)
    "$ROOT_DIR/third_party/hanabi-live/packages/client/build_client.sh"
    prepare_dev_client_bundle
  else
    prepare_client_metadata
  fi
  "$ROOT_DIR/third_party/hanabi-live/server/build_server.sh"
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
  "$ROOT_DIR/third_party/hanabi-live/install/install_database_schema.sh"
}

start_server() {
  mkdir -p "$FORK_DIR/logs" "$FORK_DIR/ongoing_tables" "$LOG_DIR" "$RUN_DIR"
  if pid_is_alive "$SERVER_PID_FILE"; then
    return
  fi
  (
    cd "$FORK_DIR"
    exec "$FORK_DIR/hanabi-live"
  ) > "$LOG_DIR/server.log" 2>&1 &
  echo "$!" > "$SERVER_PID_FILE"
}

health_gate() {
  require_command curl
  local url="http://127.0.0.1:${HANABI_LIVE_PORT}"
  for _ in $(seq 1 120); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "Hanabi.live native stack is ready at $url"
      return
    fi
    if ! pid_is_alive "$SERVER_PID_FILE"; then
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
