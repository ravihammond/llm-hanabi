#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/search.sh PATH

Searches for directories whose path contains PATH on nodes f1..f13 via SSH.
PATH can be a substring like a date or a full/partial path.

Environment variables:
  NODES                Space-separated list of nodes (default: f1 f2 ... f13)
  SSH_CONNECT_TIMEOUT  SSH ConnectTimeout seconds (default: 3)
  SEARCH_ROOT          Root directory on each node to search under
                       (default: /homes/80/shashank)

Examples:
  scripts/search.sh 2026-02-23
  scripts/search.sh outputs/2026-02-23/10-16-15
  NODES="f1 f2 f7" scripts/search.sh outputs/2026-02-23
EOF
}

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

PATH_ARG="$1"
NODES="${NODES:-f1 f2 f3 f4 f5 f6 f8 f9 f10 f11 f13}"
SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-3}"
SEARCH_ROOT="${SEARCH_ROOT:-/homes/80/shashank}"

printf "Searching for: %s\n" "$PATH_ARG"
printf "Search root:   %s\n" "$SEARCH_ROOT"
printf "Nodes:         %s\n\n" "$NODES"

overall_rc=0

for node in $NODES; do
  if matches="$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_CONNECT_TIMEOUT" "$node" \
    "find '$SEARCH_ROOT' -type d -path '*${PATH_ARG}*' 2>/dev/null || true" 2>/dev/null)"; then
    if [[ -n "$matches" ]]; then
      printf "%-4s  FOUND\n" "$node"
      echo "$matches" | sed "s/^/     /"
    else
      printf "%-4s  (no match)\n" "$node"
      overall_rc=1
    fi
  else
    printf "%-4s  ERROR   ssh failed\n" "$node"
    overall_rc=1
  fi
done

exit "$overall_rc"
