#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/search.sh SUBSTR
  scripts/search.sh /path/to/dir

Searches for directories whose path contains SUBSTR on nodes f1..f13 via SSH.
You can pass a full path (exact match) or a substring like a date (e.g. 2026-02-15).

Environment variables:
  NODES              Space-separated list of nodes (default: f1 f2 ... f13)
  SSH_CONNECT_TIMEOUT  SSH ConnectTimeout seconds (default: 3)
  SEARCH_ROOT        Root directory on each node for substring search (default: /home/shashank/src/obl/obl_train)

Examples:
  scripts/search.sh 2026-02-15
  scripts/search.sh /home/shashank/src/obl/obl_train/outputs/2026-02-15/10-16-15
  NODES="f1 f2 f7" scripts/search.sh outputs/2026-02-15
EOF
}

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

SUBSTR="$1"

if [[ -z "${NODES:-}" ]]; then
  # default f1..f13
  NODES="$(printf "f%s " {1..13})"
fi

SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-3}"
SEARCH_ROOT="${SEARCH_ROOT:-/home/shashank/src/obl/obl_train}"

printf "Searching for directories containing: %s\n" "$SUBSTR"
printf "Search root on each node: %s\n" "$SEARCH_ROOT"
printf "Nodes: %s\n\n" "$NODES"

overall_rc=0

for node in $NODES; do
  # Substring search: find -type d -path "*SUBSTR*" under SEARCH_ROOT.
  # If SUBSTR looks like an absolute path, first check exact match; else do substring search.
  if out="$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_CONNECT_TIMEOUT" "$node" \
    "SUBSTR=$(printf %q "$SUBSTR") SEARCH_ROOT=$(printf %q "$SEARCH_ROOT")
     if [[ -d \"\$SUBSTR\" ]]; then
       echo \"FOUND:\"
       echo \"\$SUBSTR\"
     else
       echo \"FOUND:\"
       find \"\$SEARCH_ROOT\" -type d -path \"*\${SUBSTR}*\" 2>/dev/null || true
     fi" 2>/dev/null)"; then
    # First line is "FOUND:"; rest are paths. If no paths after FOUND:, nothing matched.
    matches="$(echo "$out" | sed -n '2,$p' | grep -v '^$' || true)"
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
