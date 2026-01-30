#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/search.sh /path/to/dir

Checks whether the given directory exists on nodes f1..f13 via SSH.

Environment variables:
  NODES            Space-separated list of nodes (default: f1 f2 ... f13)
  SSH_CONNECT_TIMEOUT  SSH ConnectTimeout seconds (default: 3)

Examples:
  scripts/search.sh /home/shashank/src/obl/obl_train
  NODES="f1 f2 f7" scripts/search.sh /scratch/mydir
EOF
}

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

DIR_TO_CHECK="$1"

if [[ -z "${NODES:-}" ]]; then
  # default f1..f13
  NODES="$(printf "f%s " {1..13})"
fi

SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-3}"

printf "Checking directory: %s\n" "$DIR_TO_CHECK"
printf "Nodes: %s\n\n" "$NODES"

overall_rc=0

for node in $NODES; do
  # Pass DIR_TO_CHECK via environment to avoid quoting issues.
  if out="$(ssh -o BatchMode=yes -o ConnectTimeout="$SSH_CONNECT_TIMEOUT" "$node" \
    "DIR_TO_CHECK=$(printf %q "$DIR_TO_CHECK") bash -lc 'if [[ -d \"$DIR_TO_CHECK\" ]]; then echo FOUND; else echo MISSING; fi' " 2>/dev/null)"; then
    if [[ "$out" == "FOUND" ]]; then
      printf "%-4s  FOUND   %s\n" "$node" "$DIR_TO_CHECK"
    else
      printf "%-4s  MISSING %s\n" "$node" "$DIR_TO_CHECK"
      overall_rc=1
    fi
  else
    printf "%-4s  ERROR   ssh failed\n" "$node"
    overall_rc=1
  fi
done

exit "$overall_rc"
