#!/usr/bin/env bash
# aws_sync_all_nodes.sh — run `bash scripts/aws_sync.sh pipeline_v2` on every flair node (f1-f13).
#
# Usage:
#   bash scripts/aws_sync_all_nodes.sh

set -euo pipefail

NODES=$(seq -f "f%g" 1 13)

for node in $NODES; do
    [[ "$node" == "f2" || "$node" == "f3" || "$node" == "f4" || "$node" == "f5" || "$node" == "f7" || "$node" == "f12" ]] && continue
    echo "==> $node"
    ssh -n "$node" "cd ~/research/hanabi/llm-hanabi && bash scripts/aws_sync.sh pipeline_v2" \
        && echo "    OK" \
        || echo "    FAILED"
done
