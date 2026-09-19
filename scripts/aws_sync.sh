#!/usr/bin/env bash
# Sync models to/from S3.
#
# Usage:
#   bash scripts/aws_sync.sh              # sync both models/ and pipeline_models/
#   bash scripts/aws_sync.sh models       # sync models/ only
#   bash scripts/aws_sync.sh pipeline     # sync models/pipeline_models/ <-> s3://pipeline_models/
#   bash scripts/aws_sync.sh pipeline_v2  # sync models/pipeline_v2/     <-> s3://pipeline_v2/

export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"

MODE="${1:-both}"

sync_dir() {
    # Sync the retained local checkpoint archive using the existing remote keys.
    local local_dir="artifacts/legacy-obl/obl_train/models/${1}/"
    local s3_path="s3://llm-hanabi-s3/${1}/"
    aws s3 sync "$local_dir" "$s3_path"
    aws s3 sync "$s3_path" "$local_dir"
}

sync_models() {
    # Preserve the existing disabled models-sync behavior.
    echo "models/ sync disabled."
}

case "$MODE" in
    models)      sync_models ;;
    pipeline)    sync_dir pipeline_models ;;
    pipeline_v2) sync_dir pipeline_v2 ;;
    both)        sync_models; sync_dir pipeline_models ;;
    *)           echo "Usage: $0 [models|pipeline|pipeline_v2|both]" >&2; exit 1 ;;
esac
