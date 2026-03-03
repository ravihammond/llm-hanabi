#!/usr/bin/env bash
# Sync models to/from S3.
#
# Usage:
#   bash scripts/aws_sync.sh              # sync both models/ and pipeline_models/
#   bash scripts/aws_sync.sh models       # sync models/ only
#   bash scripts/aws_sync.sh pipeline     # sync pipeline_models/ only

export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"

MODE="${1:-both}"

sync_models() {
    aws s3 sync src/obl/obl_train/models/ s3://llm-hanabi-s3/models/
    aws s3 sync s3://llm-hanabi-s3/models/ src/obl/obl_train/models/
}

sync_pipeline() {
    aws s3 sync src/obl/obl_train/pipeline_models/ s3://llm-hanabi-s3/pipeline_models/
    aws s3 sync s3://llm-hanabi-s3/pipeline_models/ src/obl/obl_train/pipeline_models/
}

case "$MODE" in
    models)   sync_models ;;
    pipeline) sync_pipeline ;;
    both)     sync_models; sync_pipeline ;;
    *)        echo "Usage: $0 [models|pipeline|both]" >&2; exit 1 ;;
esac