#!/usr/bin/env bash
# Upload new or changed local checkpoints without downloading remote files.
# Run from the repository root: bash scripts/aws_sync_upload.sh
set -euo pipefail

export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"
aws s3 sync runs/models/ s3://llm-hanabi-s3/models/
