# Keep the established checkpoint storage directory independent of the RL code layout.
export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"
aws s3 cp --recursive artifacts/legacy-obl/obl_train/models/ s3://llm-hanabi-s3/models/
