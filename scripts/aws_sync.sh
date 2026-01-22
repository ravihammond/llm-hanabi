export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"
aws s3 sync src/obl/models/ s3://llm-hanabi-s3/models/

