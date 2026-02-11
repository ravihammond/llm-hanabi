export AWS_CONFIG_FILE="$PWD/.aws/configs"
export AWS_SHARED_CREDENTIALS_FILE="$PWD/.aws/credentials"
aws s3 sync src/obl/obl_train/models/ s3://llm-hanabi-s3/models/
aws s3 sync s3://llm-hanabi-s3/models/ src/obl/obl_train/models/

