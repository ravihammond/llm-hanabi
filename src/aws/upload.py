import os
import boto3

s3 = boto3.client("s3")
bucket = "llm-hanabi-s3"

def upload_directory(local_dir, s3_prefix=""):
    """Upload a local directory while preserving its directory structure.

    Args:
        local_dir: Existing local directory containing files to upload.
        s3_prefix: Destination key prefix within the established bucket.
    """

    # Preserve each relative local path when constructing its destination object key.
    for root, dirs, files in os.walk(local_dir):
        for filename in files:
            local_path = os.path.join(root, filename)
            relative_path = os.path.relpath(local_path, local_dir)
            s3_key = f"{s3_prefix}/{relative_path}".lstrip("/")

            print(f"Uploading {local_path} → s3://{bucket}/{s3_key}")
            s3.upload_file(local_path, bucket, s3_key)

# Keep local artifacts outside source packages while preserving their S3 keys.
if __name__ == "__main__":
    import os
    os.environ["AWS_CONFIG_FILE"] = "../../.aws/configs"
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "../../.aws/credentials"
    upload_directory("../../artifacts/legacy-obl/obl_train/models", "models")
