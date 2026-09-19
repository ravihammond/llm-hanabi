import os
import boto3

def download_s3_dir(bucket, prefix, local_dir):
    """Download an S3 prefix while preserving its directory structure.

    Args:
        bucket: Existing S3 bucket name.
        prefix: S3 key prefix to download.
        local_dir: Established local destination directory.
    """

    # Walk remote objects and recreate their relative paths under the local directory.
    s3 = boto3.client("s3")
    os.makedirs(local_dir, exist_ok=True)

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        if "Contents" not in page:
            continue

        for obj in page["Contents"]:
            key = obj["Key"]

            # Skip keys that end with "/" (S3 folder markers)
            if key.endswith("/"):
                continue

            # Compute local path
            relative_path = os.path.relpath(key, prefix)
            local_path = os.path.join(local_dir, relative_path)

            # Ensure local directories exist
            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            print(f"Downloading {key} → {local_path}")
            s3.download_file(bucket, key, local_path)

# Keep local artifacts outside source packages while preserving their S3 keys.
if __name__ == "__main__":
    import os
    os.environ["AWS_CONFIG_FILE"] = "../../.aws/configs"
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "../../.aws/credentials"
    download_s3_dir("llm-hanabi-s3", "models", "../../artifacts/legacy-obl/obl_train/models")
