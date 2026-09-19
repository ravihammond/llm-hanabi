import os
import boto3
import botocore
from datetime import timezone
import datetime

s3 = boto3.client("s3")

def sync_to_s3(local_dir, bucket, s3_prefix=""):
    """Upload local files whose size or modification time differs on S3.

    Args:
        local_dir: Existing local directory to compare and upload.
        bucket: Established S3 bucket name.
        s3_prefix: Remote key prefix corresponding to the local directory.
    """

    # Compare existing object metadata before uploading each changed local file.
    local_dir = os.path.abspath(local_dir)

    for root, dirs, files in os.walk(local_dir):
        for filename in files:
            local_path = os.path.join(root, filename)
            relative_path = os.path.relpath(local_path, local_dir)
            s3_key = f"{s3_prefix}/{relative_path}".lstrip("/")

            # Check if file exists on S3
            try:
                head = s3.head_object(Bucket=bucket, Key=s3_key)

                s3_size = head["ContentLength"]
                s3_mtime = head["LastModified"].astimezone(timezone.utc)
                local_mtime = datetime.fromtimestamp(os.path.getmtime(local_path), timezone.utc)
                local_size = os.path.getsize(local_path)

                # Skip if same size and modified time
                if s3_size == local_size and abs((local_mtime - s3_mtime).total_seconds()) < 1:
                    print(f"Skipping unchanged file: {relative_path}")
                    continue

            except botocore.exceptions.ClientError as e:
                if e.response["Error"]["Code"] != "404":
                    raise  # unexpected error → rethrow

            print(f"Uploading {relative_path} → s3://{bucket}/{s3_key}")
            s3.upload_file(local_path, bucket, s3_key)

# Keep local artifacts outside source packages while preserving their S3 keys.
if __name__ == "__main__":
    import os
    os.environ["AWS_CONFIG_FILE"] = "../../.aws/configs"
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "../../.aws/credentials"
    sync_to_s3("../../artifacts/legacy-obl/obl_train/models", "llm-hanabi-s3", "models")
