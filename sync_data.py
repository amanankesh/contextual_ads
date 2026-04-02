import os
import boto3

def sync_folders(local_dir, bucket_name, s3_prefix="", region="us-east-1"):
    """
    Uploads files from a local directory to S3, preserving subdirectory structure.
    Skips files that already exist in S3 by filename and path.

    :param local_dir: Base local folder path
    :param bucket_name: Target S3 bucket
    :param s3_prefix: Target S3 prefix (folder path), e.g. "backups/"
    :param region: AWS region
    """
    s3 = boto3.client("s3", region_name=region)
    print(f"Syncing from {local_dir} to s3://{bucket_name}/{s3_prefix}")

    # Normalize prefix
    if s3_prefix and not s3_prefix.endswith("/"):
        s3_prefix += "/"

    # Collect all existing S3 keys under the prefix
    paginator = s3.get_paginator("list_objects_v2")
    existing_keys = set()
    for page in paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix):
        for obj in page.get("Contents", []):
            existing_keys.add(obj["Key"])

    # Walk the local directory
    for root, dirs, files in os.walk(local_dir):
        for file in files:
            local_path = os.path.join(root, file)
            rel_path = os.path.relpath(local_path, local_dir)  # e.g., "cats/cat1.jpg"
            s3_key = s3_prefix + rel_path.replace(os.sep, "/")  # S3 uses forward slashes

            if s3_key not in existing_keys:
                # print(f"Uploading: {rel_path} → s3://{bucket_name}/{s3_key}")
                # continue
                s3.upload_file(local_path, bucket_name, s3_key)
            # else:
            #     print(f"Skipping: {rel_path} (already exists in S3)")

base_s3_prefix = 'projects/contextual_ad/inferred_data_backup/'
for folder in ['raw_json_outputs/', 'processed_outputs/']:
    sync_folders(folder, 'star-dl-datascience', base_s3_prefix + folder, region='ap-south-1')