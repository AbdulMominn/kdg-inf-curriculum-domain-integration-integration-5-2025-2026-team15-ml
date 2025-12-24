from minio import Minio
from minio.error import S3Error
import os


def get_minio_client():
    """Connect to existing MinIO instance"""
    endpoint = os.getenv("MINIO_ENDPOINT", "localhost:9000")

    # Remove http:// or https:// prefix if present
    if endpoint.startswith("http://"):
        endpoint = endpoint.replace("http://", "")
        secure = False
    elif endpoint.startswith("https://"):
        endpoint = endpoint.replace("https://", "")
        secure = True
    else:
        secure = os.getenv("MINIO_SECURE", "false").lower() == "true"

    client = Minio(
        endpoint,
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=secure
    )

    return client


def download_parquet_files():
    """Download parquet files from existing MinIO"""
    try:
        client = get_minio_client()
        bucket = os.getenv("MINIO_BUCKET", "ml-data")

        # Check if bucket exists
        if not client.bucket_exists(bucket):
            print(f"Bucket '{bucket}' does not exist!")
            print("Available buckets:")
            for bucket_info in client.list_buckets():
                print(f"  - {bucket_info.name}")
            return False

        # Create local directory
        os.makedirs("data/parquet", exist_ok=True)

        # Download parquet files
        objects = client.list_objects(bucket, recursive=True)
        downloaded = 0

        for obj in objects:
            if obj.object_name.endswith(".parquet"):
                local_path = f"data/parquet/{os.path.basename(obj.object_name)}"
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                client.fget_object(bucket, obj.object_name, local_path)
                print(f"Downloaded: {obj.object_name} -> {local_path}")
                downloaded += 1

        if downloaded == 0:
            print(f"No .parquet files found in bucket '{bucket}'")
            print("Available objects:")
            for obj in client.list_objects(bucket, recursive=True):
                print(f"  - {obj.object_name}")
        else:
            print(f"\nSuccessfully downloaded {downloaded} parquet files")

        return True

    except S3Error as e:
        print(f"MinIO Error: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


if __name__ == "__main__":
    print("Connecting to existing MinIO instance...")
    download_parquet_files()
