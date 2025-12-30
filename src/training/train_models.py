import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from minio import Minio
from minio.error import S3Error
import hashlib

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Now import from src
from src.models.policy_model import PolicyModel
from src.models.winprob_model import WinProbModel

# Load environment variables
env_path = project_root / '.env'
load_dotenv(env_path)


def download_parquet_files():
    """Download parquet files from MinIO (DVC-tracked)"""
    try:
        endpoint = os.getenv("MINIO_ENDPOINT", "localhost:9000")
        endpoint = endpoint.replace("http://", "").replace("https://", "")

        print(f"Connecting to MinIO at {endpoint}...")

        client = Minio(
            endpoint,
            access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
            secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
            secure=False
        )

        bucket = os.getenv("MINIO_BUCKET", "tictactoe-dvc")

        if not client.bucket_exists(bucket):
            print(f"❌ Bucket '{bucket}' does not exist!")
            print("Available buckets:")
            for bucket_info in client.list_buckets():
                print(f"  - {bucket_info.name}")
            return False

        print(f"✓ Connected to bucket '{bucket}'")

        # Create local directory
        data_dir = project_root / "data" / "parquet"
        data_dir.mkdir(parents=True, exist_ok=True)

        # List all objects
        objects = list(client.list_objects(bucket, recursive=True))

        if not objects:
            print(f"⚠ Bucket '{bucket}' is empty")
            return False

        print(f"\nFound {len(objects)} files in bucket")

        # Download all DVC files (they're stored by MD5 hash)
        downloaded = 0
        for obj in objects:
            # DVC stores files as: datasets/files/md5/XX/XXXXXXX...
            if "datasets/files/md5" in obj.object_name:
                # Extract MD5 hash from path
                md5_hash = obj.object_name.split("/")[-2] + obj.object_name.split("/")[-1]

                # Use a generic name based on index
                local_path = data_dir / f"data_{downloaded}.parquet"

                try:
                    client.fget_object(bucket, obj.object_name, str(local_path))

                    # Verify it's actually a parquet file
                    with open(local_path, 'rb') as f:
                        header = f.read(4)
                        if header == b'PAR1' or header[:3] == b'PAR':
                            print(f"✓ Downloaded parquet file: {obj.object_name} -> {local_path.name}")
                            downloaded += 1
                        else:
                            print(f"⚠ Skipped non-parquet file: {obj.object_name}")
                            local_path.unlink()
                except Exception as e:
                    print(f"⚠ Failed to download {obj.object_name}: {e}")

        if downloaded == 0:
            print(f"\n❌ No valid parquet files downloaded")
            return False

        print(f"\n✓ Successfully downloaded {downloaded} parquet files")

        # Rename files based on content/structure for model training
        rename_files_for_training(data_dir)

        return True

    except S3Error as e:
        print(f"❌ MinIO S3 Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Connection Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def rename_files_for_training(data_dir: Path):
    """Rename downloaded files based on their content structure"""
    import pandas as pd

    parquet_files = list(data_dir.glob("data_*.parquet"))

    for file in parquet_files:
        try:
            df = pd.read_parquet(file)
            columns = set(df.columns)

            # Identify file type based on columns
            if 'move' in columns and 'board' in columns:
                new_name = "data_1.parquet"
                print(f"  Identified moves data: {file.name} -> {new_name}")
            elif 'winner' in columns and 'board' in columns:
                new_name = "data_1.parquet"
                print(f"  Identified states data: {file.name} -> {new_name}")
            else:
                # Use as generic training data
                new_name = f"training_data_{file.stem.split('_')[1]}.parquet"
                print(f"  Generic data: {file.name} -> {new_name}")

            new_path = data_dir / new_name
            if not new_path.exists():
                file.rename(new_path)
        except Exception as e:
            print(f"  ⚠ Could not identify {file.name}: {e}")


def get_mlflow_uri():
    """Get MLflow URI based on environment"""
    mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', '')

    # If running from host (not Docker), use localhost
    if 'mlflow:' in mlflow_uri:
        # Try to connect to Docker MLflow
        import socket
        try:
            socket.gethostbyname('mlflow')
            return mlflow_uri  # Inside Docker, hostname works
        except socket.gaierror:
            # On host machine, use localhost
            return mlflow_uri.replace('mlflow', 'localhost')

    return mlflow_uri or 'http://localhost:5000'


def inspect_parquet_files(data_dir: Path):
    """Inspect parquet files to understand their structure"""
    import pandas as pd

    parquet_files = list(data_dir.glob("*.parquet"))

    print("\n" + "=" * 50)
    print("Inspecting Downloaded Files")
    print("=" * 50)

    for file in parquet_files:
        try:
            df = pd.read_parquet(file)
            print(f"\n📄 File: {file.name}")
            print(f"   Shape: {df.shape}")
            print(f"   Columns: {list(df.columns)}")
            print(f"   First few rows:")
            print(df.head(3).to_string(max_colwidth=50))
            print("-" * 50)
        except Exception as e:
            print(f"❌ Error reading {file.name}: {e}")

    return len(parquet_files) > 0


def rename_files_for_training(data_dir: Path):
    """Rename downloaded files based on their content structure"""
    import pandas as pd

    parquet_files = list(data_dir.glob("data_*.parquet"))

    for file in parquet_files:
        try:
            df = pd.read_parquet(file)
            columns = set(df.columns)

            # Identify file type based on columns
            if 'move' in columns and 'board' in columns:
                new_name = "data_1.parquet"
                print(f"  ✓ Identified moves data: {file.name} -> {new_name}")
            elif 'winner' in columns and 'board' in columns:
                new_name = "data_1.parquet"
                print(f"  ✓ Identified states data: {file.name} -> {new_name}")
            else:
                # Keep as generic - will need inspection
                new_name = f"training_data_{file.stem.split('_')[1]}.parquet"
                print(f"  ⚠ Unknown structure: {file.name} -> {new_name}")
                print(f"    Columns found: {list(columns)}")

            new_path = data_dir / new_name
            if not new_path.exists():
                file.rename(new_path)
        except Exception as e:
            print(f"  ❌ Could not identify {file.name}: {e}")


def train_all_models():
    """Train both policy and win probability models"""
    models_dir = project_root / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    mlflow_uri = get_mlflow_uri()
    os.environ['MLFLOW_TRACKING_URI'] = mlflow_uri
    print(f"Using MLflow at: {mlflow_uri}")

    parquet_dir = project_root / "data" / "parquet"
    parquet_files = list(parquet_dir.glob("*.parquet"))

    if not parquet_files:
        print(f"❌ No parquet files found in {parquet_dir}")
        return False

    print(f"Found {len(parquet_files)} parquet files:")
    for f in parquet_files:
        print(f"  - {f.name}")

    try:
        print("\n" + "=" * 50)
        print("Training Policy Model...")
        print("=" * 50)
        policy_model = PolicyModel()

        policy_path = parquet_dir / "training_data_1.parquet"
        if not policy_path.exists():
            print(f"⚠ gtraining_data_1.parquet not found, using {parquet_files[0].name}")
            policy_path = parquet_files[0]

        policy_acc = policy_model.train(str(policy_path))

        print("\n" + "=" * 50)
        print("Training Win Probability Model...")
        print("=" * 50)
        winprob_model = WinProbModel()

        winprob_path = parquet_dir / "training_data_1.parquet"
        if not winprob_path.exists():
            print(f"⚠ training_data_1.parquet not found, using {parquet_files[0].name}")
            winprob_path = parquet_files[0]

        winprob_acc, winprob_auc = winprob_model.train(str(winprob_path))

        print("\n" + "=" * 50)
        print("✓ Training Complete!")
        print("=" * 50)
        print(f"Policy Model Accuracy: {policy_acc:.4f}")
        print(f"Win Prob Model Accuracy: {winprob_acc:.4f}, AUC: {winprob_auc:.4f}")
        print("=" * 50)
        return True

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("ML Model Training Pipeline")
    print("=" * 50)
    print(f"Project root: {project_root}")
    print(f"MINIO_ENDPOINT: {os.getenv('MINIO_ENDPOINT', 'localhost:9000')}")
    print(f"MINIO_BUCKET: {os.getenv('MINIO_BUCKET', 'tictactoe-dvc')}")
    print()

    print("Step 1: Downloading data from MinIO...")
    print("-" * 50)

    if download_parquet_files():
        # NEW: Inspect the downloaded files first
        parquet_dir = project_root / "data" / "parquet"
        if not inspect_parquet_files(parquet_dir):
            print("\n❌ No valid parquet files to inspect")
            sys.exit(1)

        # Ask user if they want to continue
        print("\n" + "=" * 50)
        print("Files may not have expected structure.")
        print("Options:")
        print("1. Continue with available data (may fail)")
        print("2. Copy correct parquet files from MCTS repo")
        print("3. Generate sample data for testing")
        print("=" * 50)

        choice = input("Enter choice (1/2/3) or press Enter to continue: ").strip()

        if choice == "2":
            print("\nRun this command to copy files from MCTS repo:")
            print("Copy-Item ..\\tictactoe-mcts\\data\\*.parquet data\\parquet\\ -Force")
            sys.exit(0)
        elif choice == "3":
            print("\nRun this command to generate sample data:")
            print("python src/data/generate_sample_data.py")
            sys.exit(0)

        print("\nStep 2: Starting model training...")
        print("-" * 50)
        if train_all_models():
            print("\n✓ All steps completed successfully!")
            print("\nNext steps:")
            print("1. Restart Docker service: docker-compose restart ml-service")
            print("2. Check API: http://localhost:8001/health")
        else:
            print("\n❌ Training failed")
            sys.exit(1)
    else:
        print("\n❌ Failed to download data")
        print("\nTroubleshooting:")
        print("1. Check MinIO in MCTS repo: docker ps | grep minio")
        print("2. Verify DVC tracked files in MCTS repo")
        print("3. Or copy parquet files manually:")
        print("   Copy-Item ..\\tictactoe-mcts\\data\\*.parquet data\\parquet\\")
        sys.exit(1)

