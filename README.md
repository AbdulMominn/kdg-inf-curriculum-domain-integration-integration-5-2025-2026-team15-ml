# TicTacToe ML Service

Small ML service that provides a policy imitation model and a win‑probability model via a FastAPI HTTP API. Models and training use TensorFlow and MLflow. Data is stored as Parquet files and can be downloaded from a MinIO instance.

## Quick summary

- Docker recommended: `docker-compose.yaml` starts the API (`8001`) and MLflow UI (`5000`).
- Training script: `src/training/train_models.py` downloads parquet from MinIO and trains models.
- Models are saved to `data/models/*.h5`. Do not commit these files.

## Requirements

- Windows 10/11 (PowerShell) or WSL
- Docker Desktop (if using Docker)
- Python 3.11 (if running locally)
- Credentials for MinIO (used to fetch parquet data)

## Repository layout (important files)

- `src/main.py` — FastAPI app (loads models on startup)
- `src/api/*` — API routes and schemas
- `src/models/*` — `PolicyModel` and `WinProbModel`
- `src/training/train_models.py` — data download + training pipeline
- `docker-compose.yaml`, `Dockerfile`
- `data/parquet/` — Parquet input files (not tracked)
- `data/models/` — saved model artifacts (not tracked)
- `mlruns/` — MLflow runs (not tracked)

# Start with Docker (recommended)
Build and start services:
docker-compose up --build -d
Follow logs for the ml service:
docker-compose logs -f ml-service
Confirm services:
API: http://localhost:8001/health
MLflow UI: http://localhost:5000

## Getting the data (Parquet files)
### Two options:
A. Download from MinIO automatically via the training script (preferred)
Ensure .\.env contains correct MinIO values.
Run training script (inside container or locally). It will attempt to download parquet to data/parquet then inspect and rename files automatically.
Inside running container:
docker-compose exec ml-service python src/training/train_models.py
Locally (venv active):
python src/training/train_models.py

### B. Manually copy Parquet files
If you have parquet files elsewhere (e.g., ..\tictactoe-mcts\data\*.parquet), copy them into data\parquet:
Copy-Item ..\tictactoe-mcts\data\*.parquet data\parquet\ -Force
After files are present, the training script will inspect them and continue.

## Training models
If parquet files exist in data/parquet, run:
python src/training/train_models.py
This will:
- Download data (if MinIO configured)
- Inspect and rename parquet files
- Train PolicyModel and WinProbModel
- Save models to data/models/policy_model.h5 and data/models/winprob_model.h5
- Log runs/artifacts to MLflow (mlruns/ and MLflow UI)
After training, restart the Docker service so the container sees new data/models (if using Docker):
docker-compose restart ml-service

## Verify API
### Example PowerShell requests (Docker mapping: service on 8001, local run on 8000 — adjust port accordingly):
Prepare body:
$body = @{
  board = @(
    @("","",""),
    @("","",""),
    @("","","")
  )
  turn = "X"
} | ConvertTo-Json -Depth 10

### Policy prediction:
Invoke-RestMethod -Method POST -Uri http://localhost:8001/api/v1/predict/policy -ContentType 'application/json' -Body $body

### Win probability prediction:
Invoke-RestMethod -Method POST -Uri http://localhost:8001/api/v1/predict/winprob -ContentType 'application/json' -Body $body

Batch and CSV export examples are available at /api/v1/predict/batch and /api/v1/predict/export.

### Health check:
Invoke-RestMethod -Uri http://localhost:8001/health
Expected JSON includes policy_model_loaded and winprob_model_loaded.

## MLflow
UI: http://localhost:5000
Runs and artifacts saved to mlruns/ (local volume)
If MLFLOW_TRACKING_URI uses http://mlflow:5000 in Docker, the training script attempts to adapt to host networking.

## Troubleshooting
If health shows models not loaded: check data/models contains policy_model.h5 and winprob_model.h5.
Check container logs:
docker-compose logs -f ml-service
Check MLflow UI for training runs and saved models.
For MinIO access problems, verify MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY in .\.env and that MinIO is reachable from host/container.
