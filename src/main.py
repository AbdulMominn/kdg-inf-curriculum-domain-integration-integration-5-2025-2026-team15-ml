from fastapi import FastAPI
from src.api.routes import router
from src.models.policy_model import PolicyModel
from src.models.winprob_model import WinProbModel
import os
from pathlib import Path

app = FastAPI(
    title="ML Prediction API",
    description="Policy imitation and win probability prediction",
    version="1.0.0"
)


@app.on_event("startup")
async def load_models():
    """Load trained models on startup (use .h5 artifacts saved by training)"""
    print("Loading models...")

    policy_model_path = Path("data/models/policy_model.h5")
    winprob_model_path = Path("data/models/winprob_model.h5")

    # Initialize models and attempt to load via constructors that accept model_path
    try:
        if policy_model_path.exists():
            policy_model = PolicyModel(model_path=str(policy_model_path))
        else:
            policy_model = PolicyModel()
    except Exception as e:
        print(f"⚠ Error initializing PolicyModel: {e}")
        policy_model = PolicyModel()

    if getattr(policy_model, "model", None) is not None:
        app.state.policy_model = policy_model
        print("✓ Policy model loaded")
    else:
        app.state.policy_model = None
        print("⚠ Policy model not found - train models first")

    try:
        if winprob_model_path.exists():
            winprob_model = WinProbModel(model_path=str(winprob_model_path))
        else:
            winprob_model = WinProbModel()
    except Exception as e:
        print(f"⚠ Error initializing WinProbModel: {e}")
        winprob_model = WinProbModel()

    if getattr(winprob_model, "model", None) is not None:
        app.state.winprob_model = winprob_model
        print("✓ Win probability model loaded")
    else:
        app.state.winprob_model = None
        print("⚠ Win probability model not found - train models first")

    print("Startup complete!")

app.include_router(router, prefix="/api/v1")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "policy_model_loaded": hasattr(app.state, 'policy_model') and app.state.policy_model is not None,
        "winprob_model_loaded": hasattr(app.state, 'winprob_model') and app.state.winprob_model is not None
    }


@app.get("/")
def root():
    models_ready = (
            hasattr(app.state, 'policy_model') and app.state.policy_model is not None and
            hasattr(app.state, 'winprob_model') and app.state.winprob_model is not None
    )

    return {
        "message": "ML Prediction API",
        "models_ready": models_ready,
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "train": "docker exec -it ml-ml-service-1 python src/training/train_models.py",
            "predict_policy": "/api/v1/predict/policy",
            "predict_winprob": "/api/v1/predict/winprob"
        }
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
