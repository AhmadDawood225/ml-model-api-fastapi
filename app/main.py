"""
FastAPI ML Model Serving Application
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import joblib
from pathlib import Path
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="ML Model API",
    description="Production-ready API for serving machine learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class PredictionRequest(BaseModel):
    features: List[float] = Field(..., description="Input features for prediction")
    model_version: Optional[str] = Field("v1", description="Model version to use")

    class Config:
        schema_extra = {
            "example": {
                "features": [5.1, 3.5, 1.4, 0.2],
                "model_version": "v1"
            }
        }


class PredictionResponse(BaseModel):
    prediction: float
    probability: Optional[List[float]] = None
    model_version: str
    timestamp: str


class BatchPredictionRequest(BaseModel):
    features: List[List[float]]
    model_version: Optional[str] = "v1"


class ModelInfo(BaseModel):
    name: str
    version: str
    type: str
    accuracy: Optional[float] = None
    last_updated: str


# Global model storage
MODELS = {}


def load_model(model_path: str, model_name: str):
    """Load ML model from disk"""
    try:
        model = joblib.load(model_path)
        MODELS[model_name] = model
        logger.info(f"Loaded model: {model_name} from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    logger.info("Starting ML API...")

    # Load default model (if exists)
    model_path = Path("models/model_v1.pkl")
    if model_path.exists():
        load_model(str(model_path), "v1")
    else:
        logger.warning("No default model found. Please load a model.")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "ML Model API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": len(MODELS)
    }


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(request: PredictionRequest):
    """
    Make a prediction using the specified model version

    - **features**: List of numerical features
    - **model_version**: Version of the model to use (default: v1)
    """
    model_version = request.model_version

    # Check if model exists
    if model_version not in MODELS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version {model_version} not found"
        )

    try:
        # Get model
        model = MODELS[model_version]

        # Prepare input
        X = np.array(request.features).reshape(1, -1)

        # Make prediction
        prediction = model.predict(X)[0]

        # Get probabilities if available
        probability = None
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(X)[0].tolist()

        return PredictionResponse(
            prediction=float(prediction),
            probability=probability,
            model_version=model_version,
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/api/v1/predict/batch", tags=["Predictions"])
async def batch_predict(request: BatchPredictionRequest):
    """
    Make batch predictions

    - **features**: List of feature lists
    - **model_version**: Version of the model to use
    """
    model_version = request.model_version

    if model_version not in MODELS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version {model_version} not found"
        )

    try:
        model = MODELS[model_version]
        X = np.array(request.features)

        predictions = model.predict(X).tolist()

        probabilities = None
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X).tolist()

        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "model_version": model_version,
            "count": len(predictions),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/api/v1/models", response_model=List[ModelInfo], tags=["Models"])
async def list_models():
    """List all available models"""
    models_info = []

    for name, model in MODELS.items():
        models_info.append(ModelInfo(
            name=name,
            version=name,
            type=type(model).__name__,
            last_updated=datetime.now().isoformat()
        ))

    return models_info


@app.post("/api/v1/models/load", tags=["Models"])
async def load_new_model(model_name: str, model_path: str):
    """
    Load a new model version

    - **model_name**: Name/version identifier for the model
    - **model_path**: Path to the model file
    """
    try:
        load_model(model_path, model_name)
        return {
            "message": f"Model {model_name} loaded successfully",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model: {str(e)}"
        )


@app.get("/api/v1/stats", tags=["Monitoring"])
async def get_stats():
    """Get API usage statistics"""
    return {
        "total_models": len(MODELS),
        "available_models": list(MODELS.keys()),
        "uptime": "running",
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
