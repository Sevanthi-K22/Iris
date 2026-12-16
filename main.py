
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pathlib import Path
import pandas as pd
import joblib


# Initialize FastAPI
app = FastAPI(
    title="Iris Flower Classification",
    description="ML-based Iris flower species prediction",
    version="1.0"
)


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model path
MODEL_PATH = BASE_DIR / "best_iris_model.pkl"

# HTML path
HTML_PATH = BASE_DIR / "templates" / "index.html"

# Static files configuration
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# Load trained ML model
try:
    model = joblib.load(MODEL_PATH)
    print("Iris ML model loaded successfully!")

except Exception as error:
    model = None
    print(f"Model loading failed: {error}")


# Input validation
class FlowerFeatures(BaseModel):

    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


# Home page
@app.get("/", response_class=HTMLResponse)
def home():

    if not HTML_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html not found in templates folder"
        )

    return HTMLResponse(
        content=HTML_PATH.read_text(encoding="utf-8")
    )


# Health check
@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Iris prediction API
@app.post("/api/predict")
def predict(features: FlowerFeatures):

    if model is None:
        raise HTTPException(
            status_code=500,
            detail="ML model could not be loaded"
        )

    try:

        # Prepare input data
        sample = pd.DataFrame(
            [[
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width
            ]],
            columns=[
                "SepalLengthCm",
                "SepalWidthCm",
                "PetalLengthCm",
                "PetalWidthCm"
            ]
        )

        # Predict flower species
        prediction = model.predict(sample)[0]

        # Calculate prediction probabilities
        probabilities = None

        if hasattr(model, "predict_proba"):

            values = model.predict_proba(sample)[0]

            probabilities = {
                str(label): round(float(value) * 100, 2)
                for label, value in zip(model.classes_, values)
            }

        # Return result
        return {
            "success": True,
            "prediction": str(prediction),
            "probabilities": probabilities
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}"
        )


# Run using:
# python -m uvicorn main:app
