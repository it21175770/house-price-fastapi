from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import Optional

app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices using a Linear Regression model",
    version="1.0.0"
)

model = None  # global model variable


class PredictionInput(BaseModel):
    square_feet: float = Field(..., gt=0, description="Total square feet of the house")
    bedrooms: int = Field(..., ge=0, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=0, description="Number of bathrooms")
    age: float = Field(..., ge=0, description="Age of the house in years")


class PredictionOutput(BaseModel):
    prediction: float
    confidence: Optional[float] = None


@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load("model.pkl")
        print("✅ Model loaded successfully")
    except Exception as e:
        print("❌ Error loading model:", e)
        model = None


@app.get("/")
def health_check():
    if model is None:
        return {"status": "warning", "message": "API is running, but model not loaded"}
    return {"status": "healthy", "message": "House Price Prediction API is running"}


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    try:
        features = np.array([[
            input_data.square_feet,
            input_data.bedrooms,
            input_data.bathrooms,
            input_data.age
        ]])
        prediction = model.predict(features)[0]
        return PredictionOutput(prediction=float(prediction), confidence=None)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/model-info")
def model_info():
    return {
        "model_type": "LinearRegression",
        "problem_type": "regression",
        "features": ["square_feet", "bedrooms", "bathrooms", "age"],
        "target": "price"
    }
