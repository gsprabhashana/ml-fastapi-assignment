from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model
model = joblib.load("model.pkl")

# Create FastAPI app
app = FastAPI(
    title="Iris Classification API",
    description="FastAPI application for Iris flower prediction"
)

# Input schema using Pydantic
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

# Health check endpoint
@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "message": "ML Model API is running"
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    try:
        # Convert input to numpy array
        features = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])

        # Predict class and probability
        prediction_index = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))

        classes = ["setosa", "versicolor", "virginica"]

        return {
            "prediction": classes[prediction_index],
            "confidence": round(confidence, 2)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Model info endpoint
@app.get("/model-info")
def model_info():
    return {
        "model_type": "Logistic Regression",
        "problem_type": "Classification",
        "features": [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width"
        ]
    }
