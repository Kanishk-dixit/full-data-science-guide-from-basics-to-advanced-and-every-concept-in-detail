"""
Model Deployment - Model Serving with FastAPI
==============================================
Deploy machine learning models as REST APIs.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import uvicorn

# ============================================================================
# 1. TRAIN AND SAVE MODEL
# ============================================================================

def train_and_save_model():
    """Train a model and save it"""
    print("Training model...")
    
    # Load data
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, 'iris_model.pkl')
    
    # Save feature names and target names
    metadata = {
        'feature_names': iris.feature_names,
        'target_names': iris.target_names.tolist()
    }
    joblib.dump(metadata, 'model_metadata.pkl')
    
    print(f"Model accuracy: {model.score(X_test, y_test):.4f}")
    print("Model saved as 'iris_model.pkl'")


# ============================================================================
# 2. CREATE FASTAPI APPLICATION
# ============================================================================

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classification API",
    description="API for predicting iris species",
    version="1.0.0"
)

# Load model and metadata
try:
    model = joblib.load('iris_model.pkl')
    metadata = joblib.load('model_metadata.pkl')
except:
    print("⚠️  Model files not found. Run train_and_save_model() first.")
    model = None
    metadata = None


# Define request schema
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }


# Define response schema
class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    all_probabilities: dict


# ============================================================================
# 3. API ENDPOINTS
# ============================================================================

@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Iris Classification API",
        "endpoints": {
            "/predict": "POST - Make predictions",
            "/health": "GET - Check API health",
            "/model-info": "GET - Get model information"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}


@app.get("/model-info")
def model_info():
    """Get model information"""
    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "features": metadata['feature_names'],
        "classes": metadata['target_names'],
        "n_estimators": model.n_estimators
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    """Make prediction"""
    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare input
        input_data = np.array([[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Format response
        predicted_class = metadata['target_names'][prediction]
        max_probability = float(probabilities[prediction])
        
        all_probs = {
            metadata['target_names'][i]: float(prob)
            for i, prob in enumerate(probabilities)
        }
        
        return PredictionResponse(
            prediction=predicted_class,
            probability=max_probability,
            all_probabilities=all_probs
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict-batch")
def predict_batch(features_list: list[IrisFeatures]):
    """Make batch predictions"""
    if model is None or metadata is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare input
        input_data = np.array([[
            f.sepal_length, f.sepal_width, f.petal_length, f.petal_width
        ] for f in features_list])
        
        # Make predictions
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)
        
        # Format response
        results = []
        for pred, probs in zip(predictions, probabilities):
            results.append({
                "prediction": metadata['target_names'][pred],
                "probability": float(probs[pred]),
                "all_probabilities": {
                    metadata['target_names'][i]: float(prob)
                    for i, prob in enumerate(probs)
                }
            })
        
        return {"predictions": results, "count": len(results)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


# ============================================================================
# 4. EXAMPLE CLIENT CODE
# ============================================================================

def example_client():
    """Example code for calling the API"""
    
    client_code = '''
# Example: Using the API with Python requests

import requests

# API endpoint
url = "http://localhost:8000/predict"

# Input data
data = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}

# Make request
response = requests.post(url, json=data)

# Get prediction
if response.status_code == 200:
    result = response.json()
    print(f"Prediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"All probabilities: {result['all_probabilities']}")
else:
    print(f"Error: {response.status_code}")

# Batch prediction
batch_url = "http://localhost:8000/predict-batch"
batch_data = [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 4.7, "petal_width": 1.5}
]

response = requests.post(batch_url, json=batch_data)
results = response.json()
print(f"Batch predictions: {results['count']} samples")
'''
    
    print("\n" + "="*80)
    print("CLIENT CODE EXAMPLE:")
    print("="*80)
    print(client_code)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("MODEL DEPLOYMENT - FASTAPI")
    print("=" * 80)
    
    # Train and save model
    train_and_save_model()
    
    # Show client example
    example_client()
    
    print("\n" + "="*80)
    print("TO RUN THE API:")
    print("="*80)
    print("""
    1. Install dependencies:
       pip install fastapi uvicorn
    
    2. Run the server:
       uvicorn model_serving:app --reload
    
    3. Access the API:
       - API: http://localhost:8000
       - Docs: http://localhost:8000/docs
       - ReDoc: http://localhost:8000/redoc
    
    4. Test with curl:
       curl -X POST "http://localhost:8000/predict" \\
            -H "Content-Type: application/json" \\
            -d '{"sepal_length": 5.1, "sepal_width": 3.5, 
                 "petal_length": 1.4, "petal_width": 0.2}'
    
    DEPLOYMENT OPTIONS:
    - Docker: Containerize the application
    - AWS Lambda: Serverless deployment
    - Kubernetes: Scalable deployment
    - Heroku: Simple cloud deployment
    """)
