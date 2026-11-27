import pandas as pd
import mlflow
import mlflow.sklearn

from fastapi import FastAPI
from pydantic import BaseModel
import os
app = FastAPI(title="Agricultural Recommendation API")

# Configuration MLflow

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)



MODEL_ID = os.getenv(
    "MODEL_ID",
    "m-dd054fa0aee24a9da32ed9552036ad54"
)


# Charger le modèle une seule fois au démarrage
model = mlflow.sklearn.load_model(
    f"models:/{MODEL_ID}"
)


class CropInput(BaseModel):
    Region: str
    Soil_Type: str
    Crop: str
    Rainfall_mm: float
    Temperature_Celsius: float
    Fertilizer_Used: bool
    Irrigation_Used: bool
    Weather_Condition: str
    Days_to_Harvest: int


@app.get("/")
def home():
    return {"message": "Bienvenue dans l'API agricole"}


@app.post("/predict")
def predict(data: CropInput):

    # Convertir les données en DataFrame
    df = pd.DataFrame([data.model_dump()])

    # Faire la prédiction
    prediction = model.predict(df)

    return {
        "crop": data.Crop,
        "predicted_yield": round(float(prediction[0]), 3)
    }

from typing import Literal

class RecommendInput(BaseModel):
    Region: str
    Soil_Type: str
    Rainfall_mm: float
    Temperature_Celsius: float
    Fertilizer_Used: bool
    Irrigation_Used: bool
    Weather_Condition: str
    Days_to_Harvest: int


@app.post("/recommend")
def recommend(data: RecommendInput):

    crops = [
        "Rice", "Maize", "Wheat",
        "Barley", "Soybean", "Cotton"
    ]

    results = []

    for crop in crops:
        input_data = data.model_dump()
        input_data["Crop"] = crop

        df = pd.DataFrame([input_data])

        prediction = float(model.predict(df)[0])

        results.append({
            "Crop": crop,
            "Predicted_Yield": round(prediction, 4)
        })

    results = sorted(
        results,
        key=lambda x: x["Predicted_Yield"],
        reverse=True
    )

    return {
        "recommended_crop": results[0]["Crop"],
        "predicted_yield": results[0]["Predicted_Yield"],
        "all_predictions": results
    }
