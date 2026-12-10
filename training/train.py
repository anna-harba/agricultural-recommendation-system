# =========================
# 1. Import des bibliothèques
# =========================

import os
from pathlib import Path

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# =========================
# 2. Configuration du projet
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "OC-20250526T142605Z-1-001"
    / "OC"
    / "Agriculture Crop Yield"
    / "crop_yield.csv"
)

RANDOM_STATE = 42

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

print("Racine du projet :", PROJECT_ROOT)
print("Dataset disponible :", DATA_PATH.exists())
print("Configuration terminée")
# =========================
# 3. Chargement des données
# =========================

def load_data():
    df = pd.read_csv(DATA_PATH)

    print("\nChargement des données terminé")
    print("Dimensions :", df.shape)
    print("Valeurs manquantes :", df.isnull().sum().sum())
    print("Doublons :", df.duplicated().sum())
    print("Rendements négatifs :",
          (df["Yield_tons_per_hectare"] < 0).sum())

    return df


df = load_data()
# =========================
# 4. Nettoyage des données
# =========================

def clean_data(df):

    initial_rows = len(df)

    df = df.drop_duplicates()

    df = df.dropna()

    df = df[
        df["Yield_tons_per_hectare"] >= 0
    ].copy()

    print("\nNettoyage des données terminé")
    print("Lignes initiales :", initial_rows)
    print("Lignes supprimées :", initial_rows - len(df))
    print("Dimensions finales :", df.shape)

    return df


df = clean_data(df)
# =========================
# 5. Séparation des données
# =========================

def split_data(df):

    X = df.drop(columns=["Yield_tons_per_hectare"])
    y = df["Yield_tons_per_hectare"]

    # Séparation Train / Test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    # Séparation Train / Validation
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    print("\nSéparation des données terminée")
    print("X_train_final :", X_train_final.shape)
    print("X_val :", X_val.shape)
    print("X_test :", X_test.shape)

    return (
        X_train_final, X_val, X_test,
        y_train_final, y_val, y_test
    )


X_train_final, X_val, X_test, y_train_final, y_val, y_test = split_data(df)
# =========================
# 6. Preprocessing
# =========================

def create_preprocessor():

    categorical_features = [
        "Region",
        "Soil_Type",
        "Crop",
        "Weather_Condition"
    ]

    numerical_features = [
        "Rainfall_mm",
        "Temperature_Celsius",
        "Fertilizer_Used",
        "Irrigation_Used",
        "Days_to_Harvest"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "num",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    print("\nPreprocessing configuré avec succès")

    return preprocessor


preprocessor = create_preprocessor()
# =========================
# 7. Entraînement Linear Regression
# =========================

def train_linear_regression(X_train, y_train):

    pipeline = Pipeline(
        steps=[
            ("preprocessing", create_preprocessor()),
            ("model", LinearRegression())
        ]
    )

    print("\nEntraînement Linear Regression en cours...")

    pipeline.fit(X_train, y_train)

    print("Linear Regression entraînée avec succès")

    return pipeline


linear_model = train_linear_regression(
    X_train_final,
    y_train_final
)
# =========================
# 8. Évaluation du modèle
# =========================

def evaluate_model(model, X, y):

    y_pred = model.predict(X)

    rmse = np.sqrt(
        mean_squared_error(y, y_pred)
    )

    r2 = r2_score(y, y_pred)

    return rmse, r2


rmse_val, r2_val = evaluate_model(
    linear_model,
    X_val,
    y_val
)

print("\nRésultats Linear Regression - Validation")
print(f"RMSE : {rmse_val:.6f}")
print(f"R² : {r2_val:.6f}")
# =========================
# 9. Entraînement Random Forest
# =========================

def train_random_forest(X_train, y_train):

    pipeline = Pipeline(
        steps=[
            ("preprocessing", create_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=50,
                max_depth=12,
                min_samples_leaf=20,
                max_features=0.8,
                n_jobs=1,
                random_state=RANDOM_STATE
            ))
        ]
    )

    print("\nEntraînement Random Forest en cours...")

    pipeline.fit(X_train, y_train)

    print("Random Forest entraînée avec succès")

    return pipeline


rf_model = train_random_forest(
    X_train_final,
    y_train_final
)

rmse_rf, r2_rf = evaluate_model(
    rf_model,
    X_val,
    y_val
)

print("\nRésultats Random Forest - Validation")
print(f"RMSE : {rmse_rf:.6f}")
print(f"R² : {r2_rf:.6f}")
