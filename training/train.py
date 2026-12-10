# =========================
# 1. Import des bibliothèques
# =========================

import os
from pathlib import Path
from urllib.request import urlopen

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

EXPERIMENT_NAME = "Agricultural_MLOps_Pipeline"

TARGET = "Yield_tons_per_hectare"

CATEGORICAL_FEATURES = [
    "Region",
    "Soil_Type",
    "Crop",
    "Weather_Condition"
]

NUMERICAL_FEATURES = [
    "Rainfall_mm",
    "Temperature_Celsius",
    "Fertilizer_Used",
    "Irrigation_Used",
    "Days_to_Harvest"
]


# =========================
# 3. Chargement des données
# =========================

def load_data():

    dtypes = {
        col: "category"
        for col in CATEGORICAL_FEATURES
    }
    dtypes.update({
    "Fertilizer_Used": "bool",
    "Irrigation_Used": "bool",
    "Days_to_Harvest": "int16"
    })

    df = pd.read_csv(DATA_PATH, dtype=dtypes)

    print("\nChargement des données terminé")
    print("Dimensions :", df.shape)
    print("Valeurs manquantes :", df.isnull().sum().sum())
    print("Rendements négatifs :", (df[TARGET] < 0).sum())

    print(
        "Mémoire utilisée (Mo) :",
        round(df.memory_usage(deep=True).sum() / 1024**2, 2)
    )

    return df


# =========================
# 4. Nettoyage des données
# =========================

def clean_data(df):

    initial_rows = len(df)

    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    df.drop(
        index=df.index[df[TARGET] < 0],
        inplace=True
    )

    print("\nNettoyage des données terminé")
    print("Lignes initiales :", initial_rows)
    print("Lignes supprimées :", initial_rows - len(df))
    print("Dimensions finales :", df.shape)

    return df


# =========================
# 5. Séparation des données
# =========================

def split_data(df):

    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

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
        X_train_final,
        X_val,
        X_test,
        y_train_final,
        y_val,
        y_test
    )


# =========================
# 6. Preprocessing
# =========================

def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES
            )
        ]
    )


# =========================
# 7. Linear Regression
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


# =========================
# 8. Random Forest
# =========================

def train_random_forest(
    X_train,
    y_train,
    max_depth=12,
    min_samples_leaf=20
):

    pipeline = Pipeline(
        steps=[
            ("preprocessing", create_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=50,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=0.8,
                n_jobs=1,
                random_state=RANDOM_STATE
            ))
        ]
    )

    print("\nEntraînement Random Forest en cours...")
    print("max_depth :", max_depth)
    print("min_samples_leaf :", min_samples_leaf)

    pipeline.fit(X_train, y_train)

    print("Random Forest entraînée avec succès")

    return pipeline


# =========================
# 9. Évaluation des modèles
# =========================

def evaluate_model(model, X, y):

    y_pred = model.predict(X)

    rmse = np.sqrt(
        mean_squared_error(y, y_pred)
    )

    r2 = r2_score(y, y_pred)

    return float(rmse), float(r2)


# =========================
# 10. Hyperparameter Tuning
# =========================

def tune_random_forest(
    X_train,
    y_train,
    X_val,
    y_val
):

    results = []

    best_rmse = float("inf")
    best_model = None
    best_params = None

    for max_depth in [10, 16]:

        for min_samples_leaf in [10, 30]:

            pipeline = train_random_forest(
                X_train,
                y_train,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf
            )

            rmse, r2 = evaluate_model(pipeline, X_val, y_val)
            results.append({"max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "RMSE": rmse, "R2": r2})
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = pipeline
                best_params = {"max_depth": max_depth,
                               "min_samples_leaf": min_samples_leaf}
            del pipeline

    tuning_results = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    print(tuning_results.to_string(index=False))
    return best_model, best_params, tuning_results


# =========================
# 11. Sélection du meilleur modèle
# =========================

def select_best_model(models):

    best_name = min(
        models,
        key=lambda name: models[name]["rmse"]
    )

    best_model = models[best_name]["model"]

    print("\nSélection du meilleur modèle")
    print("Modèle sélectionné :", best_name)
    print(f"RMSE Validation : {models[best_name]['rmse']:.6f}")

    return best_name, best_model


# =========================
# 12. Enregistrement MLflow
# =========================

def log_experiments(
    models,
    tuning_results,
    best_model_name,
    best_model,
    rmse_test,
    r2_test,
    X_train,
    X_val,
    X_test
):

    mlflow.set_experiment(EXPERIMENT_NAME)

    # Modèles principaux
    for name in [
        "Linear Regression",
        "Random Forest initial"
    ]:

        info = models[name]

        with mlflow.start_run(
            run_name=name.replace(" ", "_")
        ):

            estimator = info["model"].named_steps["model"]

            mlflow.log_param(
                "model",
                type(estimator).__name__
            )

            mlflow.log_param("split_random_state", RANDOM_STATE)

            mlflow.log_params(
                estimator.get_params()
            )

            mlflow.log_metric("rmse_val", info["rmse"])
            mlflow.log_metric("r2_val", info["r2"])

    # Expériences de tuning
    for _, row in tuning_results.iterrows():

        depth = int(row["max_depth"])
        leaf = int(row["min_samples_leaf"])

        with mlflow.start_run(
            run_name=f"RF_depth_{depth}_leaf_{leaf}"
        ):

            mlflow.log_params({
                "model": "RandomForestRegressor",
                "n_estimators": 50,
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "max_features": 0.8,
                "random_state": RANDOM_STATE,
                "n_jobs": 1
            })

            mlflow.log_metric(
                "rmse_val", float(row["RMSE"])
            )

            mlflow.log_metric(
                "r2_val", float(row["R2"])
            )

    # Enregistrement du meilleur modèle
    with mlflow.start_run(run_name="Best_Model"):

        mlflow.log_params({
            "model": best_model_name,
            "random_state": RANDOM_STATE,
            "train_size": len(X_train),
            "validation_size": len(X_val),
            "test_size": len(X_test)
        })

        mlflow.log_params({
            f"model__{key}": value
            for key, value in
            best_model.named_steps["model"].get_params().items()
        })

        mlflow.log_metric(
            "rmse_val", models[best_model_name]["rmse"]
        )

        mlflow.log_metric(
            "r2_val", models[best_model_name]["r2"]
        )

        mlflow.log_metric("rmse_test", rmse_test)
        mlflow.log_metric("r2_test", r2_test)

        mlflow.log_table(
            tuning_results,
            artifact_file="tuning_results.json"
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=best_model,
            name="agricultural_model",
            input_example=X_train.head(5)
        )

        print("\nModèle enregistré dans MLflow")
        print("Model URI :", model_info.model_uri)


# =========================
# 13. Pipeline MLOps principal
# =========================

def main():

    print("Racine du projet :", PROJECT_ROOT)
    print("Dataset disponible :", DATA_PATH.exists())

    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Vérification du serveur avant entraînement
    with urlopen(
        MLFLOW_TRACKING_URI.rstrip("/") + "/health",
        timeout=30
    ) as response:
        print("MLflow disponible :", response.status == 200)

    # Chargement et nettoyage
    df = load_data()
    df = clean_data(df)

    # Séparation des données
    (
        X_train_final,
        X_val,
        X_test,
        y_train_final,
        y_val,
        y_test
    ) = split_data(df)

    del df

    # Linear Regression
    linear_model = train_linear_regression(
        X_train_final,
        y_train_final
    )

    rmse_val, r2_val = evaluate_model(
        linear_model,
        X_val,
        y_val
    )

    print("\nRésultats Linear Regression - Validation")
    print(f"RMSE : {rmse_val:.6f}")
    print(f"R² : {r2_val:.6f}")

    # Random Forest initial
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

    # Hyperparameter Tuning
    best_rf_model, best_rf_params, tuning_results = (
        tune_random_forest(
            X_train_final,
            y_train_final,
            X_val,
            y_val
        )
    )

    # Comparaison des modèles
    models = {
        "Linear Regression": {
            "model": linear_model,
            "rmse": rmse_val,
            "r2": r2_val
        },

        "Random Forest initial": {
            "model": rf_model,
            "rmse": rmse_rf,
            "r2": r2_rf
        },

        "Random Forest optimisé": {
            "model": best_rf_model,
            "rmse": float(tuning_results.iloc[0]["RMSE"]),
            "r2": float(tuning_results.iloc[0]["R2"])
        }
    }

    best_model_name, best_model = select_best_model(
        models
    )

    # Évaluation finale
    rmse_test, r2_test = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    print("\nÉvaluation finale sur Test")
    print("Meilleur modèle :", best_model_name)
    print(f"RMSE Test : {rmse_test:.6f}")
    print(f"R² Test : {r2_test:.6f}")

    # Enregistrement MLflow
    log_experiments(
        models,
        tuning_results,
        best_model_name,
        best_model,
        rmse_test,
        r2_test,
        X_train_final,
        X_val,
        X_test
    )

    print("\nPipeline MLOps terminé avec succès")


# =========================
# 14. Point d'entrée
# =========================

if __name__ == "__main__":
    main()