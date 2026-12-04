
import pytest

from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ==========================================
# MOCK MODEL
# ==========================================

mock_model = MagicMock()

mock_model.predict.return_value = [5.704]

# Remplacer le chargement du modèle MLflow
with patch(
    "mlflow.sklearn.load_model",
    return_value=mock_model
):
    from api.main import app


client = TestClient(app)


# ==========================================
# INITIALISATION DU MOCK AVANT CHAQUE TEST
# ==========================================

@pytest.fixture(autouse=True)
def reset_mock_model():

    mock_model.reset_mock()
    mock_model.predict.side_effect = None
    mock_model.predict.return_value = [5.704]


# ==========================================
# MOCK DATA
# ==========================================

@pytest.fixture
def predict_data():

    return {
        "Region": "North",
        "Soil_Type": "Loamy",
        "Crop": "Wheat",
        "Rainfall_mm": 500.0,
        "Temperature_Celsius": 25.0,
        "Fertilizer_Used": True,
        "Irrigation_Used": True,
        "Weather_Condition": "Sunny",
        "Days_to_Harvest": 120
    }


@pytest.fixture
def recommend_data(predict_data):

    data = predict_data.copy()

    data.pop("Crop")

    return data


# ==========================================
# TEST 1 : PAGE D'ACCUEIL
# ==========================================

def test_root():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Bienvenue dans l'API agricole"
    }


# ==========================================
# TEST 2 : PREDICTION
# ==========================================

def test_predict(predict_data):

    response = client.post(
        "/predict",
        json=predict_data
    )

    assert response.status_code == 200

    result = response.json()

    assert result["crop"] == "Wheat"

    assert result["predicted_yield"] == 5.704

    mock_model.predict.assert_called_once()

    # Vérifier les données transmises au modèle
    df = mock_model.predict.call_args.args[0]

    assert df.iloc[0]["Crop"] == "Wheat"

    assert df.iloc[0]["Days_to_Harvest"] == 120


# ==========================================
# TEST 3 : RECOMMANDATION
# ==========================================

def test_recommend(recommend_data):

    response = client.post(
        "/recommend",
        json=recommend_data
    )

    assert response.status_code == 200

    result = response.json()

    assert "recommended_crop" in result

    assert "predicted_yield" in result

    assert "all_predictions" in result

    assert len(result["all_predictions"]) == 6

    assert result["predicted_yield"] == 5.704

    assert mock_model.predict.call_count == 6

    expected_crops = {
        "Rice", "Maize", "Wheat",
        "Barley", "Soybean", "Cotton"
    }

    returned_crops = {
        item["Crop"]
        for item in result["all_predictions"]
    }

    assert returned_crops == expected_crops


# ==========================================
# TEST 4 : CHAMP MANQUANT
# ==========================================

def test_predict_missing_field(predict_data):

    predict_data.pop("Crop")

    response = client.post(
        "/predict",
        json=predict_data
    )

    assert response.status_code == 422

    mock_model.predict.assert_not_called()


# ==========================================
# TEST 5 : TYPE DE DONNEE INCORRECT
# ==========================================

def test_predict_invalid_type(predict_data):

    predict_data["Rainfall_mm"] = "invalid"

    response = client.post(
        "/predict",
        json=predict_data
    )

    assert response.status_code == 422

    mock_model.predict.assert_not_called()


# ==========================================
# TEST 6 : CLASSEMENT DES CULTURES
# ==========================================

def test_recommend_ranking(recommend_data):

    # Simuler un rendement différent par culture
    mock_yields = {
        "Rice": 3.2,
        "Maize": 4.5,
        "Wheat": 6.8,
        "Barley": 4.1,
        "Soybean": 5.7,
        "Cotton": 3.9
    }

    def fake_predict(df):

        crop = df.iloc[0]["Crop"]

        return [mock_yields[crop]]

    mock_model.predict.side_effect = fake_predict

    response = client.post(
        "/recommend",
        json=recommend_data
    )

    assert response.status_code == 200

    result = response.json()

    assert result["recommended_crop"] == "Wheat"

    assert result["predicted_yield"] == 6.8

    expected_order = [
        "Wheat",
        "Soybean",
        "Maize",
        "Barley",
        "Cotton",
        "Rice"
    ]

    actual_order = [
        item["Crop"]
        for item in result["all_predictions"]
    ]

    assert actual_order == expected_order


# ==========================================
# TEST 7 : ERREUR DU MODELE
# ==========================================

def test_model_error(predict_data):

    mock_model.predict.side_effect = RuntimeError(
        "Model prediction failed"
    )

    error_client = TestClient(
        app,
        raise_server_exceptions=False
    )

    response = error_client.post(
        "/predict",
        json=predict_data
    )

    assert response.status_code == 500
