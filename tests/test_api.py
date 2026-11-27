
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Créer un modèle fictif pour les tests
mock_model = MagicMock()
mock_model.predict.return_value = [5.704]

# Remplacer le chargement du modèle MLflow
with patch("mlflow.sklearn.load_model", return_value=mock_model):
    from api.main import app

# Créer un client de test
client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Bienvenue dans l'API agricole"
    }
