
# Image Python de base
FROM python:3.11-slim

# Dossier de travail
WORKDIR /app

# Copier les dépendances
COPY requirements.txt .

# Installer les bibliothèques
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code de l'API
COPY main.py ./api/main.py

# Port utilisé par FastAPI
EXPOSE 8000

# Démarrer l'API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
