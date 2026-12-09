
# Agricultural Recommendation System

![CI/CD](https://github.com/anna-harba/agricultural-recommendation-system/actions/workflows/ci.yml/badge.svg)

## Project Overview

An end-to-end Machine Learning and MLOps project designed to predict agricultural crop yields and recommend suitable crops based on environmental and agricultural conditions.

The application combines predictive analytics, Machine Learning, REST API development, experiment tracking, containerization and automated CI/CD.

## Business Objectives

- Predict crop yields in tonnes per hectare.
- Identify suitable crops based on agricultural conditions.
- Support data-driven agricultural decision-making.
- Provide an accessible interface for end users.

## Dataset and Features

The project explores agricultural datasets covering crop yields, rainfall, temperature and pesticide usage.

The predictive model uses nine input features:

- Region
- Soil type
- Crop type
- Rainfall
- Temperature
- Fertilizer usage
- Irrigation usage
- Weather conditions
- Days to harvest

## Machine Learning

Three regression models were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Random Forest Performance

| Metric | Value |
|--------|-------|
| R² Score | 0.9151 |
| RMSE | 0.4952 |

Experiments, parameters, evaluation metrics and trained models are tracked using MLflow.

The API loads the configured MLflow model at startup.

## Application Features

### Crop Yield Prediction

Users enter agricultural conditions and select a crop to obtain an estimated yield in tonnes per hectare.

### Crop Recommendation

The system evaluates six crops under the same agricultural conditions:

- Wheat
- Rice
- Maize
- Barley
- Cotton
- Soybean

The application displays:

- The recommended crop
- The predicted yield
- A ranked comparison table
- A bar chart comparing predicted yields

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B -->|HTTP Requests| C[FastAPI]
    D[MLflow] -->|Model Loading| C
    C --> E[Machine Learning Pipeline]
    E --> F[Yield Prediction]
    E --> G[Crop Recommendation]
    F --> B
    G --> B
    D --> H[SQLite Database]
    D --> I[Model Artifacts]
```

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Containerization | Docker, Docker Compose |
| Testing | Pytest, Mock |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry |
| Version Control | Git, GitHub |

## Project Structure

```text
agricultural-recommendation-system/
├── .github/
│   └── workflows/
│       └── ci.yml
├── api/
│   ├── .dockerignore
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── streamlit/
│   ├── Dockerfile
│   ├── streamlit_app.py
│   └── requirements.txt
├── mlflow/
│   └── Dockerfile
├── notebooks/
│   └── 01_EDA_Fusion_Datasets.ipynb
├── tests/
│   └── test_api.py
├── .gitignore
├── compose.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

Each application service has its own directory and Docker build context.

## Installation

### Prerequisites

- Git
- Docker Desktop
- Docker Compose
- Access to the trained MLflow model and its artifacts

### Clone the repository

```bash
git clone https://github.com/anna-harba/agricultural-recommendation-system.git
cd agricultural-recommendation-system
```

### Prepare MLflow artifacts

The existing MLflow database and model artifacts must be available locally:

```text
mlflow.db
mlartifacts/
```

These resources are not included in the Git repository.

The configured MODEL_ID in compose.yaml must correspond to an available MLflow model.

### Build and start the services

```bash
docker compose build
docker compose up -d
```

### Check service status

```bash
docker compose ps -a
```

### Access the applications

| Service | URL |
|---------|-----|
| Streamlit | http://127.0.0.1:8501 |
| FastAPI Swagger | http://127.0.0.1:8000/docs |
| MLflow | http://127.0.0.1:5000 |

### Stop the services

```bash
docker compose stop
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | API welcome endpoint |
| POST | /predict | Predict crop yield |
| POST | /recommend | Recommend and rank crops |
| GET | /docs | Interactive API documentation |

## Automated Testing

The API is tested using Pytest and mock objects.

The test suite covers:

- API availability
- Crop yield prediction
- Crop recommendation
- Missing input fields
- Invalid input types
- Recommendation ranking
- Model error handling

### Run the tests

```bash
pip install -r api/requirements.txt
pip install pytest httpx
python -m pytest tests/ -v
```

Latest local validation: 7 tests passed.

## CI/CD Pipeline

GitHub Actions automates the testing, building and publication of Docker images.

```mermaid
flowchart LR
    A[Git Push] --> B[Test]
    B --> C[Build]
    C --> D[Deploy]
    D --> E[GitHub Container Registry]
```

### Test

- Install Python dependencies
- Execute automated API tests
- Stop the pipeline if tests fail

### Build

Build three independent Docker images:

- FastAPI
- Streamlit
- MLflow

### Deploy

Publish Docker images to GitHub Container Registry on the main branch.

Images are tagged with the commit SHA and the latest tag.

The deployment stage publishes container images. It does not currently deploy a publicly hosted application.

## MLOps Approach

- Experiment tracking with MLflow
- Model performance evaluation
- Model loading through MLflow
- Separation of frontend and backend services
- REST API development
- Independent Docker build contexts
- Multi-container orchestration
- Automated testing with mock objects
- CI/CD with GitHub Actions
- Versioned Docker images

## Model Limitations

Recommendations are based on predicted yield only.

Under the tested agricultural conditions, predicted yields for different crops are very similar.

A sensitivity test for Wheat produced the following results:

| Days to Harvest | Predicted Yield (t/ha) |
|-----------------|------------------------|
| 120 | 5.704 |
| 200 | 5.708 |

The difference is approximately 0.07%.

This indicates low sensitivity to harvest duration in this specific scenario.

Further analysis is required before generalizing this observation.

Small differences between predicted yields may not be agronomically significant.

## Future Improvements

- Further feature sensitivity analysis
- Crop-specific harvest duration
- Improved recommendation strategies
- Model performance monitoring
- Additional agricultural datasets
- Production deployment

## Project Status

Local Docker deployment and API testing validated.

CI/CD configured for automated testing, image building and publication.

Production hosting remains a future improvement.

## Author

**Anna Harba**

Data Analytics | Data Science | Machine Learning | MLOps

[GitHub Profile](https://github.com/anna-harba)
