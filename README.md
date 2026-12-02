# Agricultural Recommendation System

## Project Overview

An end-to-end Machine Learning and MLOps project designed to predict agricultural crop yields and recommend suitable crops based on environmental and agricultural conditions.

The application combines predictive analytics, Machine Learning, API development, experiment tracking and containerized deployment.

## Business Objectives

- Predict crop yields in tonnes per hectare.
- Identify suitable crops based on agricultural conditions.
- Support data-driven agricultural decision-making.
- Provide an accessible interface for end users.

## Dataset and Features

The project explores agricultural datasets covering crop yields, rainfall, temperature and pesticide usage.

The predictive model uses the following features:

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

### Best Model Performance

| Metric | Random Forest |
|--------|---------------|
| R² Score | 0.9151 |
| RMSE | 0.4952 |

Random Forest was selected based on its predictive performance.

## Application Features

### Crop Yield Prediction

Users enter agricultural conditions and select a crop to obtain an estimated yield in tonnes per hectare.

### Crop Recommendation

The system evaluates different crops under the same agricultural conditions and ranks them according to their predicted yields.

## System Architecture

```mermaid
flowchart TD
    A[Streamlit Interface] --> B[FastAPI]
    B --> C[Machine Learning Model]
    D[MLflow] --> C
    C --> E[Yield Prediction]
    C --> F[Crop Recommendation]
    E --> A
    F --> A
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
| Containerization | Docker, Docker Compose |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
agricultural-recommendation-system/
├── api/
├── tests/
├── 01_EDA_Fusion_Datasets.ipynb
├── Dockerfile
├── Dockerfile.mlflow
├── Dockerfile.streamlit
├── compose.yaml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/anna-harba/agricultural-recommendation-system.git
cd agricultural-recommendation-system
```

Start the Docker services:

```bash
docker compose up --build -d
```

## MLOps Approach

- Machine Learning experiment tracking with MLflow
- Model performance evaluation
- Separation of frontend and backend services
- REST API development
- Containerized application deployment
- Automated testing

## Future Improvements

- CI/CD pipeline with GitHub Actions
- Production deployment
- Model performance monitoring
- Additional agricultural datasets
- Improved recommendation strategies

## Project Status

Under active development.

## Author

**Anna Harba**

Data Analytics | Data Science | Machine Learning | MLOps

[GitHub Profile](https://github.com/anna-harba)
