
# 🌱 Agricultural Recommendation System

![CI/CD](https://github.com/anna-harba/agricultural-recommendation-system/actions/workflows/ci.yml/badge.svg)

## Project Overview

An end-to-end Machine Learning and MLOps project designed to predict agricultural crop yields and recommend crops based on environmental and agricultural conditions.

The project covers exploratory data analysis, data preprocessing, model training, hyperparameter optimization, experiment tracking, REST API development, containerization and automated CI/CD.

## Business Objectives

- Predict crop yields in tonnes per hectare.
- Compare crops under identical agricultural conditions.
- Identify the main factors associated with agricultural productivity.
- Support data-driven agricultural decision-making.
- Provide an accessible interface for end users.

## Dataset and Features

The exploratory analysis includes agricultural datasets covering crop yields, rainfall, temperature and pesticide usage.

The final predictive model is trained on the Agriculture Crop Yield dataset.

| Dataset information | Value |
|---|---:|
| Initial observations | 1,000,000 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Negative yield observations removed | 231 |
| Final observations | 999,769 |
| Input features | 9 |

### Input Features

| Feature | Type |
|---|---|
| Region | Categorical |
| Soil_Type | Categorical |
| Crop | Categorical |
| Rainfall_mm | Numerical |
| Temperature_Celsius | Numerical |
| Fertilizer_Used | Boolean |
| Irrigation_Used | Boolean |
| Weather_Condition | Categorical |
| Days_to_Harvest | Numerical |

Target variable: `Yield_tons_per_hectare`.

## Data Preprocessing

The preprocessing pipeline includes:

- Removal of duplicate observations.
- Handling of missing values.
- Removal of negative yield values.
- One-hot encoding of categorical variables.
- Standardization of numerical variables.
- Separation into training, validation and test datasets.

| Dataset | Observations | Proportion |
|---|---:|---:|
| Training | 639,852 | 64% |
| Validation | 159,963 | 16% |
| Test | 199,954 | 20% |

The preprocessing and regression model are combined into a Scikit-learn Pipeline to ensure consistent transformations during training and inference.

## Machine Learning

Three regression algorithms were explored during the notebook experiments:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

The automated training pipeline compares Linear Regression with an initial and optimized Random Forest.

### Final Model Selection

Linear Regression was selected based on its validation performance, simplicity and computational efficiency.

### Final Model Performance

| Metric | Validation | Test |
|---|---:|---:|
| RMSE (t/ha) | 0.499273 | 0.499275 |
| R² | 0.913113 | 0.913232 |

The final model explains approximately 91.3% of the observed yield variance on the test dataset.

The test RMSE is approximately 0.499 tonnes per hectare.

### Random Forest Optimization

The automated pipeline evaluates four combinations of hyperparameters:

| Hyperparameter | Tested values |
|---|---|
| max_depth | 10, 16 |
| min_samples_leaf | 10, 30 |

The final model is selected using validation RMSE and subsequently evaluated on the test dataset.

## Feature Analysis

The analysis identified the following main predictive factors:

1. Rainfall
2. Fertilizer usage
3. Irrigation usage
4. Temperature

Crop type and harvest duration have relatively limited influence in the fitted Linear Regression model.

These findings describe statistical associations in the available dataset and should not be interpreted as causal effects.

## Automated MLOps Training Pipeline

The training workflow is implemented in:

`training/train.py`

The script automates:

1. Data loading
2. Data cleaning
3. Dataset splitting
4. Feature preprocessing
5. Linear Regression training
6. Random Forest training
7. Hyperparameter optimization
8. Validation and model selection
9. Final test evaluation
10. Experiment tracking and model logging with MLflow

```mermaid
flowchart TD
    A[Raw Agricultural Data] --> B[Data Cleaning]
    B --> C[Train Validation Test Split]
    C --> D[Preprocessing Pipeline]
    D --> E[Model Training]
    E --> F[Hyperparameter Optimization]
    F --> G[Validation and Model Selection]
    G --> H[Test Evaluation]
    H --> I[MLflow Model Logging]
    I --> J[FastAPI Inference]
```

## MLflow Experiment Tracking

MLflow tracks:

- Model configurations
- Hyperparameters
- Validation metrics
- Test metrics
- Model artifacts
- Training experiments

Automated experiment:

`Agricultural_MLOps_Pipeline`

### Final Model Information

| Parameter | Value |
|---|---|
| Model | Linear Regression |
| Random state | 42 |
| Run ID | b728c48acb094988a0521a0b0119c15b |
| Model ID | m-bb25edaba277456bbbe9d8b14b0a84ca |

The API loads the selected MLflow model at startup.

## Application Features

### Crop Yield Prediction

Users select a crop and enter agricultural conditions through an interactive Streamlit form.

The application sends an HTTP request to FastAPI and displays the predicted yield in tonnes per hectare.

### Crop Recommendation

The system evaluates six crops under identical agricultural conditions:

- Wheat
- Rice
- Maize
- Barley
- Cotton
- Soybean

The application displays:

- The crop with the highest predicted yield
- The predicted yield
- A ranked comparison table
- A bar chart comparing crop yields
- Information about model limitations

The interface includes sliders, selection menus, checkboxes and an extrapolation warning for harvest durations outside the observed dataset range.

Streamlit contains no model training or inference logic. Predictions are generated by FastAPI.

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
    J[Automated Training Script] --> D
```

## Technology Stack

| Category | Technologies |
|---|---|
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
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── streamlit/
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
├── mlflow/
│   └── Dockerfile
├── notebooks/
│   └── 01_EDA_Fusion_Datasets.ipynb
├── training/
│   └── train.py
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
- Python 3.11
- Docker Desktop or Docker Engine
- Docker Compose
- Access to the agricultural dataset for training
- Access to the trained MLflow model for inference

### Clone the Repository

```bash
git clone https://github.com/anna-harba/agricultural-recommendation-system.git
cd agricultural-recommendation-system
```

### Prepare the Data

To reproduce model training, place the original dataset at the path configured in `training/train.py`:

```text
OC-20250526T142605Z-1-001/
└── OC/
    └── Agriculture Crop Yield/
        └── crop_yield.csv
```

The original datasets are not included in the Git repository.

### Prepare MLflow Artifacts

To reuse the existing trained model, the following resources must be available locally:

```text
mlflow.db
mlartifacts/
```

These resources are not included in the Git repository.

The configured `MODEL_ID` in `compose.yaml` must correspond to an available MLflow model.

### Reproduce Model Training

Start the MLflow service:

```bash
docker compose up -d mlflow
```

Wait until MLflow is healthy:

```bash
docker compose ps -a
```

Install the Python dependencies:

```bash
pip install -r api/requirements.txt
```

Run the automated training pipeline:

```bash
python training/train.py
```

After training, retrieve the new model ID from MLflow and update the model configuration in `compose.yaml` and the default value in `api/main.py` if necessary.

Training the Random Forest models may require significant CPU time and memory.

### Build and Start the Application

```bash
docker compose up -d --build
```

### Check Service Status

```bash
docker compose ps -a
```

MLflow must be healthy before FastAPI loads the trained model.

### Access the Applications

| Service | URL |
|---|---|
| Streamlit | http://127.0.0.1:8501 |
| FastAPI Swagger | http://127.0.0.1:8000/docs |
| MLflow | http://127.0.0.1:5000 |

### Stop the Services

```bash
docker compose stop
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API welcome endpoint |
| POST | /predict | Predict crop yield |
| POST | /recommend | Recommend and rank crops |
| GET | /docs | Interactive API documentation |

### Prediction Request Example

```json
{
  "Region": "North",
  "Soil_Type": "Clay",
  "Crop": "Wheat",
  "Rainfall_mm": 500,
  "Temperature_Celsius": 25,
  "Fertilizer_Used": true,
  "Irrigation_Used": true,
  "Weather_Condition": "Sunny",
  "Days_to_Harvest": 120
}
```

### Prediction Response Example

```json
{
  "crop": "Wheat",
  "predicted_yield": 5.704
}
```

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

### Run the Tests

```bash
pip install -r api/requirements.txt
pip install pytest httpx
python -m pytest tests/ -v
```

Previous local validation: 7 tests passed.

The prediction and recommendation endpoints were also tested with the actual trained model inside Docker.

## CI/CD Pipeline

GitHub Actions automates testing, Docker image building and image publication.

```mermaid
flowchart LR
    A[Git Push] --> B[Test]
    B --> C[Build]
    C --> D[Deploy]
    D --> E[GitHub Container Registry]
```

### Test

- Install Python dependencies.
- Execute automated API tests.
- Stop the pipeline if tests fail.

### Build

Build three independent Docker images:

- FastAPI
- Streamlit
- MLflow

### Deploy

Publish Docker images to GitHub Container Registry on the main branch.

Images are tagged with the commit SHA and the latest tag.

The deployment stage publishes container images. It does not currently deploy a publicly hosted application.

## Model Limitations

### Limited Crop Differentiation

A recommendation test using the final model produced the following results:

| Crop | Predicted Yield (t/ha) |
|---|---:|
| Barley | 5.7075 |
| Rice | 5.7068 |
| Cotton | 5.7068 |
| Maize | 5.7047 |
| Soybean | 5.7044 |
| Wheat | 5.7042 |

The difference between the highest and lowest predicted yields is approximately 3.3 kg per hectare.

Such small differences may not be agronomically significant.

The additive Linear Regression model does not explicitly capture interactions between crop type and agricultural conditions. Therefore, its ability to adapt crop rankings to different scenarios is limited.

### Harvest Duration Sensitivity

A previous sensitivity test for Wheat produced:

| Days to Harvest | Predicted Yield (t/ha) |
|---|---:|
| 120 | 5.704 |
| 200 | 5.708 |

The difference is approximately 0.07%.

The observed dataset contains harvest durations between 60 and 149 days.

A prediction at 200 days represents extrapolation beyond the observed data range and must be interpreted with caution.

### Economic Limitations

Recommendations are based on predicted yield only.

The system does not account for:

- Production costs
- Market prices
- Crop profitability
- Water consumption costs
- Environmental impact

Consequently, the highest predicted yield does not necessarily correspond to the most profitable crop.

## Business Recommendations

- Monitor rainfall and water availability.
- Evaluate irrigation requirements according to local conditions.
- Optimize fertilizer usage with agronomic expertise.
- Consider crop-specific growth requirements.
- Avoid relying exclusively on small predicted yield differences.
- Combine yield predictions with economic and environmental information before making agricultural decisions.

## Future Improvements

- Integrate crop-specific harvest durations.
- Collect more representative agricultural data.
- Investigate interactions between crops and environmental conditions.
- Improve recommendation strategies.
- Integrate production costs and market prices.
- Add model performance monitoring and data drift detection.
- Extend automated integration testing.
- Deploy the application to a production hosting platform.

## Project Status

- Exploratory data analysis completed.
- Automated MLOps training pipeline executed successfully.
- Final Linear Regression model logged in MLflow.
- FastAPI prediction and recommendation endpoints validated.
- Docker Compose orchestration implemented.
- Streamlit prediction and recommendation validated.
- CI/CD configured for automated testing, image building and publication.

Production hosting remains a future improvement.

## Author

**Anna Harba**

Data Analytics | Data Science | Machine Learning | MLOps

[GitHub Profile](https://github.com/anna-harba)
