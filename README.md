# Mental Health Treatment-Seeking Prediction (OSMI 2016)

This project applies supervised machine learning techniques to predict whether individuals working in the technology sector have sought professional mental health treatment. The analysis is based on the **OSMI Mental Health in Tech Survey (2016)** and focuses on building reproducible, ethical, and interpretable ML pipelines.

## Project Overview

Mental health remains a sensitive and critical issue in the technology industry.  
This project explores how workplace factors, personal history, and organisational support relate to treatment-seeking behaviour.

The workflow includes:
- Data cleaning and preprocessing
- Feature engineering and dimensionality reduction
- Pipeline-based machine learning models
- Model comparison using robust evaluation metrics
- Ethical analysis of sensitive survey data

##  Repository Structure
mental-health-treatment-seeking-ml/
├── src/
│ └── mental_health_ml.py # Python implementation of the ML pipeline
├── data/
│ └── mental-health-in-tech-2016.csv
├── reports/
│ └── Machine_Learning_Assignment_25034972.pdf
├── README.md
├── requirements.txt
└── .gitignore

## Dataset

- **Source:** OSMI – Mental Health in Tech Survey (2016)
- **Type:** Self-reported survey data
- **Target variable:** Whether the respondent has sought mental health treatment
- **Features include:**  
  - Workplace support indicators  
  - Mental health history  
  - Perceived work interference  
  - Demographic and employment-related factors  

The dataset contains sensitive personal information and is analysed strictly at an aggregate level.

## Preprocessing & Feature Engineering

The project uses **scikit-learn Pipelines** to ensure reproducibility:

- Missing value handling using `SimpleImputer`
- Categorical encoding with `OneHotEncoder`
- Numerical feature scaling using `StandardScaler`
- Low-variance feature removal (`VarianceThreshold`)
- Dimensionality reduction using **PCA**
- Column-wise transformations using `ColumnTransformer`

## Models Implemented

The following models are trained and evaluated:

- **Logistic Regression** (baseline, interpretable model)
- **Random Forest Classifier**
- **Gradient Boosting Classifier**

Hyperparameter tuning is performed using:
- `GridSearchCV`
- `RandomizedSearchCV`

## Evaluation Metrics

Model performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- McNemar’s statistical test (model comparison)

This ensures both **predictive performance** and **statistical reliability**.

## How to Run the Project

### Install dependencies
```bash
pip install -r requirements.txt

