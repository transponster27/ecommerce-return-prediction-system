# ecommerce-return-prediction-system
Built end-to-end ML system predicting e-commerce order returns (ROC-AUC 0.95). Synthetic dataset w/ injected feature signals to ColumnTransformer preprocessing to Random Forest to FastAPI/Pydantic API to Streamlit UI. Full pipeline: feature eng, CV benchmarking, serialization, deployment parity. Modular, reproducible, production-grade architecture.

# E-commerce Return Prediction System

This project implements an end-to-end machine learning system to predict whether an e-commerce order will be returned. It combines data processing, feature engineering, model training, and deployment into a modular and production-oriented pipeline using Python.

The system is designed not only to build a predictive model, but to demonstrate best practices in machine learning system design, including reproducibility, separation of concerns, and consistency between training and inference.

---

## Project Overview

The objective is to predict the probability that a given order will be returned based on structured features such as product details, user attributes, and transaction characteristics.

The dataset used is synthetic. To ensure meaningful learning, a probabilistic relationship between features and the target variable is introduced during training. This allows the model to capture realistic patterns such as higher return likelihood for discounted items, certain product categories, and specific customer segments.

---

## System Architecture

The system follows a layered architecture:

- Data Layer: Data loading, cleaning, and preparation
- Feature Layer: Derived features and behavioral indicators
- Model Layer: Machine learning pipeline with preprocessing and classification
- Inference Layer: Prediction wrapper for serving
- API Layer: FastAPI service exposing prediction endpoints
- Presentation Layer: Streamlit interface for user interaction

Flow:

User Input → Streamlit UI → FastAPI → Predictor → ML Pipeline → Prediction Output

---

## Key Features

- End-to-end machine learning pipeline using scikit-learn
- Pipeline-safe feature engineering using custom transformers
- Handling of mixed data types (numerical and categorical)
- Model comparison using cross-validation (Logistic Regression, Random Forest, Gradient Boosting)
- FastAPI backend with strict input validation using Pydantic
- Streamlit frontend for real-time predictions
- Modular and reusable project structure
- Robust error handling and type enforcement in API

---

## Feature Engineering

The system includes both raw and derived features:

- Price-based features: price per unit, discount ratio, actual price
- Behavioral flags: high discount, bulk order, young user
- Encoded categorical variables: product category, payment method, shipping method, etc.

All feature transformations are implemented inside the pipeline to ensure consistency between training and inference.

---

## Model Training

The training pipeline includes:

- Feature engineering via a custom transformer
- Preprocessing using ColumnTransformer:
  - Numerical features: imputation + scaling
  - Categorical features: imputation + one-hot encoding
- Model training using ensemble methods

Models evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

Example performance (ROC-AUC):

- Logistic Regression: 0.9585
- Random Forest: 0.9524
- Gradient Boosting: 0.9529

---

## Project Structure
project/
│
├── api/ # FastAPI application
├── app/ # Streamlit frontend
├── src/ # Core ML pipeline modules
│ ├── config.py
│ ├── data.py
│ ├── features.py
│ ├── preprocessing.py
│ ├── train.py
│ ├── predictor.py
│ └── schema.py
│
├── data/ # Dataset (optional or sample only)
├── notebooks/ # Experimentation notebook
├── requirements.txt
├── README.md
└── .gitignore


---

## Installation

Clone the repository:


git clone https://github.com/<your-username>/ecommerce-return-prediction-system.git
cd ecommerce-return-prediction-system


Install dependencies:


pip install -r requirements.txt


---

## Training the Model

Run the training pipeline:


python -m src.train


This will:

- Load and preprocess data
- Inject signal (for synthetic dataset)
- Train the model
- Evaluate performance
- Save the trained pipeline as `model.pkl`

---

## Running the API

Start the FastAPI server:


uvicorn api.main:app --reload


Access API documentation:


http://127.0.0.1:8000/docs


---

## Running the Application

Launch the Streamlit interface:


streamlit run app/streamlit.py


The app sends user input to the API and displays:

- Return probability
- Binary prediction
- Risk level classification

---

## Design Decisions

- Feature engineering is embedded inside the pipeline to avoid training–inference mismatch
- Synthetic data is augmented with controlled signal to enable meaningful model learning
- A predictor wrapper isolates inference logic from the API layer
- ColumnTransformer ensures clean handling of heterogeneous data
- Pydantic enforces strict schema validation for incoming requests

---

## Limitations

- The dataset is synthetic and may not reflect real-world distributions
- Injected signal may simplify the prediction problem
- No temporal or user-history features are included
- Model explainability is not yet implemented

---

## Future Improvements

- Integrate real-world e-commerce datasets
- Add model explainability (e.g., SHAP)
- Implement batch prediction endpoints
- Introduce experiment tracking (MLflow)
- Containerize application using Docker
- Deploy API and UI to cloud platforms

---

## Conclusion

This project demonstrates a complete machine learning workflow from data preparation to deployment. It emphasizes not only model performance but also system design, modularity, and reproducibility, which are essential for real-world machine learning applications.
