📘 House Price Prediction API — FastAPI Deployment
1. 📌 Project Overview

This project implements a Machine Learning inference API using FastAPI.
The API predicts the price of a house based on four input features:

Square feet

Number of bedrooms

Number of bathrooms

Age of the house

This assignment follows the brief given in:
ML Model Inference with FastAPI – Class Assignment.

2. 🎯 Problem Description

We selected Option B – House Price Prediction.

The task involves:

Preparing or generating a dataset

Training a regression model

Saving the model (model.pkl)

Creating a FastAPI inference service

Testing via /docs

3. 🧠 Model Development
Dataset

Synthetic dataset of 500 samples was generated programmatically:

square_feet → random (500–3500)

bedrooms → random (1–5)

bathrooms → random (1–3)

age → random (0–40 years)

Model

Algorithm used: LinearRegression (scikit-learn)
Reason:

Fast, simple, high interpretability

Suitable for numeric continuous prediction

Evaluation Results

MSE: (varies for each run)

R²: typically around 0.90+

Saved Model

The trained model was saved as:

model.pkl


This file is loaded by FastAPI on startup.

4. ⚡ FastAPI Endpoints
GET /

Health check
Response example:

{
  "status": "healthy",
  "message": "House Price Prediction API is running"
}

POST /predict

Takes 4 features and returns price prediction.

Example Request:

{
  "square_feet": 1500,
  "bedrooms": 3,
  "bathrooms": 2,
  "age": 10
}


Example Response:

{
  "prediction": 275000.12,
  "confidence": null
}

GET /model-info

Returns model metadata.

Example:

{
  "model_type": "LinearRegression",
  "problem_type": "regression",
  "features": ["square_feet", "bedrooms", "bathrooms", "age"],
  "target": "price"
}

5. ▶️ How to Run the Application
Install dependencies
pip install -r requirements.txt

Run FastAPI server
uvicorn main:app --reload

Open API documentation
http://localhost:8000/docs

6. 🧪 Example Screenshots

(You should insert your Swagger UI screenshots here for the report)

GET /

POST /predict

GET /model-info

7. 📦 Repository Contents
main.py            → FastAPI application
model.pkl          → Trained ML model
train_model.ipynb  → Model training notebook
requirements.txt   → Project dependencies
README.md          → Project documentation

END OF README