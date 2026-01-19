# Iris Classification API

## Problem Description
This project deploys a machine learning model using FastAPI to classify iris flowers into three species: Setosa, Versicolor, and Virginica.

## Dataset
Scikit-learn Iris Dataset

## Model
- Algorithm: Logistic Regression
- Problem Type: Multi-class Classification

## API Endpoints

### GET /
Health check endpoint

### POST /predict
Predicts iris flower species

Example Input:
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
