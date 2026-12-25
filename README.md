Student Grade Prediction System

A full-stack machine learning web application built with Flask and Scikit-learn that predicts a student's final mathematics grade (G3, out of 20) using 15 school-accessible student attributes.

   

Overview

This project trains a Random Forest Regressor on 395 student records (data/student-mat.csv) and serves real-time predictions through a clean web interface. The model relies strictly on school-accessible academic and demographic data available during the course—avoiding intrusive personal lifestyle variables while maintaining strong predictive performance.

Key Features

Interactive Web Interface: Responsive HTML/CSS/JS form for entering student details and viewing instant predictions.

Strict Input Validation: Server-side validation in Flask ensures all categorical and numerical inputs fall within valid ranges before inference.

Actionable Grade Interpretation: Automatically categorizes predicted scores (0–20) into three clear academic tiers:

Support (< 10): The student may need additional academic support.

Pass (10 – 13.9): The student is predicted to achieve a pass-level grade.

Strong (>= 14): The student is predicted to achieve a strong grade.

Reproducible ML Pipeline: End-to-end Scikit-learn Pipeline with automated preprocessing, 5-fold cross-validation, and metric logging.

Tech Stack

Layer

Technologies

Frontend

HTML5, CSS3, Vanilla JavaScript

Backend

Python, Flask (3.1.1)

Machine Learning

Scikit-learn (1.6.1), Pandas (2.2.3), NumPy (2.2.6), Joblib (1.5.1)

Project Structure

├── data/
│   └── student-mat.csv            # Dataset containing 395 student records
├── model/
│   ├── student_grade_model.joblib # Saved Scikit-learn pipeline (generated)
│   └── model_metrics.json         # Evaluation metrics (generated)
├── static/
│   ├── style.css                  # Styling and layout
│   └── script.js                  # Form submission and DOM updates
├── templates/
│   └── index.html                 # Main web page and input form
├── app.py                         # Flask server, validation, and /predict API
├── train_model.py                 # Model training, evaluation, and export script
├── requirements.txt               # Python dependencies
├── .gitignore                     # Ignored files (.venv, __pycache__, *.pyc)
└── README.md

Input Features

The model uses 15 features validated by app.py before prediction:

Feature

Type

Allowed Values / Range

Description

school

Categorical

GP, MS

Student's school

sex

Categorical

F, M

Student's sex

age

Numerical

15 – 22

Student's age

address

Categorical

U, R

Home address type (Urban / Rural)

traveltime

Numerical

1 – 4

Home to school travel time

studytime

Numerical

1 – 4

Weekly study time

failures

Numerical

0 – 4

Number of past class failures

schoolsup

Categorical

yes, no

Extra educational support

paid

Categorical

yes, no

Extra paid classes within the course subject

activities

Categorical

yes, no

Extra-curricular activities

higher

Categorical

yes, no

Wants to take higher education

internet

Categorical

yes, no

Internet access at home

absences

Numerical

0 – 93

Number of school absences

G1

Numerical

0 – 20

First period grade

G2

Numerical

0 – 20

Second period grade

Target Variable: G3 — Final mathematics grade (0 – 20).

Model & Training Pipeline

Running train_model.py executes the following workflow:

Preprocessing: Uses a ColumnTransformer that passes numerical columns through directly and applies OneHotEncoder(drop="first", handle_unknown="ignore") to each categorical feature.

Model: Trains a RandomForestRegressor(n_estimators=300, random_state=42) inside a Scikit-learn Pipeline.

Evaluation: Evaluates performance on an 80/20 train-test split (random_state=42) and runs 5-fold cross-validation (KFold(n_splits=5, shuffle=True, random_state=42)).

Artifacts: Saves the trained pipeline to model/student_grade_model.joblib and exports test_mae, test_rmse, test_r2, cv_r2_mean, and cv_r2_std to model/model_metrics.json.

Getting Started

Prerequisites

Python 3.10 or higher

pip

1. Clone the Repository

git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

2. Create and Activate a Virtual Environment

Windows (PowerShell):

python -m venv .venv
.\.venv\Scripts\Activate.ps1

macOS / Linux:

python3 -m venv .venv
source .venv/bin/activate

3. Install Dependencies

pip install -r requirements.txt

4. Train the Model

(Required before starting the app for the first time)

python train_model.py

5. Run the Flask Application

python app.py

Open your browser and navigate to http://127.0.0.1:5000. Enter the student details and click Predict Final Grade. Press Ctrl + C in the terminal to stop the server.

API Reference

POST /predict

Accepts a JSON payload containing all 15 student features and returns the predicted final grade along with an interpretation.

Example Request:

{
  "school": "GP",
  "sex": "F",
  "age": 17,
  "address": "U",
  "traveltime": 1,
  "studytime": 2,
  "failures": 0,
  "schoolsup": "no",
  "paid": "no",
  "activities": "yes",
  "higher": "yes",
  "internet": "yes",
  "absences": 4,
  "G1": 14,
  "G2": 15
}

Example Response (200 OK):

{
  "predicted_grade": 15.2,
  "message": "The student is predicted to achieve a strong grade.",
  "level": "strong"
}

Error Response (400 Bad Request):

{
  "error": "G1 must be between 0 and 20"
}
