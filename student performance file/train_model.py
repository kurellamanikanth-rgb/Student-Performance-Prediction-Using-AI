"""Train and save the Random Forest model used by the Flask application."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_DIR = BASE_DIR / "model"

FEATURES = [
    "school", "sex", "age", "address", "traveltime", "studytime",
    "failures", "schoolsup", "paid", "activities", "higher", "internet",
    "absences", "G1", "G2",
]
TARGET = "G3"


def main():
    data = pd.read_csv(DATA_PATH)
    x = data[FEATURES]
    y = data[TARGET]

    categorical_features = x.select_dtypes(include="object").columns.tolist()
    numerical_features = x.select_dtypes(exclude="object").columns.tolist()

    # Keep numerical columns first and encode each category separately. This
    # reproduces the feature order used in my model-comparison experiment.
    transformers = [
        (f"number_{feature}", "passthrough", [feature])
        for feature in numerical_features
    ]
    transformers += [
        (
            f"category_{feature}",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            [feature],
        )
        for feature in categorical_features
    ]
    preprocessor = ColumnTransformer(transformers=transformers)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(n_estimators=300, random_state=42),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline, x, y, cv=cross_validation, scoring="r2"
    )

    metrics = {
        "students": int(len(data)),
        "features": len(FEATURES),
        "model": "Random Forest Regressor",
        "trees": 300,
        "test_mae": round(mean_absolute_error(y_test, predictions), 3),
        "test_rmse": round(mean_squared_error(y_test, predictions) ** 0.5, 3),
        "test_r2": round(r2_score(y_test, predictions), 3),
        "cv_r2_mean": round(float(cv_scores.mean()), 3),
        "cv_r2_std": round(float(cv_scores.std()), 3),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "student_grade_model.joblib")
    (MODEL_DIR / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("Model training completed successfully.")
    for name, value in metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
