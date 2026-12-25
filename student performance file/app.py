
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "student_grade_model.joblib"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "The trained model was not found. Run 'python train_model.py' first."
    )

model = joblib.load(MODEL_PATH)

FEATURE_RULES = {
    "school": {"type": "category", "values": ["GP", "MS"]},
    "sex": {"type": "category", "values": ["F", "M"]},
    "age": {"type": "number", "min": 15, "max": 22},
    "address": {"type": "category", "values": ["U", "R"]},
    "traveltime": {"type": "number", "min": 1, "max": 4},
    "studytime": {"type": "number", "min": 1, "max": 4},
    "failures": {"type": "number", "min": 0, "max": 4},
    "schoolsup": {"type": "category", "values": ["yes", "no"]},
    "paid": {"type": "category", "values": ["yes", "no"]},
    "activities": {"type": "category", "values": ["yes", "no"]},
    "higher": {"type": "category", "values": ["yes", "no"]},
    "internet": {"type": "category", "values": ["yes", "no"]},
    "absences": {"type": "number", "min": 0, "max": 93},
    "G1": {"type": "number", "min": 0, "max": 20},
    "G2": {"type": "number", "min": 0, "max": 20},
}


def validate_student(data):
    """Validate and convert the values received from the web form."""
    cleaned = {}

    for feature, rule in FEATURE_RULES.items():
        if feature not in data:
            raise ValueError(f"Missing value: {feature}")

        value = data[feature]

        if rule["type"] == "category":
            if value not in rule["values"]:
                raise ValueError(f"Invalid value for {feature}")
            cleaned[feature] = value
        else:
            try:
                number = int(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{feature} must be a whole number") from error

            if number < rule["min"] or number > rule["max"]:
                raise ValueError(
                    f"{feature} must be between {rule['min']} and {rule['max']}"
                )
            cleaned[feature] = number

    return cleaned


def grade_message(prediction):
    """Return a simple project-defined interpretation of the predicted grade."""
    if prediction < 10:
        return "The student may need additional academic support.", "support"
    if prediction < 14:
        return "The student is predicted to achieve a pass-level grade.", "pass"
    return "The student is predicted to achieve a strong grade.", "strong"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        student = validate_student(request.get_json(silent=True) or {})
        student_frame = pd.DataFrame([student])
        prediction = float(model.predict(student_frame)[0])
        prediction = round(max(0, min(20, prediction)), 1)
        message, level = grade_message(prediction)

        return jsonify(
            {
                "predicted_grade": prediction,
                "message": message,
                "level": level,
            }
        )
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "The prediction could not be completed."}), 500


if __name__ == "__main__":
    app.run(debug=True)
