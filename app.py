from datetime import datetime
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "mlmodel.pkl"

app = Flask(__name__)
CORS(app)


def load_model_bundle():
    with MODEL_PATH.open("rb") as file:
        loaded = pickle.load(file)

    if isinstance(loaded, dict) and "model" in loaded:
        return loaded

    # Backward compatibility for the original Render model, which only stored
    # the regression object. Item names are unavailable in that format.
    return {
        "model": loaded,
        "feature_columns": ["Weekend", "day_num", "weekend_squared", "day_num_squared", "reserved_1", "reserved_2"],
        "item_columns": [],
        "legacy": True,
    }


MODEL_BUNDLE = load_model_bundle()


def day_features(target_date: datetime) -> dict:
    weekday_num = target_date.weekday()
    weekend = 1 if weekday_num >= 5 else 0
    return {
        "Weekday_num": weekday_num,
        "Weekend": weekend,
        "day_name": target_date.strftime("%A"),
    }


def predict_for_date(target_date: datetime) -> dict:
    features = day_features(target_date)
    model = MODEL_BUNDLE["model"]

    if MODEL_BUNDLE.get("legacy"):
        day_num = features["Weekday_num"] + 1
        weekend = features["Weekend"]
        X = np.array([[weekend, day_num, weekend**2, day_num**2, 0, 0]])
    else:
        model_features = dict(MODEL_BUNDLE.get("latest_features", {}))
        model_features.update(
            {
                "Weekday_num": features["Weekday_num"],
                "Weekend": features["Weekend"],
                "Month": target_date.month,
                "Day": target_date.day,
                "WeekOfYear": target_date.isocalendar().week,
            }
        )
        X = pd.DataFrame(
            [[model_features[column] for column in MODEL_BUNDLE["feature_columns"]]],
            columns=MODEL_BUNDLE["feature_columns"],
        )

    prediction = np.maximum(np.round(model.predict(X)[0]).astype(int), 0)
    item_columns = MODEL_BUNDLE.get("item_columns", [])

    if item_columns:
        recommendations = dict(zip(item_columns, prediction.tolist()))
    else:
        recommendations = {"predicted_demand": int(prediction[0]) if prediction.size else 0}

    return {
        "date": target_date.date().isoformat(),
        "day_name": features["day_name"],
        "weekend": bool(features["Weekend"]),
        "model_name": MODEL_BUNDLE.get("model_name", "legacy_model"),
        "recommendations": recommendations,
    }


@app.route("/", methods=["GET"])
def index():
    date_value = request.args.get("date")
    target_date = datetime.fromisoformat(date_value) if date_value else datetime.today()
    prediction = predict_for_date(target_date)
    top_items = sorted(
        prediction["recommendations"].items(),
        key=lambda item: item[1],
        reverse=True,
    )[:20]
    return render_template("index.html", prediction=prediction, top_items=top_items)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    date_value = request.values.get("date")
    target_date = datetime.fromisoformat(date_value) if date_value else datetime.today()
    return jsonify(predict_for_date(target_date))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
