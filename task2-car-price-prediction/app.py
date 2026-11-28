import os, json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

model = joblib.load(os.path.join(MODEL_DIR, "car_price_model.joblib"))

# Must match the year used for Car_Age in the notebook
REFERENCE_YEAR = 2026
meta_path = os.path.join(MODEL_DIR, "model_meta.json")
if os.path.exists(meta_path):
    with open(meta_path) as f:
        REFERENCE_YEAR = json.load(f)["reference_year"]

app = Flask(__name__)


def build_input(data):
    row = {
        "Present_Price": float(data["present_price"]),
        "Kms_Driven": float(data["kms_driven"]),
        "Owner": int(data["owner"]),
        "Car_Age": max(0, REFERENCE_YEAR - int(data["year"])),
        "Fuel_Type": data["fuel_type"],
        "Seller_Type": data["seller_type"],
        "Transmission": data["transmission"],
    }
    return pd.DataFrame([row])


def predict_price(data):
    price = float(model.predict(build_input(data))[0])
    return round(max(price, 0), 2)


@app.route("/")
def home():
    return render_template("index.html", prediction=None, error=None, form={})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        price = predict_price(request.form)
        return render_template("index.html", prediction=price, error=None,
                               form=request.form)
    except (KeyError, ValueError) as e:
        return render_template("index.html", prediction=None,
                               error=f"Please check your inputs ({e})",
                               form=request.form)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        return jsonify({"predicted_price_lakhs": predict_price(request.get_json())})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)