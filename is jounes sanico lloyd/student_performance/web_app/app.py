
from flask import Flask, render_template, request, send_file, redirect, url_for
import io
import os
import pandas as pd
import joblib
import json

app = Flask(__name__)


def load_model_and_columns():
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    model_path = os.path.join(base, "models", "rf_student_g3.pkl")
    cols_path = os.path.join(base, "outputs", "feature_columns.json")
    model = joblib.load(model_path)
    with open(cols_path, "r") as f:
        cols = json.load(f)
    return model, cols


def preprocess_input(df, feature_cols):
    df_proc = pd.get_dummies(df, drop_first=True)
    df_proc = df_proc.reindex(columns=feature_cols, fill_value=0)
    return df_proc


model, feature_cols = load_model_and_columns()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return redirect(url_for("index"))
    f = request.files["file"]
    if f.filename == "":
        return redirect(url_for("index"))
    # Expect semicolon-separated CSV same as training data
    df = pd.read_csv(f, sep=';')
    X = preprocess_input(df.drop(columns=["G3"], errors='ignore'), feature_cols)
    preds = model.predict(X)
    df_out = df.copy()
    df_out["predicted_G3"] = preds
    csv_buf = io.StringIO()
    df_out.to_csv(csv_buf, index=False)
    mem = io.BytesIO(csv_buf.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="predictions.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
