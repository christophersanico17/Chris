import argparse
import json
import pandas as pd
import joblib


def load_model_and_columns(model_path="models/rf_student_g3.pkl", cols_path="outputs/feature_columns.json"):
    model = joblib.load(model_path)
    with open(cols_path, "r") as f:
        cols = json.load(f)
    return model, cols


def preprocess_input(df, feature_cols):
    df_proc = pd.get_dummies(df, drop_first=True)
    # Reindex to feature columns used during training, filling missing with 0
    df_proc = df_proc.reindex(columns=feature_cols, fill_value=0)
    return df_proc


def predict_file(input_csv, output_csv):
    model, feature_cols = load_model_and_columns()
    df = pd.read_csv(input_csv, sep=';')
    X = preprocess_input(df.drop(columns=["G3"], errors='ignore'), feature_cols)
    preds = model.predict(X)
    df_out = df.copy()
    df_out["predicted_G3"] = preds
    df_out.to_csv(output_csv, index=False)
    print(f"Wrote predictions to {output_csv}")


def main():
    p = argparse.ArgumentParser(description="Predict G3 using trained student performance model")
    p.add_argument("input", help="Input CSV file (use same original columns, semicolon-separated)")
    p.add_argument("--output", default="outputs/predictions.csv", help="Output CSV file")
    args = p.parse_args()
    predict_file(args.input, args.output)


if __name__ == "__main__":
    main()
