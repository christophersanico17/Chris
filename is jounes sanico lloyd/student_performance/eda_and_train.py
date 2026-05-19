import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib


def load_data(path="data/student-mat.csv"):
    return pd.read_csv(path, sep=';')


def preprocess(df):
    X = df.drop(columns=["G3"])
    X = pd.get_dummies(X, drop_first=True)
    y = df["G3"]
    return X, y


def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)


def save_plots(df, model, X_train, feature_names):
    # Histogram of target
    plt.figure(figsize=(6, 4))
    sns.histplot(df["G3"], bins=10, kde=False)
    plt.title("Distribution of G3 (final grade)")
    plt.savefig("outputs/g3_histogram.png", bbox_inches="tight")
    plt.close()

    # Correlation heatmap (numeric columns)
    plt.figure(figsize=(10, 8))
    corr = df.select_dtypes(include=["number"]).corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm")
    plt.title("Correlation matrix (numeric features)")
    plt.savefig("outputs/correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    # Feature importances
    try:
        importances = model.feature_importances_
        fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(30)
        plt.figure(figsize=(8, 6))
        sns.barplot(x=fi.values, y=fi.index)
        plt.title("Top feature importances")
        plt.savefig("outputs/feature_importances.png", bbox_inches="tight")
        plt.close()
        fi.to_csv("outputs/feature_importances.csv")
    except Exception:
        pass


def train_and_evaluate():
    ensure_dirs()
    df = load_data()
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print("MSE:", mse)
    print("R2:", r2)
    joblib.dump(model, "models/rf_student_g3.pkl")
    print("Saved model to models/rf_student_g3.pkl")

    # Save metrics
    with open("outputs/metrics.txt", "w") as f:
        f.write(f"MSE: {mse}\n")
        f.write(f"R2: {r2}\n")

    # Save feature columns used for the model so we can align inputs later
    import json
    with open("outputs/feature_columns.json", "w") as f:
        json.dump(X.columns.tolist(), f)


    # Save plots and feature importances
    save_plots(df, model, X_train, X.columns.tolist())
    print("Saved EDA plots to outputs/ folder")


if __name__ == "__main__":
    train_and_evaluate()
