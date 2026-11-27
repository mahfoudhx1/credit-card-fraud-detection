from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fraud_detection_model.joblib"


def predict_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first: python src/train.py")

    model = joblib.load(MODEL_PATH)
    expected_columns = list(model.feature_names_in_)
    missing = set(expected_columns) - set(transactions.columns)
    if missing:
        raise ValueError(f"CSV is missing required feature columns: {sorted(missing)}")

    features = transactions[expected_columns].copy()
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    results = transactions.copy()
    results["Predicted_Class"] = predictions
    results["Fraud_Probability"] = probabilities
    results["Prediction"] = results["Predicted_Class"].map({
        0: "Legitimate", 1: "Potential fraud"
    })
    return results
