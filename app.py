from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from predict import predict_transactions

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.write(
    "Upload transaction records to classify them as legitimate or potentially fraudulent. "
    "This is an educational demonstration, not a banking decision tool."
)

model_path = ROOT / "models" / "fraud_detection_model.joblib"
if not model_path.exists():
    st.warning("The model has not been trained. Run `python src/train.py` in the VS Code terminal first.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a transaction CSV", type=["csv"],
    help="Use the same feature columns as the training dataset, without the Class target column."
)

if uploaded_file is not None:
    try:
        transactions = pd.read_csv(uploaded_file)
        results = predict_transactions(transactions)

        total = len(results)
        flagged = int((results["Predicted_Class"] == 1).sum())
        col1, col2, col3 = st.columns(3)
        col1.metric("Transactions analyzed", total)
        col2.metric("Potential fraud flagged", flagged)
        col3.metric("Flagged share", f"{(flagged / total * 100 if total else 0):.2f}%")

        st.subheader("Prediction results")
        st.dataframe(results, use_container_width=True)
        st.download_button(
            "Download prediction results",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )
    except Exception as error:
        st.error(f"Could not process the uploaded file: {error}")
else:
    st.info("After training, upload a CSV containing Time, Amount and V1–V28 columns.")
