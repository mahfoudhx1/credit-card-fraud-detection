from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, f1_score,
    precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
from data_loader import load_data

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("\nClass counts (0 = legitimate, 1 = fraud):")
    print(df["Class"].value_counts())
    print(f"Fraud percentage: {df['Class'].mean() * 100:.4f}%")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Keep the class proportions similar in all three splits.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.20,
        random_state=42, stratify=y_train_full
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }

    validation_rows = []
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        valid_predictions = model.predict(X_valid)
        score = f1_score(y_valid, valid_predictions, zero_division=0)
        validation_rows.append((score, name))
        print(f"Validation F1-score: {score:.4f}")

    # Choose using validation data, then evaluate once on the untouched test set.
    best_name = max(validation_rows)[1]
    best_model = models[best_name]

    X_train_final = pd.concat([X_train, X_valid])
    y_train_final = pd.concat([y_train, y_valid])
    best_model.fit(X_train_final, y_train_final)

    test_predictions = best_model.predict(X_test)
    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, test_predictions, zero_division=0)
    recall = recall_score(y_test, test_predictions, zero_division=0)
    f1 = f1_score(y_test, test_predictions, zero_division=0)
    auc = roc_auc_score(y_test, test_probabilities)

    print(f"\nSelected model: {best_name}")
    print("\nHeld-out test results:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, test_predictions, zero_division=0))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(best_model, ROOT / "models" / "fraud_detection_model.joblib")

    metrics = pd.DataFrame([{
        "Selected model": best_name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc
    }])
    metrics.to_csv(ROOT / "reports" / "test_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_predictions,
        display_labels=["Legitimate", "Fraud"],
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"{best_name} - Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print("\nSaved model to models/fraud_detection_model.joblib")
    print("Saved test metrics and confusion matrix in reports/")


if __name__ == "__main__":
    main()
