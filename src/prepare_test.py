from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "creditcard.csv")

df.drop(columns=["Class"]).head(100).to_csv(
    ROOT / "data" / "test_transactions.csv",
    index=False
)

print("Test file created successfully!")