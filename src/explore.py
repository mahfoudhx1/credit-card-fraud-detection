
from pathlib import Path
import pandas as pd

# Find the main project folder
ROOT = Path(__file__).resolve().parents[1]

# Load the dataset
df = pd.read_csv(ROOT / "data" / "creditcard.csv")

print("DATASET OVERVIEW")
print("-------------------------")

print("Dataset shape:", df.shape)

print("\nFirst 5 transactions:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nTRANSACTION DISTRIBUTION")
print("-------------------------")

print(df["Class"].value_counts())

fraud_percentage = df["Class"].mean() * 100

print("\nFraud percentage:", round(fraud_percentage, 3), "%")
