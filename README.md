# Credit Card Fraud Detection

A machine-learning project that classifies credit-card transactions as legitimate or potentially fraudulent using anonymized transaction data.

## Features
- Data exploration and class-imbalance inspection
- Logistic Regression and Random Forest classifiers
- Stratified train/validation/test splits
- Model selection using validation F1-score
- Test evaluation using precision, recall, F1-score, ROC-AUC and a confusion matrix
- Streamlit interface for uploading transaction CSV files and downloading predictions

## Dataset
Download `creditcard.csv` from the Kaggle dataset **Credit Card Fraud Detection**:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded file here:
`data/creditcard.csv`

The dataset includes anonymized features `V1` to `V28`, `Time`, `Amount`, and `Class` (1 = fraud, 0 = legitimate). The CSV is intentionally excluded from Git by `.gitignore`; do not upload the dataset to your public repository.

## Run locally (VS Code)

Use 64-bit Python 3.10 or 3.11.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
If you have Python 3.10, replace `3.11` with `3.10`. If `py` is unavailable, try `python -m venv .venv`.

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Put `creditcard.csv` into `data/`, then train:
```bash
python src/train.py
```

Start the app:
```bash
streamlit run app.py
```

## Uploading to GitHub
Upload the source code, README, and requirements file. Keep the dataset, virtual environment, and trained model out of the public repository. The `.gitignore` file is configured to exclude them.

## Important
This is an educational demonstration using an anonymized historical dataset. A model flag is not proof of fraud and must not be used as the sole basis for real financial decisions. Because fraud is rare, accuracy alone is misleading; review precision and recall as well.

## CV description (only after running and verifying)
**Credit Card Fraud Detection | Python, Pandas, Scikit-learn**
- Built classification models to identify potentially fraudulent transactions in a highly imbalanced dataset.
- Compared Logistic Regression and Random Forest using precision, recall, F1-score and ROC-AUC.
- Developed a Streamlit interface to upload transactions and review model predictions.

Add your actual test results only after running the project.
