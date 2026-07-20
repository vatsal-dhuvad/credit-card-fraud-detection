# Credit Card Fraud Detection Streamlit App

An interactive machine learning app for credit card fraud detection using the Kaggle credit card fraud dataset.

## Dataset

The app looks for either file in the same folder:

- `credit_data.csv`
- `creditcard.csv`
- `creditcard.csv.gz`

The raw CSV is large, so this repo can include a small balanced `credit_data.csv` sample for default deployment.

Expected columns:

- `Time`
- `V1` to `V28`
- `Amount`
- `Class`

`Class = 0` means legit transaction and `Class = 1` means fraudulent transaction.

## Features

- Logistic Regression fraud detection model
- Balanced under-sampling like the notebook
- Training and test metrics
- Precision, recall, F1 score, ROC AUC
- Confusion matrix
- Class distribution graph
- Amount distribution graph
- Model score distribution graph
- Feature signal graph
- Single transaction prediction
- Batch CSV prediction and download
- Local default dataset loading plus upload fallback

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Upload these files to GitHub:

- `app.py`
- `requirements.txt`
- `README.md`
- `.gitignore`

Do not upload the raw `creditcard.csv` because it is too large for GitHub. Keep `credit_data.csv` in the repo for default dataset loading in deployment.
