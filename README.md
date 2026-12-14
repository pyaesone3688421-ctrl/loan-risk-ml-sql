# End-to-End SQL Data Pipeline & Loan Risk ML Predictor

An automated machine learning pipeline that extracts raw financial data from an SQLite database, performs missing-value imputation, and trains a PyTorch classification model to predict loan approval risks.

## Key Features
- **SQL Data Management:** Creates, populates, and queries relational tables using Python `sqlite3`.
- **Automated Data Cleaning:** Handles `NULL` / missing income and credit score records via imputation and feature scaling.
- **ML Classification Model:** Trains a neural network with Sigmoid probability output and exports model weights (`loan_model.pth`).

## How to Run
```bash
python sql_ml_pipeline.py
```
