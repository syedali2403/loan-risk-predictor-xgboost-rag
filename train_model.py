from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

FEATURES = ["annual_income", "loan_amount", "credit_history_months", "debt_to_income", "employment_years"]

def make_demo_data(n=2500, seed=42):
    """Create synthetic data strictly for software demonstration."""
    rng = np.random.default_rng(seed)
    income = rng.normal(750000, 300000, n).clip(150000, 3000000)
    loan = rng.normal(900000, 450000, n).clip(50000, 4000000)
    history = rng.integers(0, 240, n)
    dti = rng.uniform(0.05, 0.85, n)
    employment = rng.uniform(0, 30, n)
    score = (
        1.2 * (history / 240) +
        0.8 * (employment / 30) +
        0.7 * (income / 3000000) -
        1.3 * dti -
        0.8 * (loan / 4000000) +
        rng.normal(0, 0.35, n)
    )
    probability = 1 / (1 + np.exp(-score))
    approved = rng.binomial(1, probability)
    return pd.DataFrame({
        "annual_income": income.round(0),
        "loan_amount": loan.round(0),
        "credit_history_months": history,
        "debt_to_income": dti.round(3),
        "employment_years": employment.round(1),
        "approved": approved
    })

def main():
    df = make_demo_data()
    X, y = df[FEATURES], df["approved"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, pred, zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, "models/loan_xgboost.joblib")
    df.to_csv("data/synthetic_loan_data.csv", index=False)
    print("Saved model and synthetic demonstration data.")

if __name__ == "__main__":
    main()
