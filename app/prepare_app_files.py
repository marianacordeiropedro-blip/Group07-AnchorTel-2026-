"""Prepare the small files the app needs, from the group's final model.

Run once from the project folder (after notebooks 01 and 04 have been run):

    python app/prepare_app_files.py

It does NOT train a new model. It uses the model saved by notebook 04
(outputs/deployment/telco_churn_model.joblib) and writes three files in app/:

- app_stats.json         -> numbers shown on the "How it works" tab
                            (share of leavers found when calling the top 10/20/30%)
- example_customers.csv  -> test customers without their outcome, to try the app
- zip_codes.csv          -> City, Latitude and Population of each ZIP code

At the end it prints the numbers to compare with notebook 05
(top 10% / 20% / 30% find 35.0% / 62.9% / 81.1% of the leavers).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as cfg  # noqa: E402
from src import data_prep as dp  # noqa: E402
from src.features import build_model_features  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = cfg.OUTPUTS_DIR / "deployment" / "telco_churn_model.joblib"


def build_features(df, features):
    """Same steps as notebooks 04 and 05, then keep the model's predictors."""
    X = df[dp.feature_columns(df, baseline=True)].drop(columns=cfg.CUMULATIVE_COLS)
    return build_model_features(X)[features]


def capture_at(y, proba, share):
    """Share of real leavers found when contacting the riskiest `share` of customers."""
    n = int(np.ceil(len(y) * share))
    top = np.argsort(-proba, kind="stable")[:n]
    return float(np.asarray(y)[top].sum() / np.sum(y))


def leavers_at(y, proba, share):
    """How many real leavers are among the riskiest `share` of customers."""
    n = int(np.ceil(len(y) * share))
    top = np.argsort(-proba, kind="stable")[:n]
    return int(np.asarray(y)[top].sum())


def precision_at(y, proba, share):
    n = int(np.ceil(len(y) * share))
    return leavers_at(y, proba, share) / n


def main():
    saved = joblib.load(MODEL_PATH)
    features = saved["features"]
    train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
    test = pd.read_csv(cfg.PROCESSED_DIR / "test.csv")
    joined = pd.read_csv(cfg.PROCESSED_DIR / "joined.csv")
    X_train, y_train = build_features(train, features), train[cfg.TARGET]
    X_test, y_test = build_features(test, features), test[cfg.TARGET]

    # Out-of-fold probabilities: same 5 folds as notebooks 04 and 05.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.RANDOM_STATE)
    cv_proba = cross_val_predict(clone(saved["model"]), X_train, y_train, cv=cv,
                                 method="predict_proba")[:, 1]
    test_proba = saved["model"].predict_proba(X_test)[:, 1]

    first_year = (train["Tenure in Months"] <= 12) & (train["Contract"] == "Month-to-Month")
    stats = {
        "n_train": len(train),
        "churn_rate": float(y_train.mean()),
        "capture_validation": {str(k): capture_at(y_train, cv_proba, k / 100) for k in (10, 20, 30)},
        "capture_test_20": capture_at(y_test, test_proba, 0.20),
        # Precision of each contact list (notebook 05 / slide 9): leavers among those contacted.
        "precision_validation": {str(k): precision_at(y_train, cv_proba, k / 100) for k in (10, 20, 30)},
        "leavers_validation": {str(k): leavers_at(y_train, cv_proba, k / 100) for k in (10, 20, 30)},
        # Real leavers among the top k% of the sample (= the test customers), for every slider
        # position: the app shows them next to the model's estimate when the sample is loaded.
        "test_churners": int(y_test.sum()),
        "test_leavers_in_top": {str(k): leavers_at(y_test, test_proba, k / 100)
                                for k in range(5, 55, 5)},
        # What the model expected among the top 20% of the sample (sum of probabilities).
        "test_expected_top_20": float(np.sort(test_proba)[::-1][:int(np.ceil(len(test) * 0.2))].sum()),
        # Slide 10: ranking by risk x customer value instead of risk only (top 20%, out-of-fold).
        "leavers_risk_x_value_20": leavers_at(y_train, cv_proba * train["CLTV"].to_numpy(), 0.20),
        # Slide 8: first-year customers on a month-to-month contract.
        "first_year_monthly_share_customers": float(first_year.mean()),
        "first_year_monthly_share_churn": float(first_year[y_train == 1].mean()),
        # Why past customers left (reported reasons, training churners only; notebook 05).
        "churn_reasons": train.loc[y_train == 1, "Churn Category"]
        .value_counts(normalize=True).round(3).to_dict(),
    }
    (APP_DIR / "app_stats.json").write_text(json.dumps(stats, indent=2))

    # Example file: the 1,318 test customers (never used for training), without
    # the outcome columns, as the company would have them before knowing who leaves.
    hidden = [cfg.TARGET] + cfg.TARGET_ENCODINGS + cfg.POST_CHURN_COLS \
        + cfg.MODEL_DERIVED_COLS + cfg.PRUDENTIAL_COLS
    test.drop(columns=[c for c in hidden if c in test.columns]).to_csv(
        APP_DIR / "example_customers.csv", index=False)

    # ZIP code list: the user picks a ZIP code and the app looks up the
    # latitude and population the model needs.
    everyone = pd.concat([train, test, joined])
    zips = (everyone.groupby("Zip Code", as_index=False)
            .agg(City=("City", "first"), Latitude=("Latitude", "first"),
                 Population=("Population", "first")))
    zips.to_csv(APP_DIR / "zip_codes.csv", index=False)

    print("App files written: app_stats.json, example_customers.csv, zip_codes.csv")
    for k, v in stats["capture_validation"].items():
        print(f"  Top {k}% finds {v:.1%} of leavers (validation)")
    print(f"  Top 20% finds {stats['capture_test_20']:.1%} of leavers (test)")
    print("Compare with notebook 05: 35.0% / 62.9% / 81.1%")


if __name__ == "__main__":
    main()
