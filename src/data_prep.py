"""Load, merge, validate and clean the five Telco tables.

Used by notebooks/01_data_integration.ipynb. The later notebooks read the
files that notebook saves in data/processed/.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as cfg


# --loading
def load_raw_tables() -> dict[str, pd.DataFrame]:
    """Read the five Excel files.

    keep_default_na=False keeps the literal text "None" (Offer, Internet Type)
    as a category; na_values=[""] turns only truly empty cells into NaN.
    """
    return {
        name: pd.read_excel(cfg.RAW_DIR / file, keep_default_na=False, na_values=[""])
        for name, file in cfg.RAW_FILES.items()
    }


# --validation
def key_report(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows, unique keys and duplicated keys per table."""
    rows = []
    for name, df in tables.items():
        key = cfg.ZIP_KEY if name == "population" else cfg.CUSTOMER_KEY
        rows.append({
            "table": name,
            "key": key,
            "rows": len(df),
            "unique_keys": df[key].nunique(),
            "duplicated_keys": df[key].duplicated().sum(),
            "missing_keys": df[key].isna().sum(),
        })
    return pd.DataFrame(rows)


def consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Check the derivations described in the project guide.

    Each check counts the rows that break the rule (expected: 0).
    """
    revenue = (df["Total Charges"] - df["Total Refunds"]
               + df["Total Extra Data Charges"] + df["Total Long Distance Charges"])
    checks = {
        "Under 30 == (Age < 30)":
            (df["Under 30"] == np.where(df["Age"] < 30, "Yes", "No")),
        "Senior Citizen == (Age >= 65)":
            (df["Senior Citizen"] == np.where(df["Age"] >= 65, "Yes", "No")),
        "Dependents == (Number of Dependents > 0)":
            (df["Dependents"] == np.where(df["Number of Dependents"] > 0, "Yes", "No")),
        "Referred a Friend == (Number of Referrals > 0)":
            (df["Referred a Friend"] == np.where(df["Number of Referrals"] > 0, "Yes", "No")),
        "Internet Type None <=> Internet Service No":
            ((df["Internet Type"] == "None") == (df["Internet Service"] == "No")),
        "Total Revenue == Charges - Refunds + Extra Data + Long Distance":
            np.isclose(df["Total Revenue"], revenue, atol=0.01),
        "Churn Value == (Customer Status == Churned)":
            (df["Churn Value"] == (df[cfg.STATUS_COL] == "Churned").astype(int)),
        "Churn Label == Churn Value":
            (df["Churn Label"].map({"Yes": 1, "No": 0}) == df["Churn Value"]),
    }
    return pd.DataFrame(
        [{"check": name, "rows_breaking_rule": int((~pd.Series(ok)).sum())}
         for name, ok in checks.items()]
    )


# --merge
def merge_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the tables into one row per customer.

    validate= makes pandas raise an error if a key is not unique, and the row
    count is checked after every join.
    """
    df = tables["demographics"]
    for name in ["location", "services", "status"]:
        # Count/Quarter repeat in every table: keep the first copy only.
        right = tables[name].drop(columns=[c for c in ["Count", "Quarter"] if c in df.columns],
                                  errors="ignore")
        df = df.merge(right, on=cfg.CUSTOMER_KEY, how="left", validate="one_to_one")
        assert len(df) == cfg.EXPECTED_CUSTOMERS, f"row count changed after joining {name}"

    df = df.merge(tables["population"], on=cfg.ZIP_KEY, how="left", validate="many_to_one")
    assert len(df) == cfg.EXPECTED_CUSTOMERS, "row count changed after joining population"
    assert df["Population"].notna().all(), "some ZIP codes have no population record"
    return df


# --cleaning
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop uninformative columns and recode the literal 'None' categories."""
    for c in cfg.CONSTANT_COLS:
        assert df[c].nunique(dropna=False) == 1, f"{c} is not constant"
    drop = cfg.CONSTANT_COLS + cfg.REDUNDANT_COLS + cfg.DERIVED_COLS
    df = df.drop(columns=[c for c in drop if c in df.columns])
    for col, label in cfg.NONE_AS_CATEGORY.items():
        df[col] = df[col].replace("None", label)
    return df


# --population and split
def build_model_population(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into the modelling population (Churned + Stayed) and Joined customers.

    Adds the binary target: 1 = Churned, 0 = Stayed.
    """
    joined = df[df[cfg.STATUS_COL] == "Joined"].copy()
    model_df = df[df[cfg.STATUS_COL].isin(["Churned", "Stayed"])].copy()
    model_df[cfg.TARGET] = (model_df[cfg.STATUS_COL] == "Churned").astype(int)
    return model_df, joined


def split_train_test(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Customer-level stratified holdout (same churn rate in train and test)."""
    return train_test_split(
        model_df,
        test_size=cfg.TEST_SIZE,
        stratify=model_df[cfg.TARGET],
        random_state=cfg.RANDOM_STATE,
    )


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train, test and joined files saved by notebook 01."""
    read = lambda name: pd.read_csv(cfg.PROCESSED_DIR / f"{name}.csv", keep_default_na=False,
                                    na_values=[""])
    return read("train"), read("test"), read("joined")


# --features
def feature_columns(df: pd.DataFrame, baseline: bool = True) -> list[str]:
    """Columns allowed in X. baseline=True also drops Total Revenue and City/ZIP
    (experiment A in feature engineering)."""
    excluded = set(cfg.NON_FEATURE_COLS)
    if baseline:
        excluded |= set(cfg.BASELINE_EXCLUDE + cfg.HIGH_CARDINALITY_COLS)
    return [c for c in df.columns if c not in excluded]


def check_no_forbidden(X: pd.DataFrame) -> None:
    """Raise an error if a label, score, value or id column is in X."""
    forbidden = sorted(set(X.columns) & set(cfg.NON_FEATURE_COLS))
    assert not forbidden, f"forbidden columns in X: {forbidden}"
