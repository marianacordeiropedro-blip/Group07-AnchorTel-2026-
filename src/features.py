"""New customer features, shared by the notebooks.

Each function returns a copy of the table with the new columns added;
the original table is never changed.
"""
import numpy as np
import pandas as pd


def add_service_count_features(df: pd.DataFrame) -> pd.DataFrame:
    """Experiment D: count protection and streaming services, and flag security/support."""
    result = df.copy()
    protection_services = ["Online Security", "Online Backup",
                           "Device Protection Plan", "Premium Tech Support"]
    streaming_services = ["Streaming TV", "Streaming Movies", "Streaming Music"]

    result["Protection_Service_Count"] = result[protection_services].eq("Yes").sum(axis=1)
    result["Streaming_Service_Count"] = result[streaming_services].eq("Yes").sum(axis=1)

    # Customers without internet can't have these services, so they get their own group.
    has_core = result["Online Security"].eq("Yes") | result["Premium Tech Support"].eq("Yes")
    result["Security_Support_Status"] = np.where(
        result["Internet Service"].eq("No"), "No Internet",
        np.where(has_core, "Has Security/Support", "Internet Without"),
    )
    return result


def add_contract_tenure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tenure split by contract type (0 for other contracts; Two Year is the reference)."""
    result = df.copy()
    tenure = result["Tenure in Months"]
    result["Tenure_Month_to_Month"] = tenure * result["Contract"].eq("Month-to-Month").astype(int)
    result["Tenure_One_Year"] = tenure * result["Contract"].eq("One Year").astype(int)
    return result


def add_referral_group_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Number of referrals as a category: "0", "1", "2" or "3+"."""
    result = df.copy()
    result["Referral_Group"] = (
        result["Number of Referrals"].clip(upper=3).astype(int).astype(str).replace({"3": "3+"})
    )
    return result


def add_log_tenure_feature(df: pd.DataFrame) -> pd.DataFrame:
    """log(1 + tenure), so customers with 0 months still get a value."""
    result = df.copy()
    if (result["Tenure in Months"] < 0).any():
        raise ValueError("Tenure in Months contains negative values")
    result["Log_Tenure"] = np.log1p(result["Tenure in Months"])
    return result


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Charge gap, refund flag and extra-data charges per month.

    Customers with 0 months of tenure get NaN instead of a division by zero.
    """
    result = df.copy()
    tenure = result["Tenure in Months"].replace(0, np.nan)
    average_charges = result["Total Charges"] / tenure

    # How far today's monthly charge is from what the customer paid on average so far.
    result["Abs_Charge_Gap"] = (result["Monthly Charge"] - average_charges).abs()
    result["Has_Refund"] = (result["Total Refunds"] > 0).astype(int)
    result["Avg_Extra_Data_Per_Month"] = result["Total Extra Data Charges"] / tenure
    return result


def add_engineered_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Experiment C: contract/tenure, referral, log-tenure and financial features (7 columns)."""
    result = add_contract_tenure_features(df)
    result = add_referral_group_feature(result)
    result = add_log_tenure_feature(result)
    return add_financial_features(result)


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature set F, used by the final model: contract/tenure, referral group and log tenure.

    Notebooks 04 and 05 both call this function, so the features are always built the same way.
    """
    result = add_contract_tenure_features(df)
    result = add_referral_group_feature(result)
    return add_log_tenure_feature(result)
