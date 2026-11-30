# Use NumPy to assign service-status categories efficiently.
import numpy as np


def add_service_count_features(df):
    """Return a copy with three service-subscription features."""

    # Preserve the original data without changing it.
    result = df.copy()

    # Identify the protection and support subscriptions.
    protection_services = [
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
    ]

    # Identify the streaming subscriptions.
    streaming_services = [
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
    ]

    # Count each customer's active protection subscriptions.
    result["Protection_Service_Count"] = (
        result[protection_services].eq("Yes").sum(axis=1)
    )

    # Count each customer's active streaming subscriptions.
    result["Streaming_Service_Count"] = result[streaming_services].eq("Yes").sum(axis=1)

    # Check whether the customer has security or technical support.
    has_core = result["Online Security"].eq("Yes") | result["Premium Tech Support"].eq(
        "Yes"
    )

    # Separate customers without internet from the two support-status groups.
    result["Security_Support_Status"] = np.where(
        result["Internet Service"].eq("No"),
        "No Internet",
        np.where(
            has_core,
            "Has Security/Support",
            "Internet Without",
        ),
    )

    # Return the original predictors plus the three new features.
    return result


def add_contract_tenure_features(df):
    """Add two features describing the interaction between contract and tenure."""

    # Preserve the input data without changing it.
    result = df.copy()

    # Keep tenure only for customers with a month-to-month contract.
    result["Tenure_Month_to_Month"] = result["Tenure in Months"] * result[
        "Contract"
    ].eq("Month-to-Month").astype(int)

    # Keep tenure only for customers with a one-year contract.
    result["Tenure_One_Year"] = result["Tenure in Months"] * result["Contract"].eq(
        "One Year"
    ).astype(int)

    # Return the original predictors plus the two interaction features.
    return result


def add_referral_group_feature(df):
    """Group customers by their number of referrals."""

    # Preserve the input data without changing it.
    result = df.copy()

    # Create the categories 0, 1, 2 and 3+ referrals.
    result["Referral_Group"] = (
        result["Number of Referrals"]
        .clip(upper=3)  # Put three or more referrals in the same group.
        .astype(int)  # Convert referral counts to whole numbers.
        .astype(str)  # Treat the groups as categories, not quantities.
        .replace({"3": "3+"})  # Label the highest group clearly.
    )

    # Return the original predictors plus the referral group.
    return result


def add_log_tenure_feature(df):
    """Add a logarithmic version of customer tenure."""

    # Preserve the input data without changing it.
    result = df.copy()

    # Reject negative tenure because it is not a valid customer duration.
    if (result["Tenure in Months"] < 0).any():
        raise ValueError("Tenure in Months contains negative values")

    # Use log(1 + tenure) so that zero months remains a valid value.
    result["Log_Tenure"] = np.log1p(result["Tenure in Months"])

    # Return the original predictors plus logarithmic tenure.
    return result


def add_financial_features(df):
    """Add three features based on cumulative financial information."""

    # Preserve the input data without changing it.
    result = df.copy()

    # Replace zero tenure with a missing value to avoid division by zero.
    tenure = result["Tenure in Months"].replace(0, np.nan)

    # Calculate historical average charges as an intermediate value.
    average_charges = result["Total Charges"] / tenure

    # Measure the gap between current and historical monthly charges.
    result["Abs_Charge_Gap"] = (result["Monthly Charge"] - average_charges).abs()

    # Indicate whether the customer has received any refund.
    result["Has_Refund"] = (result["Total Refunds"] > 0).astype(int)

    # Calculate average extra-data charges per month of tenure.
    result["Avg_Extra_Data_Per_Month"] = result["Total Extra Data Charges"] / tenure

    # Return the original predictors plus the three financial features.
    return result


def add_engineered_customer_features(df):
    """Create the seven customer features used in experiment C."""

    # Start from a copy and add the contract-tenure interactions.
    result = add_contract_tenure_features(df)

    # Add the referral group.
    result = add_referral_group_feature(result)

    # Add logarithmic tenure.
    result = add_log_tenure_feature(result)

    # Add the three financial features.
    result = add_financial_features(result)

    # Return all original predictors and the seven new features.
    return result


def build_model_features(df):
    """Create the four engineered features used in Feature Set F."""
    result = add_contract_tenure_features(df)
    result = add_referral_group_feature(result)
    result = add_log_tenure_feature(result)
    return result
