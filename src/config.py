"""Project-wide settings: paths, random seed and column groups.

Every notebook imports from here, so a decision (e.g. which columns are
excluded from the model) is written once and used everywhere.
"""
from pathlib import Path

# --paths
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RAW_FILES = {
    "demographics": "Telco_customer_churn_demographics.xlsx",
    "location": "Telco_customer_churn_location.xlsx",
    "population": "Telco_customer_churn_population.xlsx",
    "services": "Telco_customer_churn_services.xlsx",
    "status": "Telco_customer_churn_status.xlsx",
}

# --reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# --keys and target
CUSTOMER_KEY = "Customer ID"
ZIP_KEY = "Zip Code"
STATUS_COL = "Customer Status"
TARGET = "Churn"  # 1 = Churned, 0 = Stayed (created in data_prep.build_model_population)

EXPECTED_CUSTOMERS = 7043

# --column groups
# Constant in this Q3 snapshot (checked in notebook 01, section 5).
CONSTANT_COLS = ["Count", "Quarter", "Country", "State"]

# Duplicates of other columns (text copy of the coordinates, population row id).
REDUNDANT_COLS = ["Lat Long", "ID"]

# Exact derivations of another column. Dropped now; feature engineering may
# recreate them explicitly (e.g. referral bins) if they help.
DERIVED_COLS = ["Under 30", "Senior Citizen", "Dependents", "Referred a Friend"]

# --Level 1: never in X
# Same information as the target, written differently.
TARGET_ENCODINGS = ["Customer Status", "Churn Label", "Churn Value"]

# Only collected after the customer left: EDA and recommendations only.
POST_CHURN_COLS = ["Churn Category", "Churn Reason"]

# Output of IBM's SPSS model (unknown training data and date). Optional
# descriptive comparison at the end, labelled "external reference".
MODEL_DERIVED_COLS = ["Churn Score"]

# Excluded as a precaution: churned 1-3, stayed 3-5 (score 3 in both).
# No formal proof of leakage, but the measurement date is unknown.
PRUDENTIAL_COLS = ["Satisfaction Score"]

# Customer value from corporate formulas. Not forbidden as a predictor;
# kept out of X by design and used in the prioritisation phase.
VALUE_COLS = ["CLTV"]

# Columns that must never enter a model as features.
NON_FEATURE_COLS = (
    [CUSTOMER_KEY, TARGET]
    + TARGET_ENCODINGS
    + POST_CHURN_COLS
    + MODEL_DERIVED_COLS
    + PRUDENTIAL_COLS
    + VALUE_COLS
)

# --Level 2: out of the baseline (not leakage)
# Total Charges - Total Refunds + Extra Data + Long Distance, in every row.
BASELINE_EXCLUDE = ["Total Revenue"]

# Too many levels for one-hot encoding (1,100+ cities).
HIGH_CARDINALITY_COLS = ["City", ZIP_KEY]

# --Level 3: tested by ablation in feature engineering
# Accumulated until quarter end: possible proxies of time until churn (exp. B).
CUMULATIVE_COLS = ["Total Charges", "Total Refunds",
                    "Total Extra Data Charges", "Total Long Distance Charges"]

# Geography kept as numbers (exp. E). Population is people per ZIP, not density.
GEO_COLS = ["Latitude", "Longitude", "Population"]

# Literal "None" in these columns means "does not have it", not a missing value.
NONE_AS_CATEGORY = {
    "Offer": "No Offer",
    "Internet Type": "No Internet Service",
}
