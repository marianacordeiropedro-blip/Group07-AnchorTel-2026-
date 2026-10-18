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

# Score from an older IBM model (we don't know its data or date). May be
# shown at the end next to our model, only as an outside reference.
MODEL_DERIVED_COLS = ["Churn Score"]

# Left out to be safe: churned 1-3, stayed 3-5 (only 3 in both). Not proven
# leakage, but we don't know if it was measured before or after leaving.
PRUDENTIAL_COLS = ["Satisfaction Score"]

# Customer value from company formulas. Could be a predictor, but we keep
# it to choose which customers to contact first (prioritisation).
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

# Too many different values to use directly (1,000+ cities).
HIGH_CARDINALITY_COLS = ["City", ZIP_KEY]

# --Level 3: tested with and without in feature engineering
# Running totals up to quarter end: they partly show how long the customer
# stayed. Model compared with and without them (experiment B).
CUMULATIVE_COLS = ["Total Charges", "Total Refunds",
                    "Total Extra Data Charges", "Total Long Distance Charges"]

# Location as numbers; model compared with and without them (experiment E).
# Population is people living in the ZIP area, not how crowded it is.
GEO_COLS = ["Latitude", "Longitude", "Population"]

# Literal "None" in these columns means "does not have it", not a missing value.
NONE_AS_CATEGORY = {
    "Offer": "No Offer",
    "Internet Type": "No Internet Service",
}
