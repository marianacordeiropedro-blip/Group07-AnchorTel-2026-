"""Project-wide settings: paths, random seed and column groups.

Every notebook imports from here, so a decision (e.g. which columns are
leakage) is written once and used everywhere.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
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

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20

# ---------------------------------------------------------------- keys and target
CUSTOMER_KEY = "Customer ID"
ZIP_KEY = "Zip Code"
STATUS_COL = "Customer Status"
TARGET = "Churn"  # 1 = Churned, 0 = Stayed (created in data_prep.build_model_population)

EXPECTED_CUSTOMERS = 7043

# ---------------------------------------------------------------- column groups
# Constant or reporting-only fields: carry no information.
CONSTANT_COLS = ["Count", "Quarter", "Country", "State"]

# Duplicates of other columns (text copy of the coordinates, population row id).
REDUNDANT_COLS = ["Lat Long", "ID"]

# Exact derivations of another column (kept out to avoid double counting).
DERIVED_COLS = ["Under 30", "Senior Citizen", "Dependents", "Referred a Friend"]

# Same information as the target, written differently.
TARGET_ENCODINGS = ["Customer Status", "Churn Label", "Churn Value"]

# Only known after the customer left: allowed in the EDA, never in the model.
POST_CHURN_COLS = ["Churn Category", "Churn Reason"]

# Leak the outcome (evidence in notebook 01, section 8): never used as predictors.
#   Churn Score  -> output of IBM's model; used only as a benchmark.
#   Satisfaction -> churned customers always score 1-3, stayed never score 1-2.
LEAKAGE_COLS = ["Churn Score", "Satisfaction Score"]

# Customer value: not a predictor, used later to prioritise retention actions.
VALUE_COLS = ["CLTV"]

# Columns that must never enter a model as features.
NON_FEATURE_COLS = (
    [CUSTOMER_KEY, TARGET]
    + TARGET_ENCODINGS
    + POST_CHURN_COLS
    + LEAKAGE_COLS
    + VALUE_COLS
)

# Literal "None" in these columns means "does not have it", not a missing value.
NONE_AS_CATEGORY = {
    "Offer": "No Offer",
    "Internet Type": "No Internet Service",
}
