# Decision log

What each column is used for, why, and where the decision is written and checked.
The lists live in [`src/config.py`](../src/config.py); every notebook reads them from there.

A strong association with churn is not, by itself, leakage. A column is excluded from the model for
one of three reasons: it **is** the outcome, it was **collected after** the outcome, or its **timing is unknown**.

## 1. Columns never used as predictors

| Column(s) | Decision | Reason | Evidence | `config.py` |
|---|---|---|---|---|
| `Customer Status`, `Churn Label`, `Churn Value` | Exclude always | Same information as the target | Notebook 01, section 5 (consistency checks) | `TARGET_ENCODINGS` |
| `Churn Category`, `Churn Reason` | Exclude always; EDA and recommendations only | Collected from customers who left (blank for the others) | Notebook 01, section 2; notebook 02, section 6 | `POST_CHURN_COLS` |
| `Churn Score` | Exclude always; optional descriptive comparison at the end | Output of IBM's SPSS model, with unknown training data and date | Notebook 01, section 9 (train only) | `MODEL_DERIVED_COLS` |
| `Satisfaction Score` | Exclude as a precaution | Churned 1–3, stayed 3–5 (3 in both): near-perfect separation, unknown measurement date. No formal proof of leakage | Notebook 01, section 9 (train only) | `PRUDENTIAL_COLS` |
| `CLTV` | Out of X by design; used in prioritisation | Corporate value estimate, not forbidden as a predictor | Notebook 02, section 10 | `VALUE_COLS` |
| `Customer ID` | Kept in the files as the key; never in X | Identifier, needed to join predictions to customers | – | `CUSTOMER_KEY` |

## 2. Columns dropped in cleaning

| Column(s) | Decision | Reason | Evidence | `config.py` |
|---|---|---|---|---|
| `Count`, `Quarter`, `Country`, `State` | Drop | Constant in this Q3 snapshot | Notebook 01, section 5; checked by `clean()` | `CONSTANT_COLS` |
| `Lat Long`, population `ID` | Drop | Text copy of the coordinates; row id of the population table | Project guide | `REDUNDANT_COLS` |
| `Under 30`, `Senior Citizen`, `Dependents`, `Referred a Friend` | Drop now; may be recreated in feature engineering | Exact derivations of `Age`, `Number of Dependents`, `Number of Referrals` | Notebook 01, section 5 (0 rows break the rule) | `DERIVED_COLS` |

## 3. Out of the baseline (not leakage)

| Column(s) | Decision | Reason | Evidence | `config.py` |
|---|---|---|---|---|
| `Total Revenue` | Exclude from the baseline | Total Charges − Refunds + Extra Data + Long Distance in every row | Notebook 01, section 5 | `BASELINE_EXCLUDE` |
| `City`, `Zip Code` | No simple one-hot encoding | 1,000+ cities, most with 1–5 customers | Notebook 02, sections 4.3 and 7 | `HIGH_CARDINALITY_COLS` |

## 4. Tested by ablation in feature engineering

| Column(s) | Decision | Reason | Experiment | `config.py` |
|---|---|---|---|---|
| `Total Charges`, `Total Refunds`, `Total Extra Data Charges`, `Total Long Distance Charges` | In the baseline; compare with / without | Measured until quarter end: possible proxies of the time until churn. `Total Charges` ≈ `Monthly Charge` × `Tenure` (r ≈ 0.9995) | B | `CUMULATIVE_COLS` |
| `Latitude`, `Longitude`, `Population` | In the baseline; compare with / without | Geography without a flag chosen from local churn. `Population` is people per ZIP, not density | E | `GEO_COLS` |
| `Offer`, `Avg Monthly Long Distance Charges`, `Avg Monthly GB Download` | Keep, with a timing note | "Most recent offer" and averages are computed until quarter end | – | – |

Other feature-engineering hypotheses (interactions, non-linear terms, service counts) are listed in
notebook 02, section 12 (experiments C and D).

## 5. Data roles and scope

- **Train (5,271 customers):** every decision – EDA, features, model choice, threshold.
- **Test (1,318):** opened **once**, for the final evaluation.
- **Joined (454):** no outcome; only scored at the end.
- Customer-level stratified 80/20 split, `random_state = 42`; comparisons with the target are made on train only.
- **Scope:** single Q3 snapshot → classification of Churned vs Stayed, not a forecast of churn in the next quarter.

## 6. How the decisions are checked

`python -m unittest` runs [`tests/test_data_prep.py`](../tests/test_data_prep.py), which checks that:

- no column from section 1 can enter X (`feature_columns`, `check_no_forbidden`);
- the baseline drops the columns in section 3 and keeps those in section 4;
- `clean()` drops the columns in section 2, recodes the literal `None`, and stops if a "constant" column varies;
- train, test and joined have the expected rows (6,589 + 454 = 7,043), no shared customers,
  a 0/1 target with the same churn rate (≈ 28.4%) and the baseline features in every file.
