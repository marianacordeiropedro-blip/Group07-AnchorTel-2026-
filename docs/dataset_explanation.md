# Dataset explanation

Telco Customer Churn sample (IBM Cognos Analytics): **7,043 customers**, all in California, in a single end-of-quarter (Q3) snapshot. There is no history over time and no calendar year.

The **Role** column says how each field is used in the project (lists in `src/config.py`; reasons and checks in [`decisions.md`](decisions.md)):

| Role | Meaning |
|---|---|
| Key | Used to join tables |
| Feature | Column the model can use to predict (in the first, baseline model) |
| Feature (tested) | In the baseline; feature engineering compares the model with and without it |
| Out of baseline | Not a leakage problem, but left out of the first (baseline) model |
| Target | The outcome we predict |
| EDA only | Used to understand churn, never to predict |
| External reference | Score from another model: may be shown next to ours, never used to predict |
| Excluded (precaution) | Left out to be safe: we don't know if it was measured before or after the customer left |
| Prioritization | Used to choose which customers to contact first; not used to predict |
| Dropped | Constant, duplicated or an exact derivation of another field |

## Demographics — one row per `Customer ID`
| Field | Meaning | Role |
|---|---|---|
| Customer ID | Unique customer identifier | Key |
| Count | Reporting field (always 1) | Dropped |
| Gender | Male / Female | Feature |
| Age | Age in years at quarter end | Feature |
| Under 30 | Yes when Age < 30 | Dropped (derived from Age) |
| Senior Citizen | Yes when Age ≥ 65 | Dropped (derived from Age) |
| Married | Yes / No | Feature |
| Dependents | Yes when Number of Dependents > 0 | Dropped (derived) |
| Number of Dependents | Dependents living with the customer | Feature |

## Location — one row per `Customer ID`
| Field | Meaning | Role |
|---|---|---|
| Country | Always United States | Dropped (constant) |
| State | Always California | Dropped (constant) |
| City | City of residence | Out of baseline (1,000+ cities – too many values) |
| Zip Code | ZIP code of residence | Key to Population; out of baseline (too many values) |
| Lat Long | Text copy of the coordinates | Dropped (duplicate) |
| Latitude, Longitude | Coordinates of residence | Feature (tested – location, experiment E) |

## Population — one row per `Zip Code`
| Field | Meaning | Role |
|---|---|---|
| ID | Row identifier | Dropped |
| Zip Code | ZIP code | Key |
| Population | Population estimate for the ZIP area (people living there, not how crowded it is) | Feature (tested – location, experiment E) |

## Services — one row per `Customer ID`
| Field | Meaning | Role |
|---|---|---|
| Quarter | Always Q3 | Dropped (constant) |
| Referred a Friend | Yes when Number of Referrals > 0 | Dropped (derived) |
| Number of Referrals | Referrals made to date | Feature |
| Tenure in Months | Months with the company at quarter end (cumulative) | Feature |
| Offer | Last accepted offer: Offer A–E or **No Offer** (literal "None" in the file) | Feature |
| Phone Service, Multiple Lines | Phone subscriptions | Feature |
| Avg Monthly Long Distance Charges | Average monthly long-distance charges | Feature |
| Internet Service | Subscribes to internet: Yes / No | Feature |
| Internet Type | Fiber Optic, DSL, Cable or **No Internet Service** (literal "None" in the file) | Feature |
| Avg Monthly GB Download | Average monthly download volume | Feature |
| Online Security, Online Backup, Device Protection Plan, Premium Tech Support | Add-on services | Feature |
| Streaming TV, Streaming Movies, Streaming Music, Unlimited Data | Usage / plan options | Feature |
| Contract | Month-to-Month, One Year, Two Year | Feature |
| Paperless Billing | Yes / No | Feature |
| Payment Method | Bank Withdrawal, Credit Card, Mailed Check | Feature |
| Monthly Charge | Current monthly charge | Feature |
| Total Charges, Total Refunds, Total Extra Data Charges, Total Long Distance Charges | Cumulative amounts to quarter end | Feature (tested – running totals, experiment B) |
| Total Revenue | Charges − Refunds + Extra Data + Long Distance (exact) | Out of baseline (just the sum of other totals – not leakage) |

## Status — one row per `Customer ID`
| Field | Meaning | Role |
|---|---|---|
| Customer Status | Churned, Stayed or Joined | Defines population and target |
| Churn Label, Churn Value | Same outcome as Yes/No and 1/0 | Not used (same as target) |
| Satisfaction Score | 1 (very unsatisfied) to 5 | Excluded (precaution) – churned 1–3, stayed 3–5; we don't know when it was measured |
| Churn Score | 0–100 score from an older IBM model (we don't know its data or date) | External reference |
| CLTV | Predicted customer lifetime value (corporate formulas) | Prioritization |
| Churn Category, Churn Reason | Why the customer left (only for churned) | EDA only |

## Population and target
- Modelling population: Customer Status = Churned or Stayed → **6,589 customers** (1,869 churned, 4,720 stayed, ≈ 28.4%).
- Target `Churn`: 1 = Churned, 0 = Stayed.
- The 454 **Joined** customers are excluded from the model and scored at the end.
- Train/test: stratified 80/20 split, `random_state = 42` (notebook 01). All comparisons with churn use the train set only; the test set is used once, at the end.
