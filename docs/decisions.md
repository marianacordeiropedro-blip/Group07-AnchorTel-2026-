# Decision log

For each column: what we do with it, why, where you can see the evidence, and the list in
[`src/config.py`](../src/config.py) where the decision is written. Every notebook reads these lists from
`config.py`, so a decision is written once and used everywhere. Words in *italics* are explained in the
[glossary](#7-glossary) at the end.

A column that is strongly related to churn is not automatically a problem. We leave a column out of the
model for one of three reasons:
- it **is** the outcome, written in another way;
- it was **collected after** the customer left;
- we **don't know when** it was measured, so it may already reflect the outcome.

## 1. Columns never used to predict churn

| Column(s) | Decision | Why | Evidence | `config.py` |
|---|---|---|---|---|
| `Customer Status`, `Churn Label`, `Churn Value` | Never used to predict | They are the outcome itself, written in another way | Notebook 01, section 4 | `TARGET_ENCODINGS` |
| `Churn Category`, `Churn Reason` | Never used to predict; used in the EDA and recommendations | Only filled in for customers who already left | Notebook 01, section 1; Notebook 02, section 5; Notebook 05, section 4.3 | `POST_CHURN_COLS` |
| `Churn Score` | Never used to predict | Score from an older IBM model; we don't know what data it used or when it was calculated | Notebook 01, section 8 (train only) | `MODEL_DERIVED_COLS` |
| `Satisfaction Score` | Left out to be safe | Customers who left gave 1-3, those who stayed gave 3-5 (only 3 in both). We don't know if it was measured before or after the decision to leave. This is not proof of *leakage*, but the risk is too high | Notebook 01, section 8 (train only) | `PRUDENTIAL_COLS` |
| `CLTV` | Not used to predict; used to decide how much to offer each customer | Estimated customer value | Notebook 02, section 9; Notebook 05, section 4 | `VALUE_COLS` |
| `Customer ID` | Kept in the files, never used to predict | It only identifies the customer; needed to link predictions back to each customer | - | `CUSTOMER_KEY` |

## 2. Columns removed during cleaning

| Column(s) | Decision | Why | Evidence | `config.py` |
|---|---|---|---|---|
| `Count`, `Quarter`, `Country`, `State` | Removed | Same value for every customer | Notebook 01, section 4; checked again inside `clean()` | `CONSTANT_COLS` |
| `Lat Long`, population `ID` | Removed | Text copy of the coordinates; row number of the population table | Project guide | `REDUNDANT_COLS` |
| `Under 30`, `Senior Citizen`, `Dependents`, `Referred a Friend` | Removed for now; can be created again in feature engineering | Calculated exactly from `Age`, `Number of Dependents` and `Number of Referrals` | Notebook 01, section 4 (no row breaks the rule) | `DERIVED_COLS` |

## 3. Left out of the baseline model (not a leakage problem)

| Column(s) | Decision | Why | Evidence | `config.py` |
|---|---|---|---|---|
| `Total Revenue` | Not in the *baseline* | It is just Total Charges − Refunds + Extra Data + Long Distance, for every customer | Notebook 01, section 4 | `BASELINE_EXCLUDE` |
| `City`, `Zip Code` | No column per city or ZIP | 1,000+ different cities, most with 1-5 customers | Notebook 02, sections 3.3 and 6 | `HIGH_CARDINALITY_COLS` |

## 4. Tested with and without in feature engineering

| Column(s) | Decision | Why | Experiment | `config.py` |
|---|---|---|---|---|
| `Total Charges`, `Total Refunds`, `Total Extra Data Charges`, `Total Long Distance Charges` | In the baseline; compare the model with and without them | Running totals up to the end of the quarter, so they partly show how long the customer stayed. `Total Charges` ≈ `Monthly Charge` × `Tenure` (correlation ≈ 0.9995) | B | `CUMULATIVE_COLS` |
| `Latitude`, `Longitude`, `Population` | In the baseline; compare the model with and without them | Location, used without creating a column for a city chosen because of its churn. `Population` = people living in the ZIP area, not how crowded it is | E | `GEO_COLS` |
| `Offer`, `Avg Monthly Long Distance Charges`, `Avg Monthly GB Download` | Kept, with a note on timing | "Most recent offer" and averages are calculated up to the end of the quarter | - | - |

Other ideas for feature engineering (combining contract and tenure, grouping values into bands, counting
services) are in notebook 02, section 11 (experiments C and D).

## 5. How the data is used

- **Train (5,271 customers):** every decision was made here: EDA, feature selection, model choice, threshold and contact strategy.
- **Test (1,318 customers):** we only opened it at the end, to score the final model (notebook 04) and to check the 20% contact strategy (notebook 05).
- **Joined (454 customers):** customers who joined this quarter. They have no outcome yet, so we keep them apart and don't use them to train or test.
- 80/20 split with approximately the same churn rate in both parts, `random_state = 42`.
- **Scope:** one end-of-quarter snapshot, with no history of each customer over time.

## 6. How the decisions are checked

`python -m unittest` runs [`tests/test_data_prep.py`](../tests/test_data_prep.py), which checks that:

- no column from section 1 can be used to predict (`feature_columns`, `check_no_forbidden`);
- the baseline leaves out the columns in section 3 and keeps those in section 4;
- `clean()` removes the columns in section 2, turns the text "None" into a category, and stops with an error
  if a "constant" column has more than one value;
- train, test and joined have the expected number of rows (6,589 + 454 = 7,043), no customer in two files,
  a 0/1 target with the same churn rate in train and test (≈ 28.4%), and the baseline columns in every file.

[`tests/test_features.py`](../tests/test_features.py) checks that the new features are calculated correctly and that the original data is not changed. [`tests/test_build_preprocessor.py`](../tests/test_build_preprocessor.py) checks that the preprocessing fills missing values, encodes categories and ignores categories it has not seen before.

## 7. Glossary

| Term | Meaning |
|---|---|
| **Target** | What we want to predict: `Churn` (1 = the customer left, 0 = stayed). |
| **Feature / X** | A column the model uses to predict. *X* is the table of features. |
| **Leakage** | When a feature contains the answer (or information only known after it). The model looks excellent in tests but is useless in practice. |
| **Snapshot** | One picture of the data at a single moment (here, the end of Q3), with no history before or after. |
| **Train set / test set** | The model learns from the train set. The test set is kept aside until the end, to check the final model and the contact strategy on customers it never saw. |
| **Stratified split** | A split that keeps the same churn rate (≈ 28%) in train and test. |
| **Cross-validation (CV), folds** | The train set is cut into 5 parts (*folds*); the model is trained on 4 and checked on the 5th, five times. Used to compare models without touching the test set. |
| **Baseline** | The simple starting model (experiment A). Every new idea is compared against it. |
| **Ablation / with-and-without test** | Train the model with and without a group of columns and compare the results, to see if the group helps. |
| **Feature sets A-H** | A-E are the feature-engineering tests planned in notebook 02, section 11; notebook 04 adds combinations F-H. The final model uses set F. |
| **One-hot encoding** | Turning a text column into one yes/no column per value. Not useful when there are 1,000+ values (e.g. `City`). |
| **Running (cumulative) total** | A value added up over the whole time the customer has been with the company, e.g. `Total Charges`. |
| **Overfitting** | When a model learns details of this sample that do not hold for new customers. |
| **Correlation** | How strongly two columns move together (from −1 to 1). High correlation does not mean two columns are the same. |
| **Association vs causation** | Two things happening together (association) does not prove one causes the other (causation). |
| **Imbalanced classes** | One outcome is much rarer than the other (28% churned vs 72% stayed). |
| **Class weights** | Giving more importance to the rarer class (churners) while the model learns. |
| **Average Precision (AP)** | Main score for comparing models: how well real churners are ranked above the others. A random model gets about 0.28 (the churn rate); a perfect one gets 1. |
| **Lift** | Of the customers we contact (e.g. the 20% with the highest risk), how many times more churners we find than by picking customers at random. |
| **ROC-AUC** | A general score (0.5 = random, 1 = perfect) of how well the model separates churners from non-churners. |
| **Brier score** | How far the predicted probabilities are from what actually happened. Lower is better. |
| **CLTV** | Customer Lifetime Value: an estimate of how much a customer is worth to the company. |
| **Prioritisation** | Deciding who to call first (highest churn risk) and how much to offer them (based on CLTV). |
| **Unit test** | A small automatic check that a piece of code does what we expect. |
| **Out-of-fold (OOF) prediction** | A prediction made for a training customer when that customer belongs to a validation fold. |
| **Contact capacity** | The share of customers the team can actually call in one campaign. |
