# edsb26-g7

**Group Name:** EDSB26_G7

**Students (number):**
- Afonso Pereira (20250312)
- Mariana Pedro (20250307)
- Marta Rodrigues Berardo (20250316)
- Martina Roque (20250310)


# Telco Customer Churn – Retention Management

## Project Objective

Develop a classification model to identify customers at risk of churn and support retention decisions.

The project combines churn risk, customer lifetime value (CLTV) and contact capacity to recommend targeted retention actions and improve resource allocation.

## Technologies

- Python 3.13
- pandas, NumPy and scikit-learn
- Matplotlib, Seaborn and ydata-profiling
- Jupyter Notebooks
- unittest
- Git and GitHub
- Streamlit and Hugging Face Spaces (planned deployment)

## Data Description

The dataset contains a single quarterly snapshot of **7,043 customers** in California, provided in five Excel files.

| Table | Content | Join key |
|---|---|---|
| Demographics | Age, gender and household information | Customer ID |
| Location | City, ZIP code and coordinates | Customer ID |
| Population | Population by ZIP code | Zip Code |
| Services | Contract, tenure, subscriptions and billing | Customer ID |
| Status | Customer status, CLTV and churn reasons | Customer ID |

### Modelling Population

- Total customers: 7,043
- Modelling population: 6,589
- Training set: 5,271
- Test set: 1,318
- Overall churn rate: 28.4%

The 454 newly joined customers are stored separately and excluded from model training and evaluation.

Variables with potential data leakage, including churn reasons, Satisfaction Score and the existing IBM Churn Score, are excluded from the model.

CLTV is used to support retention decisions, not as a model predictor.

Further details:
- [Dataset explanation](docs/dataset_explanation.md)
- [Methodological decisions](docs/decisions.md)

## Methodology

1. **Data Integration:** Merge, clean and validate the original datasets, define the target and create a stratified 80/20 train-test split.
2. **Exploratory Data Analysis:** Identify customer characteristics associated with churn and support feature engineering decisions.
3. **Feature Engineering:** Create alternative feature sets and reusable preprocessing pipelines.
4. **Modelling:** Compare feature sets, perform feature selection, evaluate classification models, optimize hyperparameters and select a classification threshold.
5. **Retention Action Plan:** Interpret the final model, compare contact capacity scenarios and recommend customer-specific retention strategies.
6. **Deployment:** Export the final model for reuse in a planned Streamlit application on Hugging Face Spaces.

Model selection uses stratified 5-fold cross-validation with random_state = 42. Average Precision is the primary evaluation metric.

The independent test set is reserved for the evaluation of the final model and the previously defined contact strategy. It is not used to select features, model parameters, thresholds or contact capacity.

## Final Model

| Configuration / Metric | Result |
|---|---:|
| Model | HistGradientBoosting |
| Selected predictors | 22 |
| Learning rate | 0.05 |
| Maximum leaf nodes | 15 |
| L2 regularization | 1.0 |
| Classification threshold | 0.389 |
| Validation Average Precision (OOF) | 0.881 |
| Validation Brier Score (OOF) | 0.086 |
| Test Average Precision | 0.884 |
| Test ROC-AUC | 0.937 |
| Test Precision | 0.770 |
| Test Recall | 0.770 |
| Test F1-score | 0.770 |

## Key Business Insights

- First-year customers with monthly contracts account for 54.0% of historical churn cases.
- Selecting the 20% of customers with the highest churn risk identifies 62.9% of churn cases using training out-of-fold predictions, achieving a lift of 3.1.
- The same contact strategy identifies 63.6% of churn cases in the independent test set, achieving a lift of 3.2.
- Churn risk determines contact priority, while CLTV determines the level of retention intervention.
- Competitive offers and improved customer service are relevant across all customer segments.

## Limitations

- The dataset represents a single historical quarterly snapshot, rather than a longitudinal customer history.
- The results demonstrate historical churn identification, not verified future forecasting performance.
- The effectiveness of the proposed retention actions should be evaluated through controlled campaigns.

## Repository Structure

```
edsb26-g7/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── dataset_explanation.md
│   └── decisions.md
├── notebooks/
│   ├── 01_data_integration.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modelling.ipynb
│   └── 05_retention_action_plan.ipynb
├── outputs/
│   ├── figures/
│   ├── profiling/
│   └── deployment/
│       ├── telco_churn_model.joblib
│       └── customer_churn_predictions.csv
├── src/
│   ├── config.py
│   ├── data_prep.py
│   ├── features.py
│   ├── build_preprocessor.py
│   └── to_dense.py
├── tests/
│   ├── test_data_prep.py
│   ├── test_features.py
│   └── test_build_preprocessor.py
├── requirements.txt
└── README.md
```

## Environment Setup (Windows)

Using Python 3.13:

```powershell
git clone https://github.com/marianacordeiropedro-blip/edsb26-g7.git
cd edsb26-g7
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Select the `.venv` interpreter and kernel in VS Code.

Run notebooks 01 to 05 in numerical order using Restart & Run All.

Notebook 01 generates the processed datasets, which are not tracked by Git. Notebook 04 exports the final model used by Notebook 05.

The exported model includes the fitted pipeline, selected predictors, classification threshold, customer segmentation cutoffs, evaluation metrics, software versions and training timestamp.

Notebooks 04 and 05 use the shared `build_model_features` function from `src/features.py` to ensure consistent feature engineering.

To run the automated tests after Notebook 01:

```powershell
python -m unittest
```

## Deliverables

- Five Jupyter notebooks covering the analytical workflow
- Trained model and historical test-set predictions
- Retention Action Plan
- Business presentation for the Head of Customer Retention
- Streamlit application on Hugging Face Spaces

## Contributing agreement

- Nobody pushes directly to `main`.
- One branch per task.
- Small commits with clear messages in English.
- Every change reaches `main` through a Pull Request approved by at least one other group member.
- The reviewer runs the notebook from start to finish before approving.
- `python -m unittest` must pass before a Pull Request is approved.
- The test set is used only for final evaluation, never for model selection, threshold optimization or retention strategy decisions.
- Only one person edits a given notebook at a time.
- Original data in `data/raw/` is never modified.
- `random_state = 42` everywhere.
