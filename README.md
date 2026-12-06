# edsb26-g7

**Group Name:** EDSB26_G7

**Students (number):**
- Afonso Pereira (20250312)
- Mariana Pedro (20250307)
- Marta Rodrigues Berardo (20250316)
- Martina Roque (20250310)


# Telco Customer Churn - Retention Management

## Project Objective

We built a model that flags the customers most likely to leave, so the retention team knows who to contact first.

Churn risk sets the order of the calls, CLTV sets how much to offer each customer, and the team's contact capacity sets how far down the list to go.

## Technologies

- Python 3.13
- pandas, NumPy and scikit-learn
- Matplotlib, Seaborn and ydata-profiling
- Jupyter Notebooks
- unittest
- Git and GitHub
- Gradio app, ready to be published on Hugging Face Spaces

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

The 454 customers who joined this quarter have no outcome yet, so we keep them apart and don't use them to train or test.

We left out columns that could give away the answer: churn reasons, Satisfaction Score and IBM's own Churn Score.

CLTV is not used to predict churn; it only decides how much to offer each customer.

Further details:
- [Dataset explanation](docs/dataset_explanation.md)
- [Methodological decisions](docs/decisions.md)

## Methodology

| Notebook | What it does |
|---|---|
| 01 Data integration | Merges the five Excel files, cleans them, defines the target and makes the 80/20 split. |
| 02 EDA | Looks at which customer characteristics go with churn, using the train set only. |
| 03 Feature engineering | Builds the alternative feature sets and the preprocessing pipelines. |
| 04 Modelling | Compares feature sets and models, tunes the best one and chooses the threshold. |
| 05 Retention action plan | Explains the model, compares contact capacities and suggests an action for each customer. |

The final model is saved to `outputs/deployment` and used by the Gradio app.

We compared models with stratified 5-fold cross-validation (random_state = 42), using Average Precision as the main score.

We only opened the test set at the end, to score the final model and to check the contact strategy. See [Methodological decisions](docs/decisions.md#5-how-the-data-is-used).

## Final Model

| Configuration / Metric | Result |
|---|---:|
| Model | HistGradientBoosting |
| Selected predictors | 22 |
| Learning rate | 0.05 |
| Maximum leaf nodes | 15 |
| L2 regularisation | 1.0 |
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
- If the team calls the 20% of customers with the highest risk, it reaches 62.9% of the customers who leave (out-of-fold predictions on the train set). That is about 3 times better than calling at random (lift 3.1).
- On the test set, which the model never saw, the same rule reaches 63.6% of those who leave (lift 3.2).
- Risk decides who we call first; CLTV decides how much we offer.
- Competitor offers are the most common churn reason, followed by support staff attitude and dissatisfaction.

## Limitations

- The data is one end-of-quarter snapshot, with no history of each customer over time.
- The model finds customers who left in the past; we haven't tested it on future customers yet.
- Whether the retention actions work should be tested in a real campaign, for example by comparing contacted and non-contacted customers.

## Repository Structure

```
edsb26-g7/
├── app/                  (Gradio app, see app/README.md)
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
│   ├── test_build_preprocessor.py
│   └── test_app.py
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

Notebooks 04 and 05 both call `build_model_features` from `src/features.py`, so the features are built in exactly the same way.

To run the automated tests after Notebook 01:

```powershell
python -m unittest
```

## Retention App

The Gradio app turns the model and the retention plan into a tool for the retention team:
who to call, what action each customer gets, why each customer is at risk and what to offer.

- The app is ready to be published as a Hugging Face Space (Gradio SDK): all the required files and the Space configuration are prepared.
- Details: [app/README.md](app/README.md)

To run it on your computer, with the `.venv` active:

```powershell
pip install -r app/requirements.txt
python app/app.py
```

Then open http://127.0.0.1:7860.

## Deliverables

- Five Jupyter notebooks covering the analytical workflow
- Trained model and historical test-set predictions
- Retention Action Plan
- Business presentation for the Head of Customer Retention
- Gradio app, ready to be published on Hugging Face Spaces

## Contributing agreement

- Nobody pushes directly to `main`.
- One branch per task.
- Small commits with clear messages in English.
- Every change reaches `main` through a Pull Request approved by at least one other group member.
- The reviewer runs the notebook from start to finish before approving.
- `python -m unittest` must pass before a Pull Request is approved.
- The test set is used only for final evaluation, never for model selection, threshold optimisation or retention strategy decisions.
- Only one person edits a given notebook at a time.
- Original data in `data/raw/` is never modified.
- `random_state = 42` everywhere.
