# edsb26-g7

**Group Name:** EDSB26_G7

**Students (number):**
- Afonso Pereira (20250312)
- Mariana Pedro (20250307)
- Marta Rodrigues Berardo (20250316)
- Martina Roque (20250310)


# Telco Customer Churn – Retention Management

## Project introduction
### Project objective
- The purpose of this project is to develop a classification model that predicts customer churn using demographic, location, service and billing data, with customer status as the target.

- The model distinguishes between customers who **Churned** and those who **Stayed**, excluding newly joined customers from the core analysis.

- The estimated churn risk is then used to prioritize customers for a retention intervention.

- By directing limited retention resources towards customers whose outcomes may still be influenced, the project aims to support more effective retention management and reduce the business costs associated with customer churn.


### Methods Used
- Data Integration
- Data Cleaning and Preprocessing
- Exploratory Data Analysis and Descriptive Statistics
- Supervised Machine Learning
- Model Evaluation
- Customer Risk Prioritization
- Data Visualization
- Model Deployment (Streamlit app on Hugging Face Spaces)

### Technologies
- Python 3.13 (pandas, scikit-learn, matplotlib, seaborn, ydata-profiling)
- Jupyter Notebooks
- Streamlit and Hugging Face Spaces
- Git and GitHub

## Data Description
Single end-of-quarter (Q3) snapshot of **7,043 customers**, all in California, provided in five Excel files (`data/raw/`):

| Table | Content | Join key |
|---|---|---|
| Demographics | Gender, age, marital status, dependents | `Customer ID` |
| Location | City, ZIP code, coordinates | `Customer ID` |
| Population | Population estimate per ZIP code | `Zip Code` |
| Services | Tenure, offer, subscribed services, contract, billing and charges | `Customer ID` |
| Status | Customer status, churn outcome, satisfaction, IBM churn score, CLTV, churn reasons | `Customer ID` |

- After joining: one row per customer (7,043 rows, keys verified).
- **Modelling population:** Churned + Stayed = **6,589 customers** (≈ 28.4% churn). The 454 **Joined** customers are excluded from the model and scored at the end.
- **Not used as predictors:** churn outcome encodings, post-churn reasons, `Churn Score` (IBM benchmark only), `Satisfaction Score` (leaks the outcome) and `CLTV`.
- Full field description: [`docs/dataset_explanation.md`](docs/dataset_explanation.md).

## Methodology
1. **Data integration** – load, validate keys, merge, consistency checks, define population and target, stratified 80/20 train/test split.
2. **Exploratory data analysis** – churn drivers, churn reasons, geography, correlations, business insights.
3. **Feature engineering and preprocessing** – new features, encoding and scaling inside scikit-learn pipelines.
4. **Modelling** – baselines, model comparison with stratified cross-validation, tuning, final evaluation on the holdout set, benchmark against the IBM churn score.
5. **Interpretability** – global and customer-level drivers of churn risk.
6. **Retention prioritization** – rank current customers for a retention intervention under limited capacity.
7. **Deployment** – Streamlit app published on Hugging Face Spaces.

## Repository Structure
```
edsb26-g7/
├── app/                  # Streamlit app (deployed on Hugging Face Spaces)
├── data/
│   ├── raw/              # original Excel files (never modified)
│   └── processed/        # created by notebook 01 (not tracked by Git)
├── docs/                 # dataset documentation
├── notebooks/
│   ├── 01_data_integration.ipynb
│   └── 02_eda.ipynb
├── outputs/
│   ├── figures/          # charts used in the presentation
│   └── profiling/        # ydata-profiling report of the training set (HTML)
├── src/
│   ├── config.py         # paths, random seed and column groups
│   └── data_prep.py      # load, merge, validate, clean and split
├── requirements.txt
└── README.md
```

## Environment Setup (Windows)
```powershell
git clone https://github.com/marianacordeiropedro-blip/edsb26-g7.git
cd edsb26-g7
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
In VS Code select the `.venv` interpreter and kernel, then run `notebooks/01_data_integration.ipynb` (**Restart & Run All**) – it creates the files in `data/processed/` used by the other notebooks.

## Deliverables
- Jupyter notebook with the full analysis
- Business presentation for the Head of Customer Retention
- Prioritized list of customers for retention
- Streamlit app on Hugging Face Spaces

## Contributing agreement
- Nobody pushes directly to `main`.
- One branch per task (`type/short-description`, e.g. `eda/contract-tenure`).
- Small commits with clear messages in English (e.g. `Add churn rate by contract`).
- Every change reaches `main` through a Pull Request approved by at least one other group member.
- The reviewer runs the notebook from start to finish before approving.
- Only one person edits a given notebook at a time.
- Original data in `data/raw/` is never modified.
- `random_state = 42` everywhere.