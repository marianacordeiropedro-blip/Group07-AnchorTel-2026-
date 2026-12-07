---
title: AnchorTel Customer Retention
emoji: 📞
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app/app.py
pinned: false
short_description: EDSB26 Group 7 - who should the retention team call first?
---

# Telco Customer Retention app (EDSB26 - Group 7)

A small Gradio app built on the final model of notebook 04 (HistGradientBoosting, 22
predictors) and the retention plan of notebook 05. It follows the presentation.

You pick the customer list once at the top: the sample (the 1,318 test customers) or your
own CSV/Excel file. Every tab uses it.

## The four tabs

**Who to call**
1. Choose how many customers the team can contact. The cards show how many are likely to
   leave, the value at risk and the expected gain. With the sample, they also show how many
   really left in the test (238 at 20%).
2. See the action for each group: *Personalised retention* for high-value customers and
   *Low-cost digital outreach* for the others, each with its KPI.
3. The list itself: why each customer is at risk, the best offer and another offer without a
   new contract. Download it as an Excel file with one sheet per action.

The **Pilot** checkbox leaves about 1 in 10 of the selected customers out of the campaign, at
random. They go to a *Do NOT contact* sheet. Comparing who leaves in each group later shows if
the campaign worked. *Campaign assumptions* (cost per contact, success rate) sit under the cards.

**Overview** - the campaign on one page: main offer, plan B, the high value / standard split,
main reasons, first-year monthly customers and cities.

**Check a customer** - type a Customer ID and the form fills in. Change any field to try a
what-if. The *New customer* mode compares the three contracts for someone about to sign up.

**How it works** - a plain explanation for the marketing team. The technical numbers are in a
folded section at the bottom.

## A few choices worth knowing

- **Reasons and offers.** The app changes one thing at a time (contract, a service, payment
  method) and checks how much the risk moves. Changes of 3 points or more become reasons and
  offers. Age, marital status and family are never used as reasons.
- **No marketing offers A-E.** The data doesn't say what they contain, so the app can't
  suggest them.
- **Onboarding call.** When only a contract change helps, first-year monthly customers get an
  onboarding call as plan B (they are 22.6% of customers and 54% of churn).
- **No currency.** As in the presentation, customer value is in the units of the data, so the
  app shows 977K, not $977K.

Look: AnchorTel logo (light and dark versions), orange #FF8021 for risk, blue #4E67C8 for buttons.

## The model

The app loads the final model saved by notebook 04,
`outputs/deployment/telco_churn_model.joblib` - the same file notebook 05 uses, so the app
and the notebooks always give the same answers. It does not train anything itself.

## Three numbers the app uses (all inside the model file)

| Number | Value | Meaning |
|---|---|---|
| `threshold` | 0.389 | At or above: customer is *at risk* (notebook 04, best F1) |
| `high_risk_cutoff` | ~0.64 | Probability at the 80th percentile: *top 20%* segment (notebook 05) |
| `cltv_median` | 4,531 | Higher / lower value segment (notebook 05) |

The threshold says who is at risk; the capacity says who is contacted.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | The page: layout, text, colours and what happens when something changes. |
| `retention.py` | The logic: loads the model, scores customers, reasons and offers, campaign plan, control group, money scenario and Excel export. Builds the features with `src/features.py` → `build_model_features`, the same function as notebooks 04/05. |
| `prepare_app_files.py` | Creates `app_stats.json`, `example_customers.csv` and `zip_codes.csv` from the group's model and `data/processed`. Does not train a model. |
| `app_stats.json` | Numbers from the notebooks shown in the app: leavers found and precision at 10/20/30%, real leavers in the test for each slider position, risk × value comparison, first-year monthly shares and reported churn reasons. |
| `example_customers.csv` | The 1,318 test customers without their outcome, to try the app. |
| `zip_codes.csv` | City, latitude and population of each ZIP code (used by the "Check a customer" tab and to fill missing columns). |
| `logo_light.png`, `logo_dark.png` | AnchorTel logo with a transparent background. |
| `requirements.txt` | What the Hugging Face Space installs. |

## Run it on your computer

From the project folder, with the `.venv` active:

```powershell
pip install -r app/requirements.txt
python app/app.py
```

Open http://127.0.0.1:7860.

If notebook 04 saves a new model, re-create the app files:

```powershell
python app/prepare_app_files.py
```

It prints the numbers to compare with notebook 05 (top 10% / 20% / 30% find
35.0% / 62.9% / 81.1% of the leavers).

## Publishing on Hugging Face

The app is online as a Hugging Face Space: [https://marianapedro-anchortel-retention.hf.space](https://marianapedro-anchortel-retention.hf.space) (sign-in details are shared separately).

Two changes were needed for Hugging Face (ZeroGPU hardware):

- **Python 3.12** in the block at the top of this file. ZeroGPU does not offer Python 3.13, and
  scikit-learn 1.9.1 (the version that saved the model) needs Python 3.11 or newer. The library
  versions are the same as in the project, so the model gives the same results.
- **`ssr_mode=False`** in `app.py`. Hugging Face turns on Gradio's server-side rendering by
  default, and then the page style and the login text are not applied. This changes only the look.

## Customer file format

One row per customer, with the same column names as the merged data
(`data/processed/test.csv`). The app needs: Customer ID, Age, Married, Number of
Dependents, Number of Referrals, Tenure in Months, Contract, Offer, Internet Service,
Internet Type, Online Security, Online Backup, Device Protection Plan, Premium Tech
Support, Streaming Movies, Unlimited Data, Paperless Billing, Payment Method,
Monthly Charge, and Latitude + Population (or Zip Code, to look them up). `CLTV` and
`City` are optional (used for the action, the money scenario and the table).
