"""The thinking behind the app: plain Python, no web page here.

- score_customers   -> chance of leaving, risk level and value of every customer
- explain           -> why each customer is at risk, and the offer that helps most
- plan_campaign     -> who is called, who gets a message, who is kept as a control group
- campaign_numbers  -> simple economics of a campaign (cost and success rate are assumptions)
- export_excel      -> the call list as an Excel file for the retention team

The page itself (layout, colours, text) is in app.py.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))                  # so that "src" can be imported
from src.features import build_model_features  # noqa: E402  same function as notebooks 04/05

# ---------------------------------------------------------------- load once
# The final model saved by notebook 04 - the app uses exactly the same file.
saved = joblib.load(ROOT / "outputs" / "deployment" / "telco_churn_model.joblib")
MODEL = saved["model"]                          # preprocessing + HistGradientBoosting
FEATURES = saved["features"]                    # the 22 predictors, in order
THRESHOLD = saved["threshold"]                  # 0.389: at or above = "Medium" risk
HIGH_RISK = saved["high_risk_cutoff"]           # ~0.64: at or above = "High" risk (top 20%)
CLTV_MEDIAN = saved["cltv_median"]              # 4,531: higher / lower value
METRICS = saved["metrics"]                      # validation_ap, test_ap, test_roc_auc, ...
STATS = json.loads((HERE / "app_stats.json").read_text())  # from app/prepare_app_files.py

EXAMPLE = pd.read_csv(HERE / "example_customers.csv", keep_default_na=False, na_values=[""])
ZIPS = pd.read_csv(HERE / "zip_codes.csv").set_index("Zip Code")

# Columns a customer file must have (Latitude and Population can come from Zip Code).
REQUIRED = [
    "Customer ID", "Age", "Married", "Number of Dependents", "Number of Referrals",
    "Tenure in Months", "Contract", "Offer", "Internet Service", "Internet Type",
    "Online Security", "Online Backup", "Device Protection Plan", "Premium Tech Support",
    "Streaming Movies", "Unlimited Data", "Paperless Billing", "Payment Method",
    "Monthly Charge", "Latitude", "Population",
]

# Retention action plan: notebook 05 and the presentation (slides 10, 11 and 25).
# Churn risk decides WHO to contact; customer value decides HOW MUCH to invest.
PERSONAL = "Personalised retention"
DIGITAL = "Low-cost digital outreach"
LOYALTY = "Loyalty and monitoring"
STANDARD = "Standard service"
CONTROL = "Control group - do not contact"
ACTIONS = {
    ("Call", "Higher value"): PERSONAL,
    ("Call", "Lower value"): DIGITAL,
    ("Call", "Unknown value"): "Contact",
    ("Control", "Higher value"): CONTROL,
    ("Control", "Lower value"): CONTROL,
    ("Control", "Unknown value"): CONTROL,
    ("Monitor", "Higher value"): LOYALTY,
    ("Monitor", "Lower value"): STANDARD,
    ("Monitor", "Unknown value"): STANDARD,
}
# What each action means (slide 11) and how to measure it (the KPI of each group).
ACTION_TEXT = {
    PERSONAL: "Personal calls and tailored contract reviews.",
    DIGITAL: "Digital outreach (e.g. email, SMS) and competitive plan reviews.",
    LOYALTY: "Priority technical support and personalised renewal reminders.",
    STANDARD: "Automated contract expiry reminders, digital self-service and regular "
              "churn-risk monitoring.",
}
ACTION_KPI = {PERSONAL: "Retention rate", DIGITAL: "Retention rate - cost per contact",
              LOYALTY: "Retention rate", STANDARD: "Churn rate"}

# Plan B when no extra (card, security, support) helps. First-year monthly customers (54% of
# churn, slide 8) get the onboarding call of slide 12; the others: only the contract helps.
FIRST_YEAR_MONTHS = 12
ONBOARDING = "Onboarding call and proactive support"
CONTRACT_ONLY = "Only the contract helps"
MIN_EFFECT = 0.03         # a reason or an offer must move the chance of leaving by 3 points or more
CONTROL_SHARE = 0.10      # pilot: about 1 in 10 customers selected for contact, in each segment
CONTROL_MIN = 100         # below this, the control group only gives a rough indication


# ---------------------------------------------------------------- scoring
def tidy(customers):
    """Make an uploaded file look like the data the model was trained on."""
    X = customers.copy()
    # Excel files write "None" for "no offer" / "no internet"; use the model's labels.
    X["Offer"] = X["Offer"].replace("None", "No Offer")
    X["Internet Type"] = X["Internet Type"].replace("None", "No Internet Service")
    # Latitude and Population can be looked up from the ZIP code.
    if "Zip Code" in X.columns:
        for col in ["Latitude", "Population"]:
            if col not in X.columns:
                X[col] = X["Zip Code"].map(ZIPS[col])
    return X


def churn_probability(customers):
    """Probability (0 to 1) that each customer leaves."""
    X = build_model_features(customers)[FEATURES]
    return MODEL.predict_proba(X)[:, 1]


def risk_level(p):
    """High = top 20% (notebook 05); Medium = above the model threshold (notebook 04)."""
    if p >= HIGH_RISK:
        return "High"
    if p >= THRESHOLD:
        return "Medium"
    return "Low"


# How the team sees the value group: a name, not a dollar figure (the rule is CLTV >= median).
SEGMENTS = {"Higher value": "High value", "Lower value": "Standard", "Unknown value": ""}


def value_group(cltv):
    if pd.isna(cltv) or cltv <= 0:
        return "Unknown value"
    return "Higher value" if cltv >= CLTV_MEDIAN else "Lower value"


def read_file(file):
    """The uploaded file, or the sample of test customers when there is none."""
    if file is None:
        return EXAMPLE.copy(), "Sample: 1,318 AnchorTel customers"
    path = Path(file)
    if path.suffix.lower() in (".xlsx", ".xls"):
        data = pd.read_excel(path, keep_default_na=False, na_values=[""])
    else:
        data = pd.read_csv(path, keep_default_na=False, na_values=[""])
    return data, f"{path.name}: {len(data):,} customers"


class MissingColumns(ValueError):
    pass


def score_customers(data):
    """Chance of leaving, risk and value of each customer, riskiest first.

    Ranked by risk only (notebook 05, 4.1: finds more leavers than risk x value);
    the customer's value decides the type of contact, not who is contacted.
    """
    customers = tidy(data)
    missing = [c for c in REQUIRED if c not in customers.columns]
    if missing:
        raise MissingColumns(f"The file is missing these columns: {', '.join(missing)}")
    if "CLTV" not in customers.columns:
        customers["CLTV"] = np.nan
    if "City" not in customers.columns:
        customers["City"] = ""
    customers["Chance of leaving"] = churn_probability(customers)
    customers["Risk"] = customers["Chance of leaving"].apply(risk_level)
    customers["Value"] = customers["CLTV"].apply(value_group)
    return customers.sort_values(["Chance of leaving", "Customer ID"],
                                 ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- reasons and offers
# How it works: change ONE thing in the customer's data, ask the model again and
# see how much the chance of leaving moves. Same idea as notebook 05 (#8).
# These are patterns the model learned, not proof that the change causes it.
#
# Reasons only use the relationship and the services - not age, marital status or
# family - because those cannot be changed and do not belong in a call script.
# Each reason: (column, value of a typical loyal customer, when it applies, how to say it)
def _months(n):
    return f"{n:.0f} month" + ("" if n == 1 else "s")


# The "when it applies" parts work on the whole table at once (fast).
REASONS = [
    ("Tenure in Months", 42, lambda c: c["Tenure in Months"] < 24,
     lambda c: (f"New customer ({_months(c['Tenure in Months'])})"
                if c["Tenure in Months"] <= 12 else f"Only {_months(c['Tenure in Months'])} with us")),
    ("Contract", "Two Year", lambda c: c["Contract"] != "Two Year",
     lambda c: "Month-to-month contract" if c["Contract"] == "Month-to-Month" else "One-year contract"),
    ("Number of Referrals", 3, lambda c: c["Number of Referrals"] < 2,
     lambda c: "Never referred a friend" if c["Number of Referrals"] == 0 else "Referred only 1 friend"),
    ("Monthly Charge", 73, lambda c: c["Monthly Charge"] > 73,
     lambda c: f"High monthly bill (${c['Monthly Charge']:.0f})"),
    ("Payment Method", "Credit Card", lambda c: c["Payment Method"] != "Credit Card",
     lambda c: f"Pays by {c['Payment Method'].lower()}"),
    ("Online Security", "Yes", lambda c: (c["Internet Service"] == "Yes") & (c["Online Security"] == "No"),
     lambda c: "No online security"),
    ("Premium Tech Support", "Yes",
     lambda c: (c["Internet Service"] == "Yes") & (c["Premium Tech Support"] == "No"),
     lambda c: "No premium tech support"),
]

# Each offer: (column, new value, when it can be offered, how to say it)
CONTRACT_OFFERS = [
    ("Contract", "One Year", lambda c: c["Contract"] == "Month-to-Month", "Move to a 1-year contract"),
    ("Contract", "Two Year", lambda c: c["Contract"] != "Two Year", "Move to a 2-year contract"),
]
OTHER_OFFERS = [
    ("Online Security", "Yes", lambda c: (c["Internet Service"] == "Yes") & (c["Online Security"] == "No"),
     "Add online security"),
    ("Premium Tech Support", "Yes",
     lambda c: (c["Internet Service"] == "Yes") & (c["Premium Tech Support"] == "No"),
     "Add premium tech support"),
    ("Payment Method", "Credit Card", lambda c: c["Payment Method"] != "Credit Card",
     "Switch to card payment"),
]
# Marketing offers A-E are not suggested: the data never says what they contain, and they
# follow time with AnchorTel (A/B go to long-standing customers), so their "effect" is not real.
OFFERS = CONTRACT_OFFERS + OTHER_OFFERS


def _effects(customers, changes):
    """For each change, how much lower the chance of leaving would be (NaN if not possible)."""
    base = customers["Chance of leaving"].to_numpy()
    out = {}
    for col, value, applies, label in changes:
        mask = np.asarray(applies(customers), dtype=bool)
        effect = np.full(len(customers), np.nan)
        if mask.any():
            changed = customers.loc[mask].copy()
            changed[col] = value
            effect[mask] = base[mask] - churn_probability(changed)
        out[label] = effect
    return pd.DataFrame(out, index=customers.index)


def reason_effects(customers):
    """Columns = reasons (in the customer's own words come later), values = effect."""
    changes = [(col, base, applies, col) for col, base, applies, _ in REASONS]
    return _effects(customers, changes)


def offer_effects(customers):
    """Columns = offers, values = how many points the chance of leaving drops."""
    return _effects(customers, OFFERS)


def first_year_monthly(customers):
    """First-year customers on a month-to-month contract: the priority segment (slide 8)."""
    return (customers["Tenure in Months"] <= FIRST_YEAR_MONTHS) & \
        (customers["Contract"] == "Month-to-Month")


def explain(customers):
    """Add "Why at risk" (top 2 reasons) and "Best offer" (+ chance after it) to each customer."""
    result = customers.copy()
    if result.empty:
        return result.assign(**{"Why at risk": [], "Best offer": [], "Chance after offer": [],
                                 "Alternative offer": []})
    reasons = reason_effects(result)
    phrase = {col: say for col, _, _, say in REASONS}
    why = []
    for i, row in reasons.iterrows():
        top = row[row >= MIN_EFFECT].sort_values(ascending=False).head(2)
        why.append(" · ".join(phrase[col](result.loc[i]) for col in top.index))
    result["Why at risk"] = why

    offers = offer_effects(result)
    other = [label for *_, label in OTHER_OFFERS]
    for name, cols in [("Best offer", list(offers.columns)), ("Alternative offer", other)]:
        best = offers[cols].where(offers[cols] >= MIN_EFFECT)
        has_offer = best.notna().any(axis=1)
        result[name] = np.where(has_offer, best.fillna(-1).idxmax(axis=1), "")
        if name == "Best offer":
            drop = best.max(axis=1).fillna(0)
            result["Chance after offer"] = np.where(has_offer, result["Chance of leaving"] - drop, np.nan)
    # No alternative needed when the best offer is already not a contract change.
    result.loc[result["Alternative offer"] == result["Best offer"], "Alternative offer"] = ""
    # Best offer is a contract change and nothing else helps: say what to do instead of a blank.
    contract_labels = [label for *_, label in CONTRACT_OFFERS]
    stuck = result["Best offer"].isin(contract_labels) & (result["Alternative offer"] == "")
    new = first_year_monthly(result)
    result.loc[stuck & new, "Alternative offer"] = ONBOARDING
    result.loc[stuck & ~new, "Alternative offer"] = CONTRACT_ONLY
    return result


# ---------------------------------------------------------------- campaign
def _random_draw(ids):
    """A fixed random number (0 to 1) per customer, from its ID: same customer, same number."""
    return np.array([int(hashlib.md5(str(i).encode()).hexdigest()[:8], 16) / 16**8 for i in ids])


def plan_campaign(scored, capacity, control=False):
    """Mark who is contacted (top `capacity` %), and optionally a randomised control group.

    Pilot (slides 11 and 12): about 1 in 10 of the customers selected for contact, at random
    and in both segments, are NOT contacted. Comparing how many leave in each group shows
    what the campaign really saves. The draw comes from the Customer ID, so moving the
    slider keeps the same customers in the control group.
    """
    plan = scored.copy()
    n = math.ceil(len(plan) * capacity / 100)
    plan["Priority"] = range(1, len(plan) + 1)
    plan["Decision"] = np.where(plan["Priority"] <= n, "Call", "Monitor")
    if control:
        ids = plan["Customer ID"] if "Customer ID" in plan else plan.index
        aside = (plan["Decision"] == "Call") & (_random_draw(ids) < CONTROL_SHARE)
        plan.loc[aside, "Decision"] = "Control"
    plan["Action"] = [ACTIONS[(d, v)] for d, v in zip(plan["Decision"], plan["Value"])]
    return plan


def campaign_numbers(plan, cost, success):
    """Simple economics (notebook 05, #4). Cost and success rate are assumptions.

    Value at stake = sum over contacted customers of (chance of leaving x CLTV).
    Value kept     = success rate x value at stake.
    """
    contacted = plan[plan["Decision"] == "Call"]
    at_stake = (contacted["Chance of leaving"] * contacted["CLTV"].fillna(0)).sum()
    kept = success / 100 * at_stake
    return {"contacted": len(contacted), "control": int((plan["Decision"] == "Control").sum()),
            "leavers": contacted["Chance of leaving"].sum(), "at_stake": at_stake,
            "kept": kept, "cost": len(contacted) * cost, "net": kept - len(contacted) * cost}


# Excel columns: same names as on the page. (column in the plan, name in Excel, width)
EXCEL_COLUMNS = [
    ("Priority", "Priority", 9), ("Customer ID", "Customer ID", 13), ("City", "City", 16),
    ("Risk", "Risk", 8), ("Chance of leaving", "Chance of leaving (%)", 12),
    ("Why at risk", "Why at risk", 46), ("Best offer", "Best offer", 26),
    ("Chance after offer", "Risk after offer (%)", 12), ("Alternative offer", "Other offer", 34),
    ("Contract", "Contract", 15), ("Tenure in Months", "Months with AnchorTel", 12),
    ("Segment", "Segment", 11), ("Monthly Charge", "Monthly bill", 11),
    ("CLTV", "Customer value (CLTV)", 12),
]
LEFT_COLUMN = "Left? (Yes/No, fill in later)"   # for measuring the campaign in 2-3 months


def _write_sheet(writer, name, rows, colour, keep=None, left_column=True, dollars=False):
    """One sheet: readable names, coloured header, fixed widths, % format, filters.

    Work sheets show the segment (High value / Standard); the customer value (CLTV) is
    only in "All customers" (dollars=True), for whoever wants to analyse it.
    """
    from openpyxl.styles import Alignment, Font, PatternFill
    rows = rows.assign(Segment=rows["Value"].map(SEGMENTS))
    if not dollars:
        rows = rows.drop(columns="CLTV", errors="ignore")
    cols = [c for c in EXCEL_COLUMNS if c[0] in rows.columns and (keep is None or c[0] in keep)]
    sheet = rows[[c[0] for c in cols]].rename(columns={c[0]: c[1] for c in cols})
    if left_column:
        sheet[LEFT_COLUMN] = ""
    sheet.to_excel(writer, sheet_name=name, index=False)
    ws = writer.sheets[name]
    ws.sheet_properties.tabColor = colour
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    widths = {c[1]: c[2] for c in cols} | {LEFT_COLUMN: 18}
    for i, col in enumerate(sheet.columns, start=1):
        head = ws.cell(1, i)
        head.font = Font(bold=True, color="FFFFFF")
        head.fill = PatternFill("solid", fgColor=colour)
        head.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[head.column_letter].width = widths.get(col, 14)
        if col.endswith("(%)"):
            for cell in ws[head.column_letter][1:]:
                cell.number_format = "0%"
    ws.row_dimensions[1].height = 32


def export_excel(plan, path, capacity=None):
    """The campaign file for the team, one sheet per job, so nobody contacts the wrong people.

    Summary | Personalised retention | Digital outreach |
    Do NOT contact (only with a control group) | All customers
    """
    from datetime import date
    from openpyxl.styles import Alignment, Font

    calls = plan[(plan["Decision"] == "Call") & (plan["Action"] != DIGITAL)]
    digital = plan[(plan["Decision"] == "Call") & (plan["Action"] == DIGITAL)]
    aside = plan[plan["Decision"] == "Control"]

    lines = [
        ("AnchorTel - retention campaign", ""),
        ("Created on", date.today().strftime("%d %b %Y")),
        ("Customers in the list", f"{len(plan):,}"),
        ("Share contacted", f"top {capacity}% most likely to leave" if capacity else ""),
        ("", ""),
        ("Sheet", "What to do"),
        (f"Personalised retention ({len(calls):,})",
         f"High-value customers. {ACTION_TEXT[PERSONAL]} In order of priority. "
         f"KPI: {ACTION_KPI[PERSONAL].lower()}."),
        (f"Digital outreach ({len(digital):,})",
         f"Standard customers. {ACTION_TEXT[DIGITAL]} KPI: {ACTION_KPI[DIGITAL].lower()}."),
        ("High value", f"Customer value (CLTV) of {CLTV_MEDIAN:,.0f} or more (training median) - "
                       "the top half of AnchorTel customers. They justify a bigger investment."),
    ]
    if len(aside):
        lines.append((f"Do NOT contact ({len(aside):,})",
                      "Control group: leave these customers out of every call, email and SMS "
                      "in this campaign."))
    lines.append(("All customers", "Every customer in the list, riskiest first (for reference)."))
    if len(aside):
        lines += [("", ""),
                  ("In 2-3 months", "Fill in the column 'Left?' in each sheet. Comparing who left "
                                    "among those contacted and in the control group shows what "
                                    "the campaign really saved (retention uplift), against its "
                                    "costs.")]

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(lines).to_excel(writer, sheet_name="Summary", index=False, header=False)
        ws = writer.sheets["Summary"]
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 90
        ws["A1"].font = Font(bold=True, size=14)
        ws.cell(6, 1).font = ws.cell(6, 2).font = Font(bold=True)
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if str(row[0].value).startswith("Do NOT contact"):
                row[0].font = row[1].font = Font(bold=True, color="C00000")

        measure = len(aside) > 0          # 'Left?' column only when there is a control group
        _write_sheet(writer, "Personalised retention", calls, "FF8021", left_column=measure)
        _write_sheet(writer, "Digital outreach", digital, "4E67C8", left_column=measure)
        if len(aside):
            # Only what is needed to recognise them: no offers, so nobody sends one by mistake.
            _write_sheet(writer, "Do NOT contact", aside, "C00000",
                         keep={"Priority", "Customer ID", "City", "Risk", "Chance of leaving"})
        _write_sheet(writer, "All customers", plan, "8E8E93", left_column=False, dollars=True)
    return path
