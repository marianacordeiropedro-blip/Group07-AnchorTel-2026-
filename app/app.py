"""AnchorTel Customer Retention - who should the retention team call first?

Same four blocks as in class (Week 8):
  1. import the tools
  2. load the model once            -> in retention.py
  3. write the functions             -> the thinking is in retention.py,
                                         here only what turns it into a page
  4. let Gradio build the page (with AnchorTel's logo and colours)

Run it on your computer from the project folder:
    python app/app.py
and open http://127.0.0.1:7860
"""
# ---------------------------------------------------------------- 1. tools
import base64
import html
import math
import os
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

try:  # only on Hugging Face; on your computer the app works without it
    import spaces
except ImportError:
    class spaces:  # does nothing: just lets "@spaces.GPU" below be ignored
        GPU = staticmethod(lambda f: f)

# ---------------------------------------------------------------- 2. load once
import retention as rt  # loads the model of notebook 04 and the app files

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 3. functions
def money(x):
    """1.2M, 340K, 950 - in the dataset's units: the currency is not specified (slide 10)."""
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}{x / 1e6:.1f}M"
    if x >= 1e4:
        return f"{sign}{x / 1e3:.0f}K"
    return f"{sign}{x:,.0f}"


def is_sample(scored):
    """True when the list on screen is the sample (the 1,318 test customers of the slides)."""
    return len(scored) == len(rt.EXAMPLE) and \
        set(scored["Customer ID"]) == set(rt.EXAMPLE["Customer ID"])


def pct(x):
    return f"{x:.0%}"


# ---- small HTML pieces (the look is in CSS, section 4)
def card(label, number, note="", accent=False, text=False):
    """A headline number. text=True for a short phrase instead of a number."""
    css = "at-kpi at-kpi-accent" if accent else "at-kpi"
    num = "at-kpi-num at-kpi-text" if text else "at-kpi-num"
    return (f'<div class="{css}"><div class="at-kpi-label">{label}</div>'
            f'<div class="{num}">{number}</div><div class="at-kpi-note">{note}</div></div>')


def step(number, title):
    """Numbered step title, so a new user knows the order: 1 choose, 2 check, 3 download."""
    return f'<div class="at-step"><span>{number}</span>{title}</div>'


def segment_tag(value):
    """'High value' / 'Standard' label for the table (no dollar figures for the team)."""
    name = rt.SEGMENTS.get(value, "")
    css = "at-seg-high" if name == "High value" else "at-seg-std"
    return f'<span class="at-pill {css}">{name}</span>' if name else ""


def pill(level):
    return f'<span class="at-pill at-pill-{level.lower()}">{level}</span>'


def bar(label, share, note="", grey=False):
    css = "at-bar-fill at-grey" if grey else "at-bar-fill"
    return (f'<div class="at-bar"><span>{html.escape(str(label))}</span><div class="at-bar-track">'
            f'<div class="{css}" style="width:{min(share, 1) * 100:.0f}%"></div></div>'
            f'<b>{note or pct(share)}</b></div>')


def panel(title, body, note=""):
    foot = f'<p class="at-muted">{note}</p>' if note else ""
    return f'<div class="at-panel"><h4>{title}</h4>{body}{foot}</div>'


@spaces.GPU  # needed on a ZeroGPU Space (the model itself runs on the CPU)
def load_source(file=None):
    """Read the customer list once: score everyone, explain the riskiest half."""
    data, label = rt.read_file(file)
    try:
        scored = rt.score_customers(data)
    except rt.MissingColumns as error:
        raise gr.Error(str(error))
    # Reasons and offers for the top 50% (the slider's maximum), so the slider is instant.
    top = math.ceil(len(scored) * 0.5)
    scored = pd.concat([rt.explain(scored.head(top)), scored.iloc[top:]])
    for col in ["Why at risk", "Best offer", "Alternative offer"]:
        scored[col] = scored[col].fillna("")
    source = (f'<div class="at-source"><span class="at-dot"></span>'
              f'<b>Customer list</b>&nbsp;·&nbsp;{html.escape(label)}</div>')
    return scored, source


def campaign_plan(chosen, offers):
    """The campaign in one box: the main offer, its effect, and plan B for who says no."""
    if not len(offers):
        return ""
    main = offers.index[0]
    takers = chosen[chosen["Best offer"] == main]
    before, after = takers["Chance of leaving"].mean(), takers["Chance after offer"].mean()
    left = (f'<div class="at-plan-label">Main offer</div>'
            f'<div class="at-plan-offer">{html.escape(main)}</div>'
            f'<div class="at-plan-n">{len(takers):,} customers</div>'
            f'<div class="at-plan-effect">Average chance of leaving: <b>{before:.0%} → {after:.0%}</b> '
            'if they accept</div>')
    # Plan B: the best offer that needs no new contract; then onboarding (new customers) and,
    # in grey, the customers for whom only the contract helps.
    counts = chosen.loc[chosen["Best offer"] == main, "Alternative offer"]         .replace("", np.nan).dropna().value_counts()
    last = [rt.ONBOARDING, rt.CONTRACT_ONLY]
    order = [o for o in counts.index if o not in last] + [o for o in last if o in counts.index]
    top = max([*counts.tolist(), 1])
    right = '<div class="at-plan-label">If they don’t want a contract</div>' + "".join(
        bar(o, counts[o] / top, f"{counts[o]:,}", grey=o == rt.CONTRACT_ONLY) for o in order)
    return (f'<div class="at-panel at-plan"><h4>Campaign plan</h4>'
            f'<div class="at-grid at-grid-2 at-plan-grid"><div>{left}</div><div>{right}</div></div>'
            '</div>')


def segment_split(chosen):
    """High value vs Standard among the customers to contact: how many, which contact, value at risk."""
    if chosen["CLTV"].isna().all():
        return '<p class="at-muted">No customer value (CLTV) column in this file.</p>'
    rows = []
    for value, action in [("Higher value", rt.PERSONAL), ("Lower value", rt.DIGITAL)]:
        g = chosen[chosen["Value"] == value]
        share = len(g) / len(chosen) if len(chosen) else 0
        at_stake = (g["Chance of leaving"] * g["CLTV"].fillna(0)).sum()
        rows.append(bar(rt.SEGMENTS[value], share, f'{share:.0%}<span class="at-bar-n">{len(g):,}</span>')
                    + f'<div class="at-seg-sub">{action} · {money(at_stake)} value at risk</div>')
    return "".join(rows)


def priority_segment(chosen):
    """Slide 8 (Q1): first-year monthly customers among the customers to contact."""
    fy = rt.first_year_monthly(chosen)
    share = fy.mean() if len(chosen) else 0
    churn = rt.STATS["first_year_monthly_share_churn"]
    base = rt.STATS["first_year_monthly_share_customers"]
    return (bar("First-year, month-to-month", share, f'{share:.0%}<span class="at-bar-n">{fy.sum():,}</span>')
            + bar("All other customers", 1 - share,
                  f'{1 - share:.0%}<span class="at-bar-n">{(~fy).sum():,}</span>', grey=True)
            + f'<p class="at-muted">In the past, this group was {base:.0%} of customers but '
            f'{churn:.0%} of everyone who left. Plan onboarding calls, proactive support and '
            'longer contracts (12 or 24 months).</p>')


def overview_view(scored, capacity, pilot=False):
    """Who the customers to contact are (same selection as "Who to call", so the numbers match)."""
    if scored is None:                      # the customer list is still loading
        return gr.skip()
    plan = rt.plan_campaign(scored, capacity, control=pilot)
    chosen = plan[plan["Decision"] == "Call"]
    n_control = int((plan["Decision"] == "Control").sum())
    at_stake = rt.campaign_numbers(plan, 0, 0)["at_stake"]
    # Each customer has up to two reasons; count how many have each one.
    reasons = (chosen["Why at risk"].str.split(" · ").explode()
               .str.replace(r" \(.*\)", "", regex=True).replace("", np.nan).dropna())
    offers = chosen["Best offer"].replace("", np.nan).dropna().value_counts()
    cards = [
        card("Customers in the list", f"{len(plan):,}", "scored by the model"),
        card("To contact", f"{len(chosen):,}",
             f"+ {n_control:,} in the control group" if pilot else
             f"top {capacity}% most likely to leave", accent=True),
        card("Value at risk", money(at_stake) if plan["CLTV"].notna().any() else "-",
             "customer value (CLTV) we could lose"),
        card("Main offer", html.escape(offers.index[0]) if len(offers) else "-",
             f"best offer for {offers.iloc[0]:,} of them" if len(offers) else "", text=True),
    ]

    by_segment = segment_split(chosen)
    cities = chosen["City"].replace("", np.nan).dropna().value_counts().head(6)
    by_city = "".join(bar(c, n / cities.max(), f"{n:,}") for c, n in cities.items()) or \
        '<p class="at-muted">No city column in this file.</p>'
    by_reason = "".join(bar(r, n / len(chosen)) for r, n in reasons.value_counts().head(5).items())

    return (f'<div class="at-grid">{"".join(cards)}</div>'
            + campaign_plan(chosen, offers)
            + '<div class="at-grid at-grid-2">'
            + panel("To contact, by segment", by_segment,
                    "Value at risk = what each group could take with them if they leave.")
            + panel("Main reasons among customers to contact", by_reason,
                    "Share of customers to contact with each reason (up to two each).")
            + panel("Priority segment: first-year monthly customers", priority_segment(chosen))
            + panel("Cities with the most customers to contact", by_city)
            + '</div>')


SHOW = {"Everyone to contact": ["Call"], "Personalised retention": ["Call"],
        "Digital outreach": ["Call"], "Control group": ["Control"]}


def show_choices(pilot):
    """The "Control group" filter only exists when the pilot is on."""
    names = [k for k in SHOW if pilot or k != "Control group"]
    return gr.update(choices=names, value="Everyone to contact")


def call_list_view(scored, capacity, cost, success, show, pilot=False):
    """Everything on the "Who to call" page."""
    if scored is None:                      # the customer list is still loading
        return (gr.skip(),) * 4
    plan = rt.plan_campaign(scored, capacity, control=pilot)
    nums = rt.campaign_numbers(plan, cost, success)
    contacted = plan[plan["Decision"] == "Call"]
    n_personal = (contacted["Action"] == rt.PERSONAL).sum()
    n_digital = len(contacted) - n_personal
    n_control = nums["control"]
    has_value = plan["CLTV"].notna().any()

    # 1) Headline numbers.
    note = f"top {capacity}% most likely to leave"
    if pilot:
        note += f" (+ {n_control:,} in the control group)"
    leave_note = "if we do nothing"
    actual = rt.STATS["test_leavers_in_top"].get(str(capacity))
    if not pilot and actual is not None and is_sample(scored):
        # The sample is the test set of the slides: there we know who really left.
        leave_note += f" · {actual:,} actually left in the test"
    cards = [card("To contact", f"{nums['contacted']:,}", note),
             card("Likely to leave", f"≈ {nums['leavers']:,.0f}", leave_note, accent=True)]
    if has_value:
        cards += [card("Value at risk", money(nums["at_stake"]), "customer value (CLTV) we could lose"),
                  card("Expected gain", money(nums["net"]), "after campaign costs")]
    kpis = f'<div class="at-grid">{"".join(cards)}</div>'

    # 2) How much to invest in each customer (slides 10-11: risk says who, value says how much).
    def action_card(n, name, who, css=""):
        return (f'<div class="at-action"><div class="at-action-n {css}">{n:,}</div>'
                f'<div><b>{name}</b><br>{who} {rt.ACTION_TEXT[name]}'
                f'<div class="at-action-kpi">KPI: {rt.ACTION_KPI[name]}</div></div></div>')
    cards2 = [action_card(n_personal, rt.PERSONAL, "High-value customers."),
              action_card(n_digital, rt.DIGITAL, "Standard customers.", "at-blue")]
    if pilot:
        small = ('<div class="at-warn">Small group: treat the result as a first sign only.</div>'
                 if n_control < rt.CONTROL_MIN else "")
        cards2.append(
            f'<div class="at-action at-action-control"><div class="at-action-n at-red">{n_control:,}</div>'
            '<div><b>Control group - do not contact</b><br>Chosen at random (about 1 in 10, in both '
            'segments). In 2-3 months, compare how many left here and among the contacted '
            f'customers: the difference is what the campaign really saved.{small}</div></div>')
    actions = f'<div class="at-grid at-grid-2">{"".join(cards2)}</div>'

    # 3) The list, filtered.
    rows = plan[plan["Decision"].isin(SHOW.get(show, ["Call"]))]
    if show == "Personalised retention":
        rows = rows[rows["Action"] == rt.PERSONAL]
    elif show == "Digital outreach":
        rows = rows[rows["Action"] == rt.DIGITAL]
    table = pd.DataFrame({
        "Priority": rows["Priority"],
        "Customer": rows["Customer ID"],
        "City": rows["City"],
        "Risk": rows["Risk"].map(pill),
        "Chance of leaving (%)": rows["Chance of leaving"].map(lambda v: f"{v * 100:.0f}"),
        "Why at risk": rows["Why at risk"],
        "Best offer": rows["Best offer"],
        "Risk after offer (%)": rows["Chance after offer"].map(
            lambda v: "" if pd.isna(v) else f"{v * 100:.0f}"),
        "Other offer": rows["Alternative offer"],
        "Intervention": rows["Action"],
        "Monthly bill": rows["Monthly Charge"].map("{:,.0f}".format),
        "Segment": rows["Value"].map(segment_tag),
    })

    # 5) What-if per capacity, for the "campaign assumptions" box.
    scen = []
    for c in sorted({10, 20, 30, 40, 50, capacity}):
        n = rt.campaign_numbers(rt.plan_campaign(scored, c), cost, success)
        scen.append({"Contact": f"{c}%" + ("  ← now" if c == capacity else ""),
                     "Customers": f"{n['contacted']:,}", "Value kept": money(n["kept"]),
                     "Campaign cost": money(n["cost"]), "Return": money(n["net"])})
    scenarios = pd.DataFrame(scen) if has_value else \
        pd.DataFrame({"Note": ["Add a CLTV column to the file to see the money."]})

    return kpis, actions, table, scenarios


def excel_file(scored, capacity, pilot=False):
    """The campaign file (made after the table is on screen), with today's date in its name."""
    if scored is None:
        return gr.skip()
    from datetime import date
    out_file = Path(tempfile.gettempdir()) / f"AnchorTel_campaign_{date.today():%Y-%m-%d}.xlsx"
    plan = rt.plan_campaign(scored, capacity, control=pilot)
    return str(rt.export_excel(plan, out_file, capacity))


# The form asks for the value group, not dollars (the model never uses CLTV: it only decides
# between a personal offer and a low-cost campaign).
VALUE_CHOICES = ["High value", "Standard", "Unknown"]


def value_to_cltv(value):
    """Form choice -> a CLTV in the right group (a number is also accepted, e.g. in tests)."""
    if isinstance(value, (int, float)):
        return value or np.nan
    return {"High value": rt.CLTV_MEDIAN, "Standard": rt.CLTV_MEDIAN / 2}.get(value, np.nan)


def form_customer(zip_label, age, married, dependents, referrals, tenure, contract, offer,
                  internet_service, internet_type, online_security, online_backup,
                  device_protection, tech_support, streaming_movies, unlimited_data,
                  paperless, payment, monthly_charge, cltv):
    """The form as a one-row customer table (same columns as the customer list)."""
    zip_code = int(zip_label.split(" ")[0])
    if internet_service == "No":
        internet_type = "No Internet Service"
    customer = pd.DataFrame([{
        "Customer ID": "form", "Age": age, "Married": married, "Number of Dependents": dependents,
        "Number of Referrals": referrals, "Tenure in Months": tenure, "Contract": contract,
        "Offer": offer, "Internet Service": internet_service, "Internet Type": internet_type,
        "Online Security": online_security, "Online Backup": online_backup,
        "Device Protection Plan": device_protection, "Premium Tech Support": tech_support,
        "Streaming Movies": streaming_movies, "Unlimited Data": unlimited_data,
        "Paperless Billing": paperless, "Payment Method": payment,
        "Monthly Charge": monthly_charge, "CLTV": value_to_cltv(cltv),
        "Latitude": rt.ZIPS.loc[zip_code, "Latitude"],
        "Population": rt.ZIPS.loc[zip_code, "Population"],
    }])
    return customer


@spaces.GPU
def one_customer(*form):
    """Risk of a single customer typed in the form, as a result card."""
    scored = rt.explain(rt.score_customers(form_customer(*form)))
    row = scored.iloc[0]
    p, level = row["Chance of leaving"], row["Risk"]
    decision = "Call" if level == "High" else "Monitor"
    action = rt.ACTIONS[(decision, row["Value"])]
    headline = {"High": "Likely to leave. Contact soon.",
                "Medium": "Some risk. Worth keeping close.",
                "Low": "Likely to stay."}[level]

    chips = "".join(f'<span class="at-chip">{html.escape(r)}</span>'
                    for r in row["Why at risk"].split(" · ") if r)
    why = f'<h4>Why</h4><div class="at-chips">{chips}</div>' if chips else ""

    effects = rt.offer_effects(scored).iloc[0].dropna()
    effects = effects[effects >= rt.MIN_EFFECT].sort_values(ascending=False).head(4)
    if len(effects):
        items = "".join(f'<li><span>{html.escape(name)}</span><b>{pct(p)} → {pct(p - e)}</b></li>'
                        for name, e in effects.items())
        help_block = (f'<h4>What could help</h4><ul class="at-ideas">{items}</ul>'
                      '<p class="at-muted">One change at a time. These are patterns the model '
                      'learned from past customers, not guarantees.</p>')
    else:
        help_block = '<p class="at-muted">No single offer lowers this risk noticeably.</p>'

    return (
        f'<div class="at-result at-result-{level.lower()}">'
        f'<div class="at-ring" style="--p:{p * 100:.0f}"><span>{pct(p)}</span></div>'
        f'<div><div class="at-kpi-label">Chance of leaving</div>'
        f'<div class="at-headline">{headline}</div>{pill(level)}'
        f'<p><b>Contact:</b> {html.escape(action)}</p></div></div>'
        + (f'<p class="at-muted">{html.escape(rt.ACTION_TEXT[action])}</p>'
           if action in rt.ACTION_TEXT else "")
        + f'{why}{help_block}'
    )


# ---- "Check a customer": an existing customer (by ID) or a new one (which contract?)
EXISTING, NEW = "Existing customer", "New customer - which contract?"
# The form fields, in order, and the matching column of the customer list.
FORM_COLUMNS = ["Zip Code", "Age", "Married", "Number of Dependents", "Number of Referrals",
                "Tenure in Months", "Contract", "Offer", "Internet Service", "Internet Type",
                "Online Security", "Online Backup", "Device Protection Plan", "Premium Tech Support",
                "Streaming Movies", "Unlimited Data", "Paperless Billing", "Payment Method",
                "Monthly Charge", "CLTV"]
FORM_NAMES = ["ZIP code", "age", "married", "dependents", "friends referred", "months with AnchorTel",
              "contract", "last offer", "internet", "internet type", "online security",
              "online backup", "device protection", "tech support", "streaming movies",
              "unlimited data", "paperless billing", "payment method", "monthly bill",
              "customer value"]
CONTRACTS = {"Month-to-Month": "Month-to-month", "One Year": "1-year contract",
             "Two Year": "2-year contract"}
NEW_MONTHS = 6   # new customers are compared at month 6 (the first months are hard to predict)


def id_choices(scored):
    """Customer IDs of the list, most likely to leave first (empty box = nobody chosen)."""
    if scored is None or "Customer ID" not in scored:
        return gr.update(choices=[], value=None)
    return gr.update(choices=scored["Customer ID"].astype(str).tolist(), value=None)


def find_customer(customer_id, scored):
    """Fill the form with this customer's data; also remember it, to spot what-if changes."""
    if not customer_id or scored is None:
        return [gr.update()] * len(FORM_COLUMNS) + [None]
    row = scored[scored["Customer ID"].astype(str) == customer_id].iloc[0]
    values = []
    for col in FORM_COLUMNS:
        v = row.get(col)
        if col == "Zip Code":
            v = f"{int(v)} - {rt.ZIPS.loc[int(v), 'City']}" if v in rt.ZIPS.index else None
        elif col == "Internet Type" and v == "No Internet Service":
            v = None                                    # the box only lists real internet types
        elif col == "Monthly Charge":
            v = float(np.clip(round(v), 18, 120))       # the slider goes in whole dollars
        elif col == "CLTV":
            v = rt.SEGMENTS[rt.value_group(v)] or "Unknown"
        elif isinstance(v, (np.integer, np.floating)):
            v = v.item()
        values.append(v)
    updates = [gr.update() if v is None else v for v in values]
    return updates + [{"id": customer_id, "values": values}]


def _same(a, b):
    try:
        return abs(float(a) - float(b)) < 0.5
    except (TypeError, ValueError):
        return str(a) == str(b)


@spaces.GPU
def new_customer_view(*form):
    """A new customer with this profile: chance of leaving at month 6 with each contract."""
    base = form_customer(*form).assign(**{"Tenure in Months": NEW_MONTHS, "Number of Referrals": 0,
                                          "Offer": "No Offer", "CLTV": np.nan})
    options = pd.concat([base.assign(Contract=c) for c in CONTRACTS], ignore_index=True)
    options = rt.score_customers(options)
    probs = options["Chance of leaving"].to_numpy()
    best = int(probs.argmin())
    names = list(CONTRACTS.values())
    level = rt.risk_level(probs[best])
    ring = (f'<div class="at-result at-result-{level.lower()}">'
            f'<div class="at-ring" style="--p:{probs[best] * 100:.0f}"><span>{pct(probs[best])}</span></div>'
            f'<div><div class="at-kpi-label">Chance of leaving after {NEW_MONTHS} months</div>'
            f'<div class="at-headline">Offer a {names[best]}</div>{pill(level)}'
            f'<p>Against {pct(probs[0])} with a month-to-month contract.</p></div></div>')
    bars = "".join(bar(n + (" ✓" if i == best else ""), p, pct(p))
                   for i, (n, p) in enumerate(zip(names, probs)))

    # Plan B: for who still wants month-to-month, which extra lowers the risk most.
    effects = rt._effects(options.iloc[[0]], rt.OTHER_OFFERS).iloc[0].dropna()
    effects = effects[effects >= rt.MIN_EFFECT].sort_values(ascending=False).head(3)
    if len(effects):
        items = "".join(f'<li><span>{html.escape(n)}</span><b>{pct(probs[0])} → {pct(probs[0] - e)}</b></li>'
                        for n, e in effects.items())
        plan_b = f'<h4>If they want month-to-month, this also helps</h4><ul class="at-ideas">{items}</ul>'
    else:
        plan_b = ""
    return (f'{ring}<h4>The three contracts</h4><div class="at-new-bars">{bars}</div>{plan_b}'
            '<p class="at-muted">For a customer with this profile. Based on past customers: the '
            f'first months are hard to predict, so we compare the contracts at month {NEW_MONTHS}. '
            'Patterns, not guarantees.</p>')


def check_view(mode, original, *form):
    """Result card for the "Check a customer" tab."""
    if mode == NEW:
        return new_customer_view(*form)
    note = ""
    if original:
        changed = [name for name, a, b in zip(FORM_NAMES, form, original["values"])
                   if b is not None and not _same(a, b)]
        cid = html.escape(original["id"])
        note = (f'<div class="at-whatif">What-if for {cid}: changed {", ".join(changed)}. '
                'Not the real customer data.</div>' if changed else
                f'<div class="at-whatif at-real">Real data for customer {cid}. '
                'Change any field to try a what-if.</div>')
    return note + one_customer(*form)


def mode_view(mode):
    """New customers have no ID, history, contract or value yet: hide those fields."""
    show = gr.update(visible=mode == EXISTING)
    return [show] * 6


# ---------------------------------------------------------------- 4. the page
def choices(column):
    return sorted(rt.EXAMPLE[column].dropna().unique().tolist())


def logo_html():
    """Logo in black for light mode and white for dark mode."""
    def img(name, css):
        data = base64.b64encode((HERE / name).read_bytes()).decode()
        return f'<img class="{css}" src="data:image/png;base64,{data}" alt="AnchorTel">'
    return (f'<header class="at-header">{img("logo_light.png", "at-logo at-logo-light")}'
            f'{img("logo_dark.png", "at-logo at-logo-dark")}'
            '<div class="at-header-text"><h1>Retain the right customers, not simply more customers.</h1>'
            '<p>A decision-support tool to identify high-risk customers, prioritise contact and '
            'guide retention actions.</p>'
            '</div></header>')


def login_html():
    """Same logo and colours on the login screen (only used when the login is on)."""
    def img(name, css):
        data = base64.b64encode((HERE / name).read_bytes()).decode()
        return f'<img class="{css}" src="data:image/png;base64,{data}" alt="AnchorTel">'
    # The page's own CSS is not loaded on the login screen, so its style lives here.
    style = ('<style>'
             '.at-login{text-align:center;padding:8px 0 4px;}'
             '.at-login img{height:44px;width:auto;margin:0 auto 14px;}'
             '.at-login .at-logo-dark{display:none;}'
             '.dark .at-login .at-logo-light{display:none;}'
             '.dark .at-login .at-logo-dark{display:block;}'
             '.at-login h2{margin:0;font-size:20px;font-weight:600;}'
             '.at-login p{margin:6px 0 0;color:#6E6E73;font-size:14px;}'
             # Gradio writes the form in the browser's language (e.g. Portuguese).
             # To keep everything in English, hide its words and show ours instead.
             '.panel:has(.at-login) > h2{display:none;}'
             '.panel:has(.at-login) label [data-testid=block-info],'
             '.panel:has(.at-login) .creds,'
             '.panel:has(.at-login) > button{font-size:0 !important;}'
             '.panel:has(.at-login) label:has(input[type=text]) [data-testid=block-info]::before'
             '{content:"Username";font-size:var(--block-info-text-size,12px);}'
             '.panel:has(.at-login) label:has(input[type=password]) [data-testid=block-info]::before'
             '{content:"Password";font-size:var(--block-info-text-size,12px);}'
             '.panel:has(.at-login) .creds::before{content:"Wrong username or password.";font-size:14px;}'
             '.panel:has(.at-login) > button::before{content:"Sign in";font-size:var(--button-large-text-size,16px);}'
             '</style>')
    return (style + '<div class="at-login">'
            f'{img("logo_light.png", "at-logo-light")}'
            f'{img("logo_dark.png", "at-logo-dark")}'
            '<h2>Customer Retention</h2>'
            '<p>Please sign in with the details you received.</p></div>')


def shades(c500, light, dark, name):
    """A Gradio colour scale from AnchorTel's colour (c500) plus lighter/darker steps."""
    return gr.themes.Color(*light, c500, *dark, name=name)


ORANGE = shades("#FF8021", ["#FFF4EC", "#FFE4D1", "#FFC9A3", "#FFAD75", "#FF9447"],
                ["#E86A0C", "#C2560A", "#9A440B", "#7A370C", "#431C05"], "anchor_orange")
BLUE = shades("#4E67C8", ["#EEF1FB", "#DCE2F6", "#B9C4EE", "#95A6E5", "#7287DA"],
              ["#3E53AD", "#33448C", "#29376F", "#212C58", "#141A35"], "anchor_blue")
SYSTEM_FONT = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "system-ui", "sans-serif"]

THEME = gr.themes.Base(
    primary_hue=BLUE, secondary_hue=ORANGE, neutral_hue=gr.themes.colors.gray,
    font=SYSTEM_FONT, font_mono=SYSTEM_FONT, radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#F5F5F7", body_background_fill_dark="#0B0B0D",
    block_background_fill="#FFFFFF", block_background_fill_dark="#1C1C1E",
    block_border_width="0px", block_shadow="0 1px 2px rgba(0,0,0,.04), 0 6px 20px rgba(0,0,0,.05)",
    button_primary_background_fill="#4E67C8", button_primary_background_fill_hover="#3E53AD",
    button_primary_text_color="#FFFFFF", slider_color="#FF8021", slider_color_dark="#FF8021",
    checkbox_background_color_selected="#4E67C8", checkbox_border_color_selected="#4E67C8",
)

CSS = """
:root { --at-orange:#FF8021; --at-blue:#4E67C8; --at-ink:#1D1D1F; --at-muted:#6E6E73;
        --at-card:#FFFFFF; --at-soft:#FFF4EC; --at-line:rgba(0,0,0,.07); }
.dark { --at-ink:#F5F5F7; --at-muted:#A1A1A6; --at-card:#1C1C1E; --at-soft:#2A1D14;
        --at-line:rgba(255,255,255,.09); }
.gradio-container { width:100% !important; max-width:min(1240px, 100%) !important;
                    margin:0 auto !important; }
footer { display: none !important; }

/* Header: logo + one clear promise */
.at-header { display:flex; align-items:center; gap:32px; padding:28px 4px 8px; flex-wrap:wrap; }
.at-logo { height:52px; width:auto; }
.at-logo-dark { display:none; }
.dark .at-logo-light { display:none; }
.dark .at-logo-dark { display:block; }
.at-header-text h1 { font-size:clamp(1.5rem,3vw,2.3rem); line-height:1.08; letter-spacing:-0.025em;
                     font-weight:700; margin:0; color:var(--at-ink); }
.at-header-text p { margin:6px 0 0; color:var(--at-muted); font-size:1.05rem; }

/* Which customer list is in use */
.at-source { display:flex; align-items:center; flex-wrap:wrap; gap:4px; color:var(--at-ink);
             font-size:.95rem; padding:10px 4px; }
.at-source b { white-space:nowrap; }
.at-dot { width:8px; height:8px; border-radius:50%; background:#34C759; margin-right:8px; flex:none; }
.at-sourcebar { align-items:center !important; }
.at-sourcebar button { white-space:nowrap; }

/* Tabs: quiet, with an orange underline for the current page */
button[role="tab"] { font-size:1rem !important; font-weight:600 !important; }
button[role="tab"][aria-selected="true"] { color:var(--at-ink) !important;
    border-bottom:3px solid var(--at-orange) !important; }

/* Headline numbers */
.at-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; }
.at-grid-2 { grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr)); margin-top:14px; }
.at-kpi { background:var(--at-card); border-radius:18px; padding:20px 22px;
          box-shadow:0 1px 2px rgba(0,0,0,.04), 0 8px 24px rgba(0,0,0,.06);
          animation:at-rise .35s ease-out both; }
.at-kpi-accent { background:linear-gradient(135deg,#FF8021,#FF9A4D); }
.at-kpi-accent * { color:#1D1D1F !important; }
.at-kpi-label { font-size:.78rem; font-weight:600; letter-spacing:.03em; text-transform:uppercase;
                color:var(--at-muted); }
.at-kpi-num { font-size:2.2rem; font-weight:700; letter-spacing:-0.03em; line-height:1.1;
              margin:6px 0 2px; color:var(--at-ink); font-variant-numeric:tabular-nums; }
.at-kpi-note { font-size:.9rem; color:var(--at-muted); }
.at-kpi-text { font-size:1.35rem; letter-spacing:-0.015em; line-height:1.2; margin:10px 0 6px; }

/* Panels with bars (Overview) */
.at-panel { background:var(--at-card); border-radius:18px; padding:6px 22px 14px; color:var(--at-ink);
            box-shadow:0 1px 2px rgba(0,0,0,.04), 0 8px 24px rgba(0,0,0,.06); }
.at-plan { margin-top:14px; }
.at-plan-grid { margin-top:0; align-items:start; }
.at-plan-label { font-size:.78rem; font-weight:600; letter-spacing:.03em; text-transform:uppercase;
                 color:var(--at-muted); margin:6px 0 8px; }
.at-plan-offer { font-size:1.5rem; font-weight:700; letter-spacing:-0.015em; color:var(--at-ink); }
.at-plan-n { color:var(--at-muted); margin:2px 0 12px; }
.at-plan-effect { display:inline-block; background:rgba(255,128,33,.12); border-radius:12px;
                  padding:10px 14px; }
.at-bar { display:grid; grid-template-columns:minmax(90px,170px) 1fr auto; gap:12px; align-items:center;
          margin:10px 0; font-size:.95rem; }
.at-bar b { font-variant-numeric:tabular-nums; white-space:nowrap; }
.at-bar-n { color:var(--at-muted); font-weight:400; font-size:.85rem; margin-left:6px;
            display:inline-block; min-width:2.2em; }
.at-bar-track { height:12px; border-radius:6px; background:var(--at-line); overflow:hidden; }
.at-bar-fill { height:100%; border-radius:6px; background:var(--at-orange); }
.at-bar-fill.at-grey { background:#B5BFC7; }

/* The two types of contact */
.at-action { display:flex; gap:18px; align-items:center; background:var(--at-card);
             border-radius:18px; padding:18px 22px; color:var(--at-ink); line-height:1.45;
             box-shadow:0 1px 2px rgba(0,0,0,.04), 0 8px 24px rgba(0,0,0,.06); }
.at-action-n { font-size:2rem; font-weight:700; letter-spacing:-0.03em; color:var(--at-orange);
               min-width:80px; text-align:center; }
.at-blue { color:var(--at-blue) !important; }
.at-red { color:#C00000 !important; }
.at-action-kpi { margin-top:6px; font-size:.85rem; color:var(--at-muted); }
.at-action-control { border:1px dashed #C00000; }
.at-warn { margin-top:8px; font-size:.85rem; color:#C00000; font-weight:600; }
.at-muted { color:var(--at-muted); font-size:.9rem; margin-top:10px; }

/* Numbered steps */
.at-step { display:flex; align-items:center; gap:12px; margin:22px 0 2px; font-size:1.2rem;
           font-weight:700; letter-spacing:-0.01em; color:var(--at-ink); }
.at-step span { display:inline-flex; align-items:center; justify-content:center; width:30px;
                height:30px; border-radius:50%; background:var(--at-blue); color:#fff;
                font-size:1rem; flex:none; }


/* Risk labels and reason chips */
.at-pill { display:inline-block; padding:2px 11px; border-radius:999px; font-size:.82rem;
           font-weight:600; white-space:nowrap; }   /* never break 'Medium' in two lines */
.at-pill-high { background:var(--at-orange); color:#1D1D1F; }
.at-pill-medium { background:#FFE4D1; color:#7A370C; }
.at-pill-low { background:#DCE2F6; color:#29376F; }
.at-seg-high { background:var(--at-blue); color:#fff; white-space:nowrap; }
.at-whatif { background:rgba(255,128,33,.12); border-radius:12px; padding:10px 14px;
             margin-bottom:14px; font-size:.92rem; }
.at-whatif.at-real { background:var(--at-line); }
.at-new-bars { margin:14px 0 6px; }
.at-seg-sub { color:var(--at-muted); font-size:.85rem; margin:-4px 0 12px; }
.at-seg-std { background:var(--at-line); color:var(--at-ink); }
.at-result .at-pill { margin:8px 0; }
.at-chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
.at-chip { background:var(--at-soft); color:var(--at-ink); border-radius:999px; padding:6px 14px;
           font-size:.92rem; }

/* One customer: result card with a ring */
.at-result { display:flex; gap:24px; align-items:center; background:var(--at-card); color:var(--at-ink);
             border-radius:22px; padding:24px; box-shadow:0 1px 2px rgba(0,0,0,.04), 0 10px 30px rgba(0,0,0,.08);
             animation:at-rise .3s ease-out both; }
.at-ring { --c:var(--at-blue); flex:none; width:128px; height:128px; border-radius:50%;
           display:grid; place-items:center;
           background:conic-gradient(var(--c) calc(var(--p)*1%), var(--at-line) 0); }
.at-ring span { width:100px; height:100px; border-radius:50%; background:var(--at-card); display:grid;
                place-items:center; font-size:1.9rem; font-weight:700; letter-spacing:-0.03em; }
.at-result-high .at-ring { --c:var(--at-orange); }
.at-result-medium .at-ring { --c:#FFAD75; }
.at-headline { font-size:1.35rem; font-weight:700; letter-spacing:-0.015em; margin-top:2px; }
.at-ideas { list-style:none; padding:0; margin:8px 0 0; }
.at-ideas li { display:flex; justify-content:space-between; gap:12px; padding:12px 16px;
               background:var(--at-card); border-radius:14px; margin-bottom:8px; color:var(--at-ink);
               box-shadow:0 1px 2px rgba(0,0,0,.04); }
.at-ideas b { color:var(--at-blue); white-space:nowrap; font-variant-numeric:tabular-nums; }
h4 { margin:18px 0 6px !important; color:var(--at-ink); font-size:1.02rem !important; }

/* How it works */
.at-how { color:var(--at-ink); line-height:1.55; font-size:1.02rem; max-width:900px; }
.at-how h3 { margin-top:28px; }
.at-how-steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr)); gap:14px; }
.at-how-step { background:var(--at-card); border-radius:18px; padding:16px 18px;
               box-shadow:0 1px 3px rgba(0,0,0,.06); }
.at-how-step .at-step { margin:0 0 6px; }
.at-how-step p { margin:4px 0 0; font-size:.95rem; }
.at-how table { width:100%; border-collapse:collapse; font-size:.93rem; }
.at-how th, .at-how td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--at-line);
                         vertical-align:top; }
.at-how dl { display:grid; grid-template-columns:minmax(120px,190px) 1fr; gap:6px 16px; }
.at-how dt { font-weight:600; }
.at-how dd { margin:0; }

/* Phones: stack the customer-list bar and the result card */
@media (max-width: 640px) {
  .at-sourcebar { flex-wrap:wrap !important; }
  .at-sourcebar > :first-child { flex:1 1 100% !important; }
  .at-sourcebar > button { flex:1 1 40% !important; }
  .at-header { gap:12px; } .at-logo { height:40px; }
  .at-result { flex-direction:column; text-align:center; }
  .at-kpi-num { font-size:1.9rem; }
}

/* Press feedback, and no movement for people who prefer less motion */
button:active { transform:scale(.97); transition:transform 100ms ease-out; }
@keyframes at-rise { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
@media (prefers-reduced-motion: reduce) {
  .at-kpi { animation:none; }
  .at-result { animation:none; }
  button:active { transform:none; }
}
"""

yes_no = ["No", "Yes"]
zip_choices = [f"{z} - {city}" for z, city in rt.ZIPS["City"].items()]
capture = {k: rt.STATS["capture_validation"][str(k)] for k in (10, 20, 30)}
HIGH, THRESHOLD, METRICS = rt.HIGH_RISK, rt.THRESHOLD, rt.METRICS

S = rt.STATS
leavers = {k: S["leavers_validation"][str(k)] for k in (10, 20, 30)}
n_test = len(rt.EXAMPLE)
top_test = -(-n_test * 20 // 100)                           # 264 contacts
found_test = S["test_leavers_in_top"]["20"]                  # 238
random_test = S["test_churners"] * 0.20                      # about 75
reasons = S["churn_reasons"]
service = reasons.get("Attitude", 0) + reasons.get("Dissatisfaction", 0)
group_rows = "".join(
    f"<tr><td>{who}</td><td><b>{name}</b></td><td>{rt.ACTION_TEXT[name]}</td>"
    f"<td>{rt.ACTION_KPI[name]}</td></tr>"
    for who, name in [("High risk, high value", rt.PERSONAL), ("High risk, standard", rt.DIGITAL),
                      ("Lower risk, high value", rt.LOYALTY),
                      ("Lower risk, standard", rt.STANDARD)])

how_html = f"""
<div class="at-how">
<h3>Use it in 3 steps</h3>
<div class="at-how-steps">
<div class="at-how-step">{step(1, "Prioritise contact")}<p>In <b>Who to call</b>, say how many
customers the team can contact. We suggest starting with the top 20%.</p></div>
<div class="at-how-step">{step(2, "Allocate resources")}<p>Each customer gets an action. High-value
customers get a personal call. The others get a low-cost email or SMS. Download the file.</p></div>
<div class="at-how-step">{step(3, "Recommend retention actions")}<p>Before a contact, open
<b>Check a customer</b> to see why they may leave and what to offer.</p></div>
</div>
<p class="at-muted">The Overview shows the whole campaign on one page.</p>

<h3>Why you can trust the list</h3>
<p>Share of the customers who left that each list would have reached:</p>
{bar("Top 10% of the list", capture[10], f"{capture[10]:.0%}")}
{bar("10% at random", 0.10, "10%", grey=True)}
{bar("Top 20% of the list", capture[20], f"{capture[20]:.0%}")}
{bar("20% at random", 0.20, "20%", grey=True)}
{bar("Top 30% of the list", capture[30], f"{capture[30]:.0%}")}
{bar("30% at random", 0.30, "30%", grey=True)}
<p>We also tested it on {n_test:,} customers the model had never seen. Of the {top_test} at the top
of the list, <b>{found_test} really left</b>. A random list would have found about
{random_test:.0f}. After 20%, each extra call finds fewer leavers.</p>

<h3>Who gets what</h3>
<p>The list is sorted by risk only, because that finds the most leavers. Customer value then
decides how much to spend on each one.</p>
<table><tr><th>Group</th><th>Action</th><th>What the team does</th><th>How to measure it</th></tr>{group_rows}</table>
<p class="at-muted">High value means the top half of customers by customer value (CLTV). Values are
shown in the units of the data, as the currency is not given.</p>

<h3>Why at risk, and what to offer</h3>
<p>The app changes one thing at a time, like the contract or a service, and checks how the risk
moves. What lowers it most becomes the <b>best offer</b>. The <b>other offer</b> is for customers
who don't want a new contract. Customers in their first year on a monthly contract get an
<b>onboarding call</b>: they are about a fifth of customers but more than half of those who
leave. The app never looks at age or family.</p>

<h3>Why customers left before</h3>
{bar("Competitor", reasons.get("Competitor", 0), f"{reasons.get('Competitor', 0):.0%}")}
{bar("Service and attitude", service, f"{service:.0%}")}
{bar("Price", reasons.get("Price", 0), f"{reasons.get('Price', 0):.0%}")}
{bar("Other", reasons.get("Other", 0), f"{reasons.get('Other', 0):.0%}", grey=True)}
<p>So offers should compete with other operators, and support should solve problems faster.
Price was the reason for about 1 in 10.</p>

<h3>How to measure success</h3>
<ul>
<li>For the first campaign, tick <b>Pilot</b> in Who to call. About 1 in 10 customers on the list
are left out, at random.</li>
<li>After 2 or 3 months, fill in the column <i>Left?</i> in the file. If fewer contacted customers
left than in the control group, the campaign worked.</li>
<li>Only make the campaign bigger if what it saves is more than what it costs.</li>
</ul>

<h3>Good to know</h3>
<ul>
<li>Risk is High for the top 20% (a chance of {HIGH:.0%} or more), Medium from {THRESHOLD:.0%},
and Low below that.</li>
<li>The model learned from one quarter of data. Check it again with new data.</li>
<li>Very new customers always look risky. The model can't tell them apart yet.</li>
<li>These are patterns from past customers, not promises.</li>
</ul>

<h3>Words used in the app</h3>
<dl>
<dt>Chance of leaving</dt><dd>How likely the model thinks it is that the customer leaves.</dd>
<dt>High value / Standard</dt><dd>Top or bottom half of customers by customer value.</dd>
<dt>Value at risk</dt><dd>The customer value we could lose if we do nothing.</dd>
<dt>Expected gain</dt><dd>What the campaign keeps, after paying for it.</dd>
<dt>Control group</dt><dd>Customers we leave out on purpose, to see if the campaign works.</dd>
</dl>
</div>
"""

tech_md = f"""
| Measure | Value |
|---|---|
| Model | HistGradientBoosting, {len(rt.FEATURES)} predictors (notebook 04) |
| Trained on | {rt.STATS['n_train']:,} customers (train.csv), {rt.saved['trained_on'][:10]} |
| Average Precision - validation (5-fold) / test | {METRICS['validation_ap']:.3f} / {METRICS['test_ap']:.3f} (random = {rt.STATS['churn_rate']:.2f}) |
| ROC-AUC - test | {METRICS['test_roc_auc']:.3f} |
| Precision / Recall at threshold {THRESHOLD:.3f} - test | {METRICS['test_precision']:.2f} / {METRICS['test_recall']:.2f} |
| Brier score - validation | {METRICS['validation_brier']:.3f} |
| High-risk cut-off (80th percentile, out-of-fold) | {HIGH:.3f} |
| Median CLTV (value split) | {rt.CLTV_MEDIAN:,.0f} |
| Reasons and offers | one-at-a-time changes, shown when they move the chance by {rt.MIN_EFFECT:.0%} or more |
| Leavers found, top 10/20/30% (out-of-fold, training) | {leavers[10]} / {leavers[20]} / {leavers[30]} ({capture[10]:.1%} / {capture[20]:.1%} / {capture[30]:.1%}) |
| Precision of the list, top 10/20/30% | {S['precision_validation']['10']:.1%} / {S['precision_validation']['20']:.1%} / {S['precision_validation']['30']:.1%} |
| Test, top 20% | {found_test} of {top_test} left ({found_test / top_test:.1%} precision, {S['capture_test_20']:.1%} of {S['test_churners']} leavers); random ≈ {random_test:.0f} ({found_test / random_test:.1f}×); expected by the model ≈ {S['test_expected_top_20']:.0f} |
| Risk only vs risk × CLTV (top 20%, training) | {leavers[20]} vs {S['leavers_risk_x_value_20']} leavers (+{leavers[20] - S['leavers_risk_x_value_20']}) |
| First-year monthly customers | {S['first_year_monthly_share_customers']:.1%} of customers, {S['first_year_monthly_share_churn']:.1%} of churn |
| Pilot control group | about {rt.CONTROL_SHARE:.0%} of the selected customers, random by Customer ID |
| Currency | CLTV is in the dataset's units; currency not specified |
| Versions | {", ".join(f"{k} {v}" for k, v in rt.saved["versions"].items())} |
"""

with gr.Blocks(title="AnchorTel · Customer Retention") as demo:
    gr.HTML(logo_html())
    scored = gr.State()                       # the scored customer list, shared by all tabs

    with gr.Row(elem_classes="at-sourcebar"):
        source = gr.HTML(scale=8, min_width=280)
        upload = gr.UploadButton("Upload customer list", file_types=[".csv", ".xlsx"],
                                 size="sm", variant="secondary", scale=0, min_width=190)
        sample = gr.Button("Use sample", size="sm", variant="secondary", scale=0, min_width=110)

    with gr.Tab("Who to call"):
        gr.HTML(step(1, "How many customers can your team contact?"))
        capacity = gr.Slider(5, 50, value=20, step=5, label="Share of the customer list (%)")
        kpis = gr.HTML()
        # Right under the cards: these numbers are what the "Expected gain" card is based on.
        with gr.Accordion("Campaign assumptions - cost and success rate behind the expected gain",
                          open=False):
            with gr.Row():
                cost = gr.Number(value=50, label="Cost per contact (same units as customer value)",
                                 minimum=0)
                success = gr.Slider(5, 50, value=20, step=5,
                                    label="Share of likely leavers the campaign keeps (%)")
            scenarios = gr.Dataframe(interactive=False, show_label=False)
        # Slides 11-12: test the actions against a randomised control group before expanding.
        pilot = gr.Checkbox(False, label="Pilot: keep a random control group (not contacted) to "
                                         "measure the real effect",
                            info="Recommended for the first campaign. About 1 in 10 of the "
                                 "selected customers, in both segments, are left out.")

        gr.HTML(step(2, "What happens to each customer"))
        actions = gr.HTML()

        gr.HTML(step(3, "Your list"))
        with gr.Row(equal_height=True):
            show = gr.Radio([k for k in SHOW if k != "Control group"], value="Everyone to contact",
                            show_label=False, scale=3,
                            min_width=320)
            download = gr.DownloadButton("Download campaign file (Excel)", variant="primary", scale=1,
                                         min_width=240)
        table = gr.Dataframe(interactive=False, max_height=520, show_label=False, wrap=True,
                             show_search="search", pinned_columns=2,
                             datatype=["number", "str", "str", "html"] + ["str"] * 7 + ["html"],
                             column_widths=["80px", "115px", "130px", "105px", "120px", "250px",
                                            "200px", "120px", "180px", "150px", "95px", "115px"])

    with gr.Tab("Overview"):
        overview = gr.HTML()

    with gr.Tab("Check a customer"):
        mode = gr.Radio([EXISTING, NEW], value=EXISTING, show_label=False)
        with gr.Row():
            with gr.Column(scale=3):
                customer_id = gr.Dropdown([], value=None, filterable=True,
                                          label="Customer ID (type to search - most at risk first)")
                with gr.Group():
                    gr.Markdown("**The customer**")
                    with gr.Row():
                        zip_code = gr.Dropdown(zip_choices, value="90001 - Los Angeles",
                                               label="ZIP code (type to search)")
                        age = gr.Slider(18, 85, value=40, step=1, label="Age")
                    with gr.Row():
                        married = gr.Radio(yes_no, value="No", label="Married")
                        dependents = gr.Slider(0, 9, value=0, step=1, label="Dependents")
                        referrals = gr.Slider(0, 11, value=0, step=1, label="Friends referred")
                with gr.Group():
                    gr.Markdown("**Contract and billing**")
                    with gr.Row():
                        tenure = gr.Slider(1, 72, value=6, step=1, label="Months with AnchorTel")
                        contract = gr.Radio(choices("Contract"), value="Month-to-Month", label="Contract")
                    with gr.Row():
                        offer = gr.Dropdown(choices("Offer"), value="No Offer", label="Last offer accepted")
                        payment = gr.Dropdown(choices("Payment Method"), value="Bank Withdrawal",
                                              label="Payment method")
                    with gr.Row():
                        monthly = gr.Slider(18, 120, value=80, step=1, label="Monthly bill")
                        cltv = gr.Radio(VALUE_CHOICES, value="High value", label="Customer value",
                                        info="High value = top half of customers by lifetime value")
                        paperless = gr.Radio(yes_no, value="Yes", label="Paperless billing")
                with gr.Accordion("Internet and extra services", open=False):
                    with gr.Row():
                        internet = gr.Radio(yes_no, value="Yes", label="Internet")
                        internet_type = gr.Dropdown(
                            [c for c in choices("Internet Type") if c != "No Internet Service"],
                            value="Fiber Optic", label="Internet type")
                        unlimited = gr.Radio(yes_no, value="Yes", label="Unlimited data")
                    with gr.Row():
                        security = gr.Radio(yes_no, value="No", label="Online security")
                        backup = gr.Radio(yes_no, value="No", label="Online backup")
                        protection = gr.Radio(yes_no, value="No", label="Device protection")
                    with gr.Row():
                        support = gr.Radio(yes_no, value="No", label="Premium tech support")
                        movies = gr.Radio(yes_no, value="No", label="Streaming movies")
            with gr.Column(scale=2):
                result = gr.HTML()

    with gr.Tab("How it works"):
        gr.HTML(how_html)
        with gr.Accordion("Technical details", open=False):
            gr.Markdown(tech_md)

    # A new customer list -> score it once, then refresh the call list and the overview.
    list_inputs = [scored, capacity, cost, success, show, pilot]
    list_outputs = [kpis, actions, table, scenarios]
    excel_inputs = [scored, capacity, pilot]
    overview_inputs = [scored, capacity, pilot]
    for start in [demo.load(lambda: None, None, None), sample.click(lambda: None, None, None)]:
        start.then(load_source, None, [scored, source]) \
             .then(call_list_view, list_inputs, list_outputs) \
             .then(overview_view, overview_inputs, overview) \
             .then(excel_file, excel_inputs, download)
    upload.upload(load_source, upload, [scored, source]) \
          .then(call_list_view, list_inputs, list_outputs) \
          .then(overview_view, overview_inputs, overview) \
          .then(excel_file, excel_inputs, download)

    # Any change in the controls -> the call list updates straight away, the Excel after.
    gr.on([capacity.change, cost.change, success.change, show.change, pilot.change],
          call_list_view, list_inputs, list_outputs, trigger_mode="always_last") \
        .then(excel_file, excel_inputs, download)

    # The slider and the pilot also change the Overview (it describes the same customers).
    gr.on([capacity.change, pilot.change], overview_view, overview_inputs, overview,
          trigger_mode="always_last")
    # Pilot on/off -> the "Control group" filter appears/disappears (this also refreshes the list).
    pilot.change(show_choices, pilot, show)

    form = [zip_code, age, married, dependents, referrals, tenure, contract, offer, internet,
            internet_type, security, backup, protection, support, movies, unlimited,
            paperless, payment, monthly, cltv]
    # Pick a Customer ID -> the form fills in with that customer's data.
    scored.change(id_choices, scored, customer_id)
    original = gr.State(None)
    check = dict(fn=check_view, inputs=[mode, original] + form, outputs=result)
    customer_id.change(find_customer, [customer_id, scored], form + [original]).then(**check)
    # New customer -> hide what a new customer doesn't have yet.
    mode.change(mode_view, mode, [customer_id, tenure, contract, referrals, offer, cltv]).then(**check)
    # "input" = only when someone changes a field by hand (not when an ID fills the form).
    gr.on([c.input for c in form] + [demo.load], trigger_mode="always_last", **check)

if __name__ == "__main__":
    # ssr_mode=False: Hugging Face turns on "server-side rendering" by default, and then the
    # page style (logo size, colours) and the login text are not applied. Off = same as locally.
    settings = dict(theme=THEME, css=CSS, ssr_mode=False)

    # Some hosting services give the port in PORT; then the page must listen to everyone (0.0.0.0).
    # On your computer there is no PORT, so it stays on http://127.0.0.1:7860
    if "PORT" in os.environ:
        settings.update(server_name="0.0.0.0", server_port=int(os.environ["PORT"]))

    # Login screen: only when APP_USER and APP_PASSWORD are set (as Secrets in the
    # Space settings). They are never written in the code or on GitHub.
    # On your computer they are not set, so the app opens straight away.
    user, password = os.environ.get("APP_USER"), os.environ.get("APP_PASSWORD")
    if user and password:
        settings.update(auth=(user, password), auth_message=login_html())
    elif "PORT" in os.environ:
        print("WARNING: APP_USER / APP_PASSWORD not set - the app is open to anyone with the link.")

    demo.launch(**settings)
