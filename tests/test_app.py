"""Automatic checks for the app (python -m unittest).

They need the model saved by notebook 04 (outputs/deployment/telco_churn_model.joblib)
and the app files created by: python app/prepare_app_files.py
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from src import config as cfg  # noqa: E402

try:
    import app as app_module  # noqa: E402
    import retention as rt  # noqa: E402
except (ImportError, FileNotFoundError) as error:  # gradio missing or files not created yet
    app_module = rt = None
    SKIP_REASON = f"app could not be loaded: {error}"
else:
    SKIP_REASON = ""


@unittest.skipIf(app_module is None, SKIP_REASON)
class TestModelAndFiles(unittest.TestCase):

    def test_model_file_has_agreed_contents(self):
        """The model file has everything listed in 'Melhorias aos notebooks 04 e 05'."""
        for key in ["model", "features", "threshold", "high_risk_cutoff", "cltv_median",
                    "metrics", "versions", "trained_on"]:
            self.assertIn(key, rt.saved)
        self.assertEqual(len(rt.FEATURES), 22)

    def test_saved_model_matches_notebooks(self):
        """The saved model gives the results reported in notebooks 04 and 05."""
        self.assertAlmostEqual(rt.THRESHOLD, 0.389, places=3)
        self.assertAlmostEqual(rt.METRICS["validation_ap"], 0.881, places=3)
        self.assertAlmostEqual(rt.METRICS["test_ap"], 0.884, places=3)
        self.assertAlmostEqual(rt.STATS["capture_validation"]["20"], 0.629, places=3)
        self.assertAlmostEqual(rt.CLTV_MEDIAN, 4531, delta=1)
        self.assertGreater(rt.HIGH_RISK, rt.THRESHOLD)

    def test_high_risk_cutoff_selects_20_percent_of_training(self):
        """About 20% of training customers are at or above the high-risk cut-off.

        (Final model on its own training data, so only roughly 20%.)"""
        train = pd.read_csv(cfg.PROCESSED_DIR / "train.csv")
        share = (rt.churn_probability(train) >= rt.HIGH_RISK).mean()
        self.assertAlmostEqual(share, 0.20, delta=0.06)

    def test_no_outcome_in_example_file(self):
        """The example file never shows the answer (who left)."""
        hidden = {cfg.TARGET, *cfg.TARGET_ENCODINGS, *cfg.POST_CHURN_COLS, "Churn Score"}
        self.assertFalse(hidden & set(rt.EXAMPLE.columns))

    def test_risk_levels_use_saved_cutoffs(self):
        """High = top 20% cut-off, Medium = model threshold (notebooks 04/05)."""
        self.assertEqual(rt.risk_level(rt.HIGH_RISK), "High")
        self.assertEqual(rt.risk_level(rt.THRESHOLD), "Medium")
        self.assertEqual(rt.risk_level(0.0), "Low")

    def test_latitude_and_population_from_zip_code(self):
        """A file without Latitude/Population still works if it has Zip Code."""
        part = rt.EXAMPLE.head(20)
        without = rt.tidy(part.drop(columns=["Latitude", "Population"]))
        pd.testing.assert_series_equal(without["Latitude"], part["Latitude"], check_dtype=False)
        pd.testing.assert_series_equal(without["Population"], part["Population"],
                                       check_dtype=False)

    def test_missing_column_gives_clear_error(self):
        """A file without a needed column gives a message, not a crash."""
        with self.assertRaises(rt.MissingColumns) as ctx:
            rt.score_customers(rt.EXAMPLE.drop(columns=["Contract"]).head(5))
        self.assertIn("Contract", str(ctx.exception))


@unittest.skipIf(app_module is None, SKIP_REASON)
class TestCampaign(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.scored = rt.score_customers(rt.EXAMPLE)

    def test_ranked_riskiest_first(self):
        self.assertTrue(self.scored["Chance of leaving"].is_monotonic_decreasing)

    def test_capacity_and_control_group(self):
        """20% capacity -> 20% selected (rounded up); the pilot's control group is a random
        ~1 in 10 of the selected customers, and stays the same when the slider moves."""
        n = -(-len(self.scored) * 20 // 100)
        plan = rt.plan_campaign(self.scored, 20)
        self.assertEqual((plan["Decision"] == "Call").sum(), n)
        with_control = rt.plan_campaign(self.scored, 20, control=True)
        held = with_control[with_control["Decision"] == "Control"]
        self.assertEqual(with_control["Decision"].isin(["Call", "Control"]).sum(), n)
        self.assertGreater(len(held), 0)
        self.assertLess(len(held), n * 0.25)
        # Same control group every time, and a bigger campaign keeps the same people aside.
        again = rt.plan_campaign(self.scored, 20, control=True)
        self.assertTrue(with_control["Decision"].equals(again["Decision"]))
        bigger = rt.plan_campaign(self.scored, 30, control=True)
        self.assertTrue(set(held["Customer ID"]) <=
                        set(bigger.loc[bigger["Decision"] == "Control", "Customer ID"]))

    def test_reasons_and_offers(self):
        """Each high-risk customer gets a reason; offers really lower the chance of leaving."""
        top = rt.explain(self.scored.head(50))
        self.assertTrue((top["Why at risk"] != "").all())
        with_offer = top[top["Best offer"] != ""]
        self.assertGreater(len(with_offer), 0)
        self.assertTrue((with_offer["Chance after offer"] < with_offer["Chance of leaving"]).all())
        # Reasons never mention age, marital status or family.
        text = " ".join(top["Why at risk"]).lower()
        for word in ["age", "married", "dependent"]:
            self.assertNotIn(word, text)
        # Marketing offers A-E are never suggested (nobody knows what they contain).
        offers = " ".join(top["Best offer"]) + " " + " ".join(top["Alternative offer"])
        self.assertNotIn("Marketing offer", offers)
        self.assertNotIn("Marketing offer", " ".join(rt.offer_effects(top).columns))
        # A contract offer always has a plan B: an extra, onboarding (new customers) or "only the contract".
        contract = top["Best offer"].str.contains("contract")
        self.assertTrue((top.loc[contract, "Alternative offer"] != "").all())
        new = contract & (top["Alternative offer"] == rt.ONBOARDING)
        self.assertTrue(rt.first_year_monthly(top.loc[new]).all())

    def test_excel_export(self):
        """One sheet per job; the comparison group has its own sheet, with no offers in it."""
        path = ROOT / "app" / "_test_export.xlsx"
        n = -(-len(self.scored) * 20 // 100)
        try:
            rt.export_excel(rt.plan_campaign(self.scored, 20), path, 20)
            sheets = pd.read_excel(path, sheet_name=None)
            self.assertEqual(list(sheets), ["Summary", "Personalised retention", "Digital outreach",
                                            "All customers"])
            self.assertEqual(len(sheets["Personalised retention"]) + len(sheets["Digital outreach"]), n)
            self.assertNotIn(rt.LEFT_COLUMN, sheets["Personalised retention"].columns)
            # The team sees a segment name; customer value only in "All customers"; no currency.
            self.assertEqual(set(sheets["Personalised retention"]["Segment"]), {"High value"})
            self.assertEqual(set(sheets["Digital outreach"]["Segment"]), {"Standard"})
            self.assertNotIn("Customer value (CLTV)", sheets["Personalised retention"].columns)
            self.assertIn("Customer value (CLTV)", sheets["All customers"].columns)
            self.assertNotIn("$", " ".join(map(str, sheets["Summary"].fillna("").values.ravel())))

            # Pilot: control group in its own sheet.

            plan = rt.plan_campaign(self.scored, 20, control=True)
            rt.export_excel(plan, path, 20)
            sheets = pd.read_excel(path, sheet_name=None)
            self.assertIn("Do NOT contact", sheets)
            aside = sheets["Do NOT contact"]
            self.assertEqual(len(aside), (plan["Decision"] == "Control").sum())
            self.assertNotIn("Best offer", aside.columns)
            # Nobody is in two sheets.
            ids = [set(sheets[k]["Customer ID"])
                   for k in ["Personalised retention", "Digital outreach", "Do NOT contact"]]
            self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))
            self.assertEqual(sum(map(len, ids)), n)
        finally:
            path.unlink(missing_ok=True)


@unittest.skipIf(app_module is None, SKIP_REASON)
class TestPage(unittest.TestCase):

    def test_call_list_view(self):
        scored, _ = app_module.load_source(None)
        _, _, table, scenarios = app_module.call_list_view(
            scored, 20, 50, 20, "Everyone to contact")
        self.assertEqual(len(table), -(-len(scored) * 20 // 100))
        self.assertTrue(scenarios["Contact"].str.contains("now").any())
        # The Overview describes the same customers as "Who to call": same number.
        overview = app_module.overview_view(scored, 20)
        self.assertIn("To contact", overview)
        self.assertIn("Campaign plan", overview)
        self.assertIn("If they don’t want a contract", overview)
        # One panel splits them into High value (personal offer) and Standard (low-cost).
        self.assertIn("To contact, by segment", overview)
        self.assertIn("Personalised retention ·", overview)
        self.assertIn("Priority segment", overview)
        # Pilot: the Overview counts the control group apart, and the page shows its card.
        self.assertIn("in the control group", app_module.overview_view(scored, 20, True))
        _, actions, _, _ = app_module.call_list_view(scored, 20, 50, 20, "Everyone to contact", True)
        self.assertIn("Control group - do not contact", actions)
        control = app_module.call_list_view(scored, 20, 50, 20, "Control group", True)[2]
        self.assertGreater(len(control), 0)
        self.assertNotIn("by contract", overview)
        self.assertIn(f">{len(table):,}<", overview)

    def test_one_customer(self):
        """The form gives a result card with the chance of leaving, reasons and offers."""
        card = app_module.one_customer(
            "90001 - Los Angeles", 40, "No", 0, 0, 3, "Month-to-Month", "No Offer", "Yes",
            "Fiber Optic", "No", "No", "No", "No", "No", "Yes", "Yes", "Bank Withdrawal",
            80, 5000)
        for text in ["Chance of leaving", "Why", "What could help"]:
            self.assertIn(text, card)

    def test_find_customer_and_new_customer(self):
        """A Customer ID fills the form; changing a field is a what-if; new customers compare contracts."""
        scored = app_module.rt.score_customers(app_module.rt.read_file(None)[0].head(50))
        cid = scored["Customer ID"].iloc[0]
        *form, original = app_module.find_customer(cid, scored)
        self.assertEqual(len(form), len(app_module.FORM_COLUMNS))
        self.assertIn(form[-1], app_module.VALUE_CHOICES)   # value as a group, not dollars
        self.assertIn("Personalised retention", app_module.one_customer(*form[:-1], "High value"))
        self.assertIn("Low-cost digital outreach", app_module.one_customer(*form[:-1], "Standard"))
        self.assertIn("Real data for customer", app_module.check_view(app_module.EXISTING, original, *form))
        form[6] = "Two Year" if form[6] != "Two Year" else "Month-to-Month"
        self.assertIn("changed contract", app_module.check_view(app_module.EXISTING, original, *form))
        new = app_module.check_view(app_module.NEW, None, *form)
        for text in ["after 6 months", "at-ring", "Offer a", "Month-to-month", "2-year contract"]:
            self.assertIn(text, new)


if __name__ == "__main__":
    unittest.main()
