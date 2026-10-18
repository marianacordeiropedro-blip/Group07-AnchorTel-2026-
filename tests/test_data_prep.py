"""Tests for src/config.py and src/data_prep.py. Run them from the project folder with:

    python -m unittest

The first two classes use tiny tables made by hand, so they always run.
The last class reads the files saved by notebook 01 and is skipped if they
do not exist yet (run notebook 01 first).
"""
import unittest

import pandas as pd

from src import config as cfg
from src import data_prep as dp


def tiny_customers() -> pd.DataFrame:
    """Two customers with every column that feature_columns() has to handle."""
    cols = (cfg.NON_FEATURE_COLS + cfg.BASELINE_EXCLUDE + cfg.HIGH_CARDINALITY_COLS
            + cfg.CUMULATIVE_COLS + cfg.GEO_COLS + ["Age", "Contract"])
    return pd.DataFrame({c: [1, 2] for c in cols})


# --features
class TestFeatureColumns(unittest.TestCase):
    """Checks on dp.feature_columns and dp.check_no_forbidden."""

    def setUp(self):
        self.df = tiny_customers()

    def test_no_forbidden_columns(self):
        """No label, score, value or id column is returned, with or without the baseline."""
        for baseline in (True, False):
            feats = dp.feature_columns(self.df, baseline=baseline)
            self.assertFalse(set(feats) & set(cfg.NON_FEATURE_COLS))

    def test_baseline_drops_total_revenue_and_city_zip(self):
        """baseline=True drops Total Revenue, City and Zip Code; baseline=False keeps them."""
        out_of_baseline = set(cfg.BASELINE_EXCLUDE + cfg.HIGH_CARDINALITY_COLS)
        self.assertFalse(set(dp.feature_columns(self.df)) & out_of_baseline)
        self.assertTrue(out_of_baseline <= set(dp.feature_columns(self.df, baseline=False)))

    def test_ablation_columns_stay_in_baseline(self):
        """Cumulative and geography columns are in the baseline: they are tested by ablation later."""
        feats = dp.feature_columns(self.df)
        self.assertTrue(set(cfg.CUMULATIVE_COLS + cfg.GEO_COLS) <= set(feats))

    def test_check_no_forbidden_passes_on_features(self):
        """No error when X only has allowed columns."""
        dp.check_no_forbidden(self.df[dp.feature_columns(self.df)])

    def test_check_no_forbidden_fails_on_forbidden(self):
        """An error when one forbidden column is in X."""
        for col in ["CLTV", "Churn Score", "Satisfaction Score", cfg.TARGET, cfg.CUSTOMER_KEY]:
            with self.subTest(col=col), self.assertRaises(AssertionError):
                dp.check_no_forbidden(self.df[["Age", col]])


# --cleaning
class TestClean(unittest.TestCase):
    """Checks on dp.clean."""

    def setUp(self):
        self.df = pd.DataFrame({
            "Count": [1, 1], "Quarter": ["Q3", "Q3"],
            "Country": ["United States"] * 2, "State": ["California"] * 2,
            "Lat Long": ["a", "b"], "ID": [1, 2],
            "Under 30": ["Yes", "No"], "Senior Citizen": ["No", "No"],
            "Dependents": ["No", "Yes"], "Referred a Friend": ["No", "Yes"],
            "Offer": ["None", "Offer A"], "Internet Type": ["None", "DSL"],
            "Age": [25, 40],
        })

    def test_drops_constant_redundant_and_derived(self):
        """Constant, redundant and derived columns are gone; the others stay."""
        out = dp.clean(self.df)
        dropped = cfg.CONSTANT_COLS + cfg.REDUNDANT_COLS + cfg.DERIVED_COLS
        self.assertFalse(set(out.columns) & set(dropped))
        self.assertEqual(sorted(out.columns), ["Age", "Internet Type", "Offer"])

    def test_recodes_literal_none(self):
        """The literal 'None' becomes a named category, not a missing value."""
        out = dp.clean(self.df)
        self.assertEqual(out["Offer"].tolist(), ["No Offer", "Offer A"])
        self.assertEqual(out["Internet Type"].tolist(), ["No Internet Service", "DSL"])

    def test_fails_if_a_constant_column_varies(self):
        """clean() refuses to drop a 'constant' column that has two values."""
        self.df.loc[1, "State"] = "Nevada"
        with self.assertRaises(AssertionError):
            dp.clean(self.df)


# --processed files
FILES_EXIST = all((cfg.PROCESSED_DIR / f"{n}.csv").exists() for n in ["train", "test", "joined"])


@unittest.skipUnless(FILES_EXIST, "run notebooks/01_data_integration.ipynb first")
class TestProcessedFiles(unittest.TestCase):
    """Checks on train.csv, test.csv and joined.csv saved by notebook 01."""

    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.joined = dp.load_processed()

    def test_row_counts(self):
        """6,589 Churned + Stayed split 80/20, and 454 Joined: 7,043 in total."""
        self.assertEqual(len(self.train) + len(self.test), 6589)
        self.assertEqual(len(self.joined), 454)
        self.assertEqual(len(self.train) + len(self.test) + len(self.joined), cfg.EXPECTED_CUSTOMERS)

    def test_customers_disjoint(self):
        """No customer appears in two files, and no customer is repeated."""
        ids = [set(d[cfg.CUSTOMER_KEY]) for d in (self.train, self.test, self.joined)]
        self.assertTrue(ids[0].isdisjoint(ids[1]))
        self.assertTrue(ids[0].isdisjoint(ids[2]))
        self.assertTrue(ids[1].isdisjoint(ids[2]))
        for d in (self.train, self.test, self.joined):
            self.assertFalse(d[cfg.CUSTOMER_KEY].duplicated().any())

    def test_target_is_binary(self):
        """Churn holds whole numbers 0/1 and matches Customer Status."""
        for d in (self.train, self.test):
            self.assertTrue(pd.api.types.is_integer_dtype(d[cfg.TARGET]))
            self.assertEqual(set(d[cfg.TARGET]), {0, 1})
            self.assertTrue((d[cfg.TARGET] == (d[cfg.STATUS_COL] == "Churned")).all())

    def test_joined_only_has_joined(self):
        """joined.csv only has Joined customers and no target column."""
        self.assertEqual(set(self.joined[cfg.STATUS_COL]), {"Joined"})
        self.assertNotIn(cfg.TARGET, self.joined.columns)

    def test_churn_rate_stratified(self):
        """Train and test have the same churn rate (about 28.4%)."""
        self.assertAlmostEqual(self.train[cfg.TARGET].mean(), self.test[cfg.TARGET].mean(), delta=0.005)
        self.assertAlmostEqual(self.train[cfg.TARGET].mean(), 0.284, delta=0.005)

    def test_none_recoded(self):
        """Offer and Internet Type have no literal 'None' and no missing values."""
        for d in (self.train, self.test, self.joined):
            for col in cfg.NONE_AS_CATEGORY:
                self.assertFalse((d[col] == "None").any())
                self.assertFalse(d[col].isna().any())

    def test_dropped_columns_absent(self):
        """Constant, redundant and derived columns are not in the saved files."""
        dropped = set(cfg.CONSTANT_COLS + cfg.REDUNDANT_COLS + cfg.DERIVED_COLS)
        for d in (self.train, self.test, self.joined):
            self.assertFalse(set(d.columns) & dropped)

    def test_features_exist_in_every_file(self):
        """The baseline features exist in train, test and joined (needed to score Joined)."""
        feats = dp.feature_columns(self.train)
        for d in (self.test, self.joined):
            self.assertTrue(set(feats) <= set(d.columns))
            dp.check_no_forbidden(d[feats])


if __name__ == "__main__":
    unittest.main()
