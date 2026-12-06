"""Tests for the shared preprocessing function in src/build_preprocessor.py."""

import unittest

import numpy as np
import pandas as pd

from src.build_preprocessor import build_preprocessor


def tiny_customers() -> pd.DataFrame:
    """Six customers with two numerical and one categorical column."""
    return pd.DataFrame({
        "Age": [25, 40, np.nan, 60, 35, 50],
        "Monthly Charge": [20.0, 80.0, 50.0, 95.0, 30.0, 70.0],
        "Contract": ["Month-to-Month", "One Year", "Two Year",
                     "Month-to-Month", np.nan, "One Year"],
    })


class TestBuildPreprocessor(unittest.TestCase):

    def setUp(self):
        self.X = tiny_customers()

    def test_fills_missing_and_encodes(self):
        """Missing values are filled and Contract becomes three 0/1 columns."""
        out = build_preprocessor(self.X).fit_transform(self.X)
        out = out.toarray() if hasattr(out, "toarray") else out
        # 2 numerical + 3 contract categories, and no missing values left.
        self.assertEqual(out.shape, (6, 5))
        self.assertFalse(np.isnan(out).any())

    def test_unknown_category_is_ignored(self):
        """A contract type not seen in training does not raise an error."""
        pre = build_preprocessor(self.X).fit(self.X)
        new = self.X.head(1).assign(Contract="Three Year")
        pre.transform(new)  # must not raise


if __name__ == "__main__":
    unittest.main()