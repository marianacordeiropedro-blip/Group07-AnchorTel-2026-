"""Tests for the shared feature-engineering functions in src/features.py."""

import unittest
from math import log1p

import pandas as pd

from src.features import (
    add_engineered_customer_features,
    add_service_count_features,
    build_model_features,
)


class TestServiceFeatures(unittest.TestCase):
    """Checks on the three features created for experiment D."""

    def test_service_counts_status_and_original_data(self):
        """Counts and status are right, and the input table is not changed."""
        customers = pd.DataFrame(
            {
                "Online Security": ["Yes", "No", "No"],
                "Online Backup": ["No", "No", "Yes"],
                "Device Protection Plan": ["Yes", "No", "No"],
                "Premium Tech Support": ["No", "No", "No"],
                "Streaming TV": ["Yes", "No", "No"],
                "Streaming Movies": ["No", "No", "Yes"],
                "Streaming Music": ["Yes", "No", "No"],
                "Internet Service": ["Yes", "No", "Yes"],
            }
        )
        original = customers.copy(deep=True)

        result = add_service_count_features(customers)

        self.assertEqual(result["Protection_Service_Count"].tolist(), [2, 0, 1])
        self.assertEqual(result["Streaming_Service_Count"].tolist(), [2, 0, 1])
        self.assertEqual(
            result["Security_Support_Status"].tolist(),
            ["Has Security/Support", "No Internet", "Internet Without"],
        )
        self.assertEqual(result.shape[1], customers.shape[1] + 3)
        self.assertTrue(result.index.equals(customers.index))
        pd.testing.assert_frame_equal(customers, original)


class TestEngineeredCustomerFeatures(unittest.TestCase):
    """Checks on the seven features of experiment C and the four of feature set F."""

    def setUp(self):
        # Customer 0: month-to-month with 4 referrals; customer 2: new (0 months).
        self.customers = pd.DataFrame(
            {
                "Tenure in Months": [10, 12, 0],
                "Contract": ["Month-to-Month", "One Year", "Two Year"],
                "Number of Referrals": [4, 1, 0],
                "Total Charges": [100, 120, 0],
                "Monthly Charge": [15, 12, 20],
                "Total Refunds": [2, 0, 0],
                "Total Extra Data Charges": [20, 0, 0],
            }
        )

    def test_expected_features_and_original_data(self):
        """The seven features have the expected values; 0 months of tenure gives NaN, not an error."""
        original = self.customers.copy(deep=True)

        result = add_engineered_customer_features(self.customers)

        self.assertEqual(result["Tenure_Month_to_Month"].tolist(), [10, 0, 0])
        self.assertEqual(result["Tenure_One_Year"].tolist(), [0, 12, 0])
        self.assertEqual(result["Referral_Group"].tolist(), ["3+", "1", "0"])
        self.assertAlmostEqual(result.loc[0, "Log_Tenure"], log1p(10))
        self.assertEqual(result.loc[2, "Log_Tenure"], 0)
        self.assertAlmostEqual(result.loc[0, "Abs_Charge_Gap"], 5)
        self.assertEqual(result["Has_Refund"].tolist(), [1, 0, 0])
        self.assertAlmostEqual(result.loc[0, "Avg_Extra_Data_Per_Month"], 2)

        self.assertTrue(pd.isna(result.loc[2, "Abs_Charge_Gap"]))
        self.assertTrue(pd.isna(result.loc[2, "Avg_Extra_Data_Per_Month"]))

        self.assertEqual(result.shape[1], self.customers.shape[1] + 7)
        self.assertTrue(result.index.equals(self.customers.index))
        pd.testing.assert_frame_equal(self.customers, original)

    def test_build_model_features(self):
        """Feature set F adds exactly four columns and leaves the input unchanged."""
        original = self.customers.copy(deep=True)
        result = build_model_features(self.customers)

        self.assertEqual(result["Tenure_Month_to_Month"].tolist(), [10, 0, 0])
        self.assertEqual(result["Tenure_One_Year"].tolist(), [0, 12, 0])
        self.assertEqual(result["Referral_Group"].tolist(), ["3+", "1", "0"])
        self.assertAlmostEqual(result.loc[0, "Log_Tenure"], log1p(10))
        self.assertEqual(result.shape[1], original.shape[1] + 4)
        pd.testing.assert_frame_equal(self.customers, original)

    def test_negative_tenure_is_rejected(self):
        """Negative tenure stops the function with a ValueError."""
        self.customers.loc[0, "Tenure in Months"] = -1
        with self.assertRaises(ValueError):
            add_engineered_customer_features(self.customers)


if __name__ == "__main__":
    unittest.main()
