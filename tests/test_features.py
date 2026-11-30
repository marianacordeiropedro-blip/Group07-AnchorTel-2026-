"""Tests for the shared feature-engineering functions."""

import unittest

import pandas as pd

from src.features import add_service_count_features
from src.features import add_engineered_customer_features
from src.features import build_model_features
from math import log1p


class TestServiceFeatures(unittest.TestCase):
    """Check the three features created for experiment D."""

    def test_service_counts_status_and_original_data(self):
        # Create three small customers with known service subscriptions.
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

        # Keep a copy to check that the function does not change its input.
        original = customers.copy(deep=True)

        # Create the three service-subscription features.
        result = add_service_count_features(customers)

        # Check the expected counts and status for all three customers.
        self.assertEqual(result["Protection_Service_Count"].tolist(), [2, 0, 1])
        self.assertEqual(result["Streaming_Service_Count"].tolist(), [2, 0, 1])
        self.assertEqual(
            result["Security_Support_Status"].tolist(),
            ["Has Security/Support", "No Internet", "Internet Without"],
        )

        # Confirm that three columns were added without changing customer order.
        self.assertEqual(result.shape[1], customers.shape[1] + 3)
        self.assertTrue(result.index.equals(customers.index))

        # Confirm that the original input table was not modified.
        pd.testing.assert_frame_equal(customers, original)


class TestEngineeredCustomerFeatures(unittest.TestCase):
    """Check the seven features created for experiment C."""

    def setUp(self):
        # Create three customers with known contract, referral and financial values.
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
        # Keep a copy to confirm that the input table is not modified.
        original = self.customers.copy(deep=True)

        # Create all seven engineered customer features.
        result = add_engineered_customer_features(self.customers)

        # Check contract-tenure interactions and referral groups.
        self.assertEqual(result["Tenure_Month_to_Month"].tolist(), [10, 0, 0])
        self.assertEqual(result["Tenure_One_Year"].tolist(), [0, 12, 0])
        self.assertEqual(result["Referral_Group"].tolist(), ["3+", "1", "0"])

        # Check logarithmic tenure and financial calculations.
        self.assertAlmostEqual(result.loc[0, "Log_Tenure"], log1p(10))
        self.assertEqual(result.loc[2, "Log_Tenure"], 0)
        self.assertAlmostEqual(result.loc[0, "Abs_Charge_Gap"], 5)
        self.assertEqual(result["Has_Refund"].tolist(), [1, 0, 0])
        self.assertAlmostEqual(result.loc[0, "Avg_Extra_Data_Per_Month"], 2)

        # Zero tenure must produce missing values instead of division errors.
        self.assertTrue(pd.isna(result.loc[2, "Abs_Charge_Gap"]))
        self.assertTrue(pd.isna(result.loc[2, "Avg_Extra_Data_Per_Month"]))

        # Seven columns are added without changing customer rows or input data.
        self.assertEqual(result.shape[1], self.customers.shape[1] + 7)
        self.assertTrue(result.index.equals(self.customers.index))
        pd.testing.assert_frame_equal(self.customers, original)

    def test_build_model_features(self):
        original = self.customers.copy(deep=True)
        result = build_model_features(self.customers)

        self.assertEqual(result["Tenure_Month_to_Month"].tolist(), [10, 0, 0])
        self.assertEqual(result["Tenure_One_Year"].tolist(), [0, 12, 0])
        self.assertEqual(result["Referral_Group"].tolist(), ["3+", "1", "0"])
        self.assertAlmostEqual(result.loc[0, "Log_Tenure"], log1p(10))
        self.assertEqual(result.shape[1], original.shape[1] + 4)
        pd.testing.assert_frame_equal(self.customers, original)

    def test_negative_tenure_is_rejected(self):
        # A negative customer duration is invalid.
        self.customers.loc[0, "Tenure in Months"] = -1

        # The transformation must stop rather than calculate misleading values.
        with self.assertRaises(ValueError):
            add_engineered_customer_features(self.customers)


if __name__ == "__main__":
    unittest.main()
