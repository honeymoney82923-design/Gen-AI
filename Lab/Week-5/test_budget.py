import unittest
from budget import FeatureBudget


class TestFeatureBudget(unittest.TestCase):

    def setUp(self):
        self.budget = FeatureBudget(
            input_price_per_million=0.30,
            output_price_per_million=1.20,
            requests_per_day=2000,
            avg_input_tokens=1200,
            avg_output_tokens=300,
            peak_requests_per_minute=30,
            rpm_limit=60,
            tpm_limit=100000,
            monthly_budget_usd=50,
            daily_budget_usd=2,
            safety_margin_percent=20
        )

    def test_cost_estimate(self):
        self.assertAlmostEqual(self.budget.daily_cost(), 1.44)
        self.assertAlmostEqual(self.budget.monthly_cost(), 43.20)

    def test_capacity_passes(self):
        self.assertTrue(self.budget.rpm_within_limit())
        self.assertTrue(self.budget.tpm_within_limit())

    def test_rpm_limit_fails(self):
        self.budget.peak_requests_per_minute = 100
        self.assertFalse(self.budget.rpm_within_limit())

    def test_monthly_budget_fails(self):
        self.budget.monthly_budget_usd = 10
        self.assertFalse(self.budget.within_budget())


if __name__ == "__main__":
    unittest.main()