import numpy as np
import pandas as pd

from credit_copilot.decision.counter_offer import find_counter_offer, loan_candidates


def applicant(**overrides):
    row = {"AMT_CREDIT": 1_000_000.0, "AMT_ANNUITY": 50_000.0, "AMT_GOODS_PRICE": 900_000.0,
           "AMT_INCOME_TOTAL": 200_000.0}
    row.update(overrides)
    return pd.Series(row)


def risk_from_loan_size(df):
    """Fake model: risk goes up with loan-to-income, so smaller loans are safer."""
    return (df["CREDIT_TO_INCOME"] * 0.04).to_numpy()  # 5x income -> 0.20


def test_candidates_shrink_amount_and_emi_together():
    c = loan_candidates(applicant())
    assert c["_share"].iloc[0] == 0.95
    assert c["_share"].min() >= 0.30
    assert np.allclose(c["AMT_ANNUITY"] / c["AMT_CREDIT"], 0.05)  # same tenure
    assert np.allclose(c["CREDIT_TO_INCOME"], c["AMT_CREDIT"] / 200_000)


def test_offer_is_the_biggest_loan_under_threshold():
    offer = find_counter_offer(applicant(), risk_from_loan_size, threshold=0.10)
    # 0.10 / 0.04 = 2.5x income = 500k, and 0.50 is not < threshold, so 45% is the biggest approved
    assert offer["share_of_requested"] == 0.45
    assert offer["loan_amount"] == 450_000
    assert offer["monthly_payment"] == 22_500
    assert offer["extra_down_payment"] == 550_000
    assert offer["default_probability"] < 0.10


def test_no_offer_when_even_the_smallest_loan_is_too_risky():
    assert find_counter_offer(applicant(), lambda df: np.full(len(df), 0.9), threshold=0.10) is None


def test_no_offer_without_loan_amounts():
    assert find_counter_offer(applicant(AMT_ANNUITY=np.nan), risk_from_loan_size, 0.10) is None
