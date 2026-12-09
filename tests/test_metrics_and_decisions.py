import numpy as np

from credit_copilot.modeling.metrics import best_threshold, fairness_table, ks_statistic, portfolio_profit
from credit_copilot.decision.policy import decide, risk_band


def test_ks_is_one_for_perfect_separation():
    assert ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_ks_is_zero_when_scores_say_nothing():
    assert ks_statistic([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) <= 0.5


def test_profit_counts_only_approved_loans():
    y = np.array([0, 1, 0])
    p = np.array([0.05, 0.08, 0.50])  # third one is rejected at 0.1
    credit = np.array([100.0, 100.0, 100.0])
    # good loan earns 12, bad loan loses 60, rejected loan does nothing
    assert portfolio_profit(y, p, credit, 0.10, margin=0.12, lgd=0.60) == 12 - 60


def test_best_threshold_rejects_obvious_defaulters():
    y = np.array([0] * 90 + [1] * 10)
    p = np.array([0.03] * 90 + [0.30] * 10)
    t, curve = best_threshold(y, p, np.ones(100), margin=0.12, lgd=0.60)
    assert 0.03 < t <= 0.30
    assert abs(curve["profit"].max() - 90 * 0.12) < 1e-9


def test_fairness_table_rates():
    table = fairness_table(y=[0, 0, 1, 0, 1, 1], p=[0.1, 0.5, 0.6, 0.1, 0.1, 0.7],
                           groups=["a", "a", "a", "b", "b", "b"], threshold=0.4)
    a = table.set_index("group").loc["a"]
    assert a["wrongly_rejected"] == 0.5  # one of two good payers rejected
    assert a["defaults_caught"] == 1.0


def test_decision_bands():
    assert decide(0.05, threshold=0.10) == "approve"
    assert decide(0.12, threshold=0.10) == "manual_review"
    assert decide(0.30, threshold=0.10) == "reject"
    assert risk_band(0.01) == "A"
    assert risk_band(0.5) == "E"
