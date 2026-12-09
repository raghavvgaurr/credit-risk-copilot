import numpy as np
import pandas as pd

from credit_copilot.features.behaviour import installment_features, previous_features
from credit_copilot.features.bureau import bureau_features
from credit_copilot.features.tables import safe_div


def test_safe_div_gives_nan_not_inf():
    out = safe_div(pd.Series([10.0, 5.0]), pd.Series([2.0, 0.0]))
    assert out[0] == 5.0
    assert np.isnan(out[1])


def test_bureau_late_share_ignores_closed_and_unknown_months():
    bureau = pd.DataFrame({
        "SK_ID_CURR": [1, 1], "SK_ID_BUREAU": [10, 11], "CREDIT_ACTIVE": ["Active", "Closed"],
        "DAYS_CREDIT": [-100, -2000], "DAYS_CREDIT_ENDDATE": [200, -1500], "CREDIT_DAY_OVERDUE": [0, 5],
        "AMT_CREDIT_SUM": [1000.0, 500.0], "AMT_CREDIT_SUM_DEBT": [400.0, 0.0],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0], "AMT_CREDIT_MAX_OVERDUE": [np.nan, 50.0], "CNT_CREDIT_PROLONG": [0, 0],
    })
    balance = pd.DataFrame({
        "SK_ID_BUREAU": [10, 10, 10, 10, 11],
        "MONTHS_BALANCE": [-3, -2, -1, 0, -40],
        "STATUS": ["0", "1", "C", "X", "3"],
    })
    out = bureau_features(bureau, balance).loc[1]
    assert out["BUREAU_SK_ID_BUREAU_COUNT"] == 2
    assert out["BUREAU_IS_ACTIVE_SUM"] == 1
    assert out["BUREAU_IS_RECENT_SUM"] == 1
    assert out["BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"] == 400
    assert out["BUREAU_HAS_OVERDUE_SUM"] == 1
    # loan 10: 1 late month out of 4 rows (C and X are not late), loan 11: late its only month
    assert out["BUREAU_BB_LATE_SHARE_MEAN"] == (0.25 + 1.0) / 2
    assert out["BUREAU_BB_LATE_SHARE_MAX"] == 1.0


def test_installments_late_and_underpaid():
    inst = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1], "SK_ID_PREV": [5, 5, 6],
        "DAYS_INSTALMENT": [-100, -70, -40], "DAYS_ENTRY_PAYMENT": [-105, -60, -40],
        "AMT_INSTALMENT": [100.0, 100.0, 100.0], "AMT_PAYMENT": [100.0, 50.0, 100.0],
    })
    out = installment_features(inst).loc[1]
    assert out["INST_SK_ID_PREV_NUNIQUE"] == 2
    assert out["INST_DAYS_LATE_MAX"] == 10
    assert abs(out["INST_IS_LATE_MEAN"] - 1 / 3) < 1e-6
    assert abs(out["INST_UNDERPAID_MEAN"] - 1 / 3) < 1e-6


def test_previous_refusals_last_year():
    prev = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1], "SK_ID_PREV": [1, 2, 3],
        "NAME_CONTRACT_STATUS": ["Refused", "Refused", "Approved"],
        "AMT_APPLICATION": [100.0, 100.0, 100.0], "AMT_CREDIT": [0.0, 100.0, 100.0],
        "AMT_ANNUITY": [10.0, 10.0, 10.0], "CNT_PAYMENT": [12.0, 12.0, 12.0],
        "DAYS_DECISION": [-30, -900, -10],
    })
    out = previous_features(prev).loc[1]
    assert out["PREV_IS_REFUSED_SUM"] == 2
    assert out["PREV_REFUSED_LAST_YEAR"] == 1
