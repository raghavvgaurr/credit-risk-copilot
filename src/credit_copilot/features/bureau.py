"""Loans with other lenders (credit bureau) and their month-by-month status."""
import pandas as pd

from credit_copilot.config import ID_COL
from credit_copilot.features.tables import flatten, safe_div


def bureau_features(bureau: pd.DataFrame, bureau_balance: pd.DataFrame) -> pd.DataFrame:
    # bureau_balance STATUS: 0 = on time, 1..5 = how many months late (bucketed), C = closed, X = unknown.
    bb = bureau_balance.copy()
    status = pd.to_numeric(bb["STATUS"], errors="coerce")  # C and X -> NaN -> counted as not late
    bb["LATE"] = (status > 0).astype("float32")
    bb["VERY_LATE"] = (status >= 2).astype("float32")
    per_loan = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_LATE_SHARE=("LATE", "mean"),
        BB_VERY_LATE_SHARE=("VERY_LATE", "mean"),
    )

    b = bureau.merge(per_loan, left_on="SK_ID_BUREAU", right_index=True, how="left")
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype("float32")
    b["IS_RECENT"] = (b["DAYS_CREDIT"] > -730).astype("float32")  # opened in the last 2 years
    b["DEBT_TO_CREDIT"] = safe_div(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM"])
    b["HAS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype("float32")

    agg = b.groupby(ID_COL).agg({
        "SK_ID_BUREAU": ["count"],
        "IS_ACTIVE": ["sum", "mean"],
        "IS_RECENT": ["sum"],
        "DAYS_CREDIT": ["min", "max", "mean"],
        "DAYS_CREDIT_ENDDATE": ["max"],
        "AMT_CREDIT_SUM": ["sum", "max"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "max"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum"],
        "AMT_CREDIT_MAX_OVERDUE": ["max"],
        "DEBT_TO_CREDIT": ["mean", "max"],
        "HAS_OVERDUE": ["sum"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "BB_LATE_SHARE": ["mean", "max"],
        "BB_VERY_LATE_SHARE": ["max"],
    })
    agg = flatten(agg, "BUREAU")

    # Same numbers but only for loans that are still open.
    active = b[b["CREDIT_ACTIVE"] == "Active"].groupby(ID_COL).agg({
        "AMT_CREDIT_SUM_DEBT": ["sum"],
        "DEBT_TO_CREDIT": ["mean"],
    })
    active = flatten(active, "BUREAU_ACTIVE")
    return agg.join(active, how="left")
