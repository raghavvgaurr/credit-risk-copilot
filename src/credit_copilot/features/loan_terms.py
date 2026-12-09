"""Features that depend on the loan being asked for (amount, EMI, goods price).

Kept in one place because three things need them:
- the feature pipeline, once per applicant
- the counter-offer search, which changes the loan amount and has to recompute these
- the API, where a new applicant sends raw amounts, not ratios
"""
import numpy as np
import pandas as pd

from credit_copilot.features.tables import safe_div


def column(df: pd.DataFrame, name: str) -> pd.Series:
    """df[name], or NaN if the caller did not send it (the API may get only a few fields)."""
    return df[name] if name in df else pd.Series(np.nan, index=df.index)


def add_loan_terms(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    credit, annuity, income = column(df, "AMT_CREDIT"), column(df, "AMT_ANNUITY"), column(df, "AMT_INCOME_TOTAL")

    df["CREDIT_TO_INCOME"] = safe_div(credit, income)
    df["ANNUITY_TO_INCOME"] = safe_div(annuity, income)
    df["CREDIT_TERM"] = safe_div(annuity, credit)  # roughly 1 / number of months
    df["GOODS_TO_CREDIT"] = safe_div(column(df, "AMT_GOODS_PRICE"), credit)

    # Needs the bureau table, so it only exists after the merge in build.py.
    if "BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM" in df or "HAS_BUREAU_HISTORY" in df:
        other_debt = column(df, "BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM").fillna(0)
        df["TOTAL_DEBT_TO_INCOME"] = safe_div(other_debt + credit, income)
    return df
