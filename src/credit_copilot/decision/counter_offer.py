"""If we would not approve the loan asked for, find the biggest smaller loan we would approve.

Same tenure, so the EMI shrinks with the amount. The goods price stays the same: the
applicant pays the difference as a bigger down payment. Every candidate is scored by the
real model, so the offer is only made if the model itself says yes.
"""
import numpy as np
import pandas as pd

from credit_copilot.config import COUNTER_OFFER_MIN_SHARE, COUNTER_OFFER_STEP
from credit_copilot.features.loan_terms import add_loan_terms


def loan_candidates(row: pd.Series) -> pd.DataFrame:
    shares = np.round(np.arange(1 - COUNTER_OFFER_STEP, COUNTER_OFFER_MIN_SHARE - 1e-9, -COUNTER_OFFER_STEP), 2)
    candidates = pd.DataFrame([row] * len(shares)).reset_index(drop=True)
    candidates["AMT_CREDIT"] = row["AMT_CREDIT"] * shares
    candidates["AMT_ANNUITY"] = row["AMT_ANNUITY"] * shares
    candidates = add_loan_terms(candidates)
    candidates["_share"] = shares
    return candidates


def find_counter_offer(row: pd.Series, predict_proba, threshold: float) -> dict | None:
    """predict_proba: function DataFrame -> calibrated default probabilities."""
    if pd.isna(row.get("AMT_CREDIT")) or pd.isna(row.get("AMT_ANNUITY")):
        return None

    candidates = loan_candidates(row)
    probs = predict_proba(candidates.drop(columns="_share"))
    approved = np.where(probs < threshold)[0]
    if len(approved) == 0:
        return None

    best = approved[0]  # shares go from biggest to smallest, so the first approved one is the biggest loan
    offer = candidates.iloc[best]
    goods = row.get("AMT_GOODS_PRICE")
    return {
        "loan_amount": round(float(offer["AMT_CREDIT"])),
        "monthly_payment": round(float(offer["AMT_ANNUITY"])),
        "share_of_requested": float(offer["_share"]),
        "extra_down_payment": None if pd.isna(goods) else round(float(row["AMT_CREDIT"] - offer["AMT_CREDIT"])),
        "default_probability": round(float(probs[best]), 4),
    }
