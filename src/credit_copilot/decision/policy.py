"""Business rules on top of the probability. No ML in here on purpose: a risk team should be
able to read this file and change it without touching the model."""
from credit_copilot.config import REVIEW_BAND, RISK_BANDS


def risk_band(p: float) -> str:
    for band, upper in RISK_BANDS:
        if p < upper:
            return band
    return RISK_BANDS[-1][0]


def decide(p: float, threshold: float) -> str:
    if p < threshold:
        return "approve"
    if p < threshold * REVIEW_BAND:
        return "manual_review"
    return "reject"
