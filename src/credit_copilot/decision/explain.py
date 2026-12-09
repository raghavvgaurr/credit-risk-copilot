"""Turn model contributions into reasons a loan officer (or an LLM) can read.

LightGBM gives per-feature contributions directly with pred_contrib=True (same idea as SHAP,
TreeSHAP under the hood), so no extra library is needed at serving time.
"""
import numpy as np
import pandas as pd

# Plain names for the features that show up most. Anything not here falls back to the column name.
READABLE = {
    "EXT_SOURCE_MEAN": "average external credit score",
    "EXT_SOURCE_MIN": "lowest external credit score",
    "EXT_SOURCE_1": "external credit score 1",
    "EXT_SOURCE_2": "external credit score 2",
    "EXT_SOURCE_3": "external credit score 3",
    "EXT_SOURCE_STD": "disagreement between external scores",
    "EXT_SOURCE_MISSING": "number of missing external scores",
    "CREDIT_TERM": "monthly payment as a share of the loan (shorter loans have bigger shares)",
    "CREDIT_TO_INCOME": "loan size compared to income",
    "ANNUITY_TO_INCOME": "monthly payment compared to income",
    "GOODS_TO_CREDIT": "goods price compared to loan amount",
    "TOTAL_DEBT_TO_INCOME": "total debt compared to income",
    "AGE_YEARS": "age in years",
    "YEARS_EMPLOYED": "years in current job",
    "EMPLOYED_TO_AGE": "share of life spent in current job",
    "ID_CHANGED_DAYS_AGO": "days since the ID document was changed",
    "PHONE_CHANGED_DAYS_AGO": "days since the phone number was changed",
    "REGISTRATION_CHANGED_DAYS_AGO": "days since the registration was changed",
    "BUREAU_AMT_CREDIT_SUM_MAX": "largest loan taken with another lender",
    "BUREAU_DAYS_CREDIT_MEAN": "average age of loans with other lenders (days, negative)",
    "INST_DAYS_LATE_MEAN": "average days late on past instalments",
    "INST_DAYS_LATE_MAX": "worst delay on a past instalment",
    "INST_IS_LATE_MEAN": "share of past instalments paid late",
    "INST_LAST_YEAR_IS_LATE_MEAN": "share of instalments paid late in the last year",
    "INST_PAID_SHARE_MIN": "smallest share of an instalment actually paid",
    "INST_UNDERPAID_MEAN": "share of instalments underpaid",
    "PREV_IS_REFUSED_MEAN": "share of past applications refused",
    "PREV_REFUSED_LAST_YEAR": "applications refused in the last year",
    "PREV_SK_ID_PREV_COUNT": "number of past applications",
    "BUREAU_DAYS_CREDIT_MAX": "how recently a loan was taken elsewhere",
    "BUREAU_IS_ACTIVE_SUM": "number of open loans with other lenders",
    "BUREAU_ACTIVE_DEBT_TO_CREDIT_MEAN": "how much of other open loans is still unpaid",
    "BUREAU_BB_LATE_SHARE_MAX": "late months on a loan with another lender",
    "BUREAU_AMT_CREDIT_MAX_OVERDUE_MAX": "largest overdue amount with other lenders",
    "POS_SK_DPD_MAX": "worst days past due on cash/POS loans",
    "CARD_UTILISATION_MEAN": "credit card usage vs limit",
    "CARD_UTILISATION_LAST_6M": "credit card usage vs limit, last 6 months",
    "CARD_UTILISATION_MAX": "highest credit card usage vs limit",
    "CARD_AMT_BALANCE_MEAN": "average credit card balance",
    "CARD_AMT_BALANCE_MAX": "highest credit card balance",
    "CARD_AMT_DRAWINGS_CURRENT_MEAN": "average monthly credit card spending",
    "CARD_PAID_TO_MIN_MEAN": "credit card payments compared to the minimum due",
    "CARD_SK_DPD_MAX": "worst days past due on a credit card",
    "POS_CNT_INSTALMENT_FUTURE_MEAN": "instalments still left on current loans",
    "POS_SK_DPD_MEAN": "average days past due on cash/POS loans",
    "AMT_CREDIT": "loan amount",
    "AMT_ANNUITY": "monthly payment",
    "AMT_GOODS_PRICE": "price of the goods",
    "NAME_EDUCATION_TYPE": "education",
    "NAME_INCOME_TYPE": "income type",
    "OCCUPATION_TYPE": "occupation",
    "ORGANIZATION_TYPE": "employer type",
    "REGION_RATING_CLIENT_W_CITY": "region rating",
    "FLAG_OWN_CAR": "owns a car",
    "DOCUMENTS_GIVEN": "documents provided",
    # These came up most often without a label when scoring 1,500 holdout applicants.
    "INST_AMT_PAYMENT_SUM": "total amount repaid on past loans",
    "INST_PAID_SHARE_MEAN": "average share of each instalment actually paid",
    "INST_IS_LATE_SUM": "number of instalments paid late",
    "INST_LAST_YEAR_DAYS_LATE_MAX": "worst delay on an instalment in the last year (days)",
    "BUREAU_DEBT_TO_CREDIT_MAX": "highest unpaid share of a loan with another lender",
    "BUREAU_DEBT_TO_CREDIT_MEAN": "average unpaid share of loans with other lenders",
    "BUREAU_DAYS_CREDIT_ENDDATE_MAX": "days until the last loan with another lender ends",
    "BUREAU_DAYS_CREDIT_MIN": "age of the oldest loan with another lender (days, negative)",
    "BUREAU_IS_RECENT_SUM": "loans taken with other lenders recently",
    "BUREAU_AMT_CREDIT_SUM_DEBT_MAX": "largest unpaid debt with another lender",
    "BUREAU_AMT_CREDIT_SUM_SUM": "total borrowed from other lenders",
    "BUREAU_BB_LATE_SHARE_MEAN": "average share of late months with other lenders",
    "PREV_AMT_ANNUITY_MEAN": "average monthly payment on past loans",
    "PREV_ASKED_TO_GOT_MEAN": "amount asked for compared to amount given on past loans",
    "PREV_CNT_PAYMENT_MEAN": "average length of past loans (months)",
    "PREV_AMT_CREDIT_MAX": "largest past loan",
    "POS_MONTHS_BALANCE_SIZE": "months of cash/POS loan history",
    "POS_SK_DPD_DEF_MAX": "worst serious delay on cash/POS loans",
    "CARD_MONTHS_BALANCE_SIZE": "months of credit card history",
    "OWN_CAR_AGE": "age of own car (years)",
    "NAME_FAMILY_STATUS": "family status",
    "NAME_HOUSING_TYPE": "housing type",
    "REG_CITY_NOT_LIVE_CITY": "registered address in a different city",
    "AMT_REQ_CREDIT_BUREAU_QRT": "credit checks in the last 3 months",
    "REGION_POPULATION_RELATIVE": "population of home region",
    "AMT_INCOME_TOTAL": "income",
    "FLAG_WORK_PHONE": "gave a work phone",
    "ID_CHANGE_TO_AGE": "ID document change compared to age",
    "DEF_30_CNT_SOCIAL_CIRCLE": "defaults in social circle (30 days)",
    "DEF_60_CNT_SOCIAL_CIRCLE": "defaults in social circle (60 days)",
}


def readable(feature: str) -> str:
    return READABLE.get(feature, feature.replace("_", " ").lower())


def format_value(value) -> str | None:
    if value is None or pd.isna(value):
        return None  # "missing" is itself a reason sometimes, the LLM gets None and can say so
    if isinstance(value, (float, np.floating)):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    return str(value)


def top_reasons(row: pd.Series, contributions: np.ndarray, features: list[str], k: int) -> dict:
    """Split contributions into what pushed risk up and what pulled it down.
    contributions are in log-odds; the last element of LightGBM's output is the bias, already dropped."""
    order = np.argsort(contributions)
    up = [i for i in order[::-1] if contributions[i] > 0][:k]
    down = [i for i in order if contributions[i] < 0][:k]

    def describe(i):
        name = features[i]
        return {
            "feature": name,
            "label": readable(name),
            "value": format_value(row[name]),
            "impact": round(float(contributions[i]), 4),
        }

    return {
        "risk_up": [describe(i) for i in up],
        "risk_down": [describe(i) for i in down],
    }
