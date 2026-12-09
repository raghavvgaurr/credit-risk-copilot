"""The application form itself: one row per applicant, no aggregation needed."""
import numpy as np
import pandas as pd

from credit_copilot.config import DAYS_EMPLOYED_ANOMALY
from credit_copilot.features.loan_terms import add_loan_terms
from credit_copilot.features.tables import safe_div

# Raw DAYS_* columns are negative ("-1505 days"). Nobody reads that easily, least of all an LLM,
# so they become positive "days ago" and the raw ones are dropped.
DAYS_AGO = {
    "DAYS_ID_PUBLISH": "ID_CHANGED_DAYS_AGO",
    "DAYS_LAST_PHONE_CHANGE": "PHONE_CHANGED_DAYS_AGO",
    "DAYS_REGISTRATION": "REGISTRATION_CHANGED_DAYS_AGO",
}


def application_features(app: pd.DataFrame) -> pd.DataFrame:
    df = app.copy()
    # +365243 days employed means "pensioner / unemployed", not 1000 years in a job.
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_ANOMALY, np.nan)
    if "DAYS_LAST_PHONE_CHANGE" in df:
        df["DAYS_LAST_PHONE_CHANGE"] = df["DAYS_LAST_PHONE_CHANGE"].replace(0, np.nan)

    # Affordability
    df = add_loan_terms(df)
    df["INCOME_PER_PERSON"] = safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])

    # Stability: age, job length, how recently ID / phone changed
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["EMPLOYED_TO_AGE"] = safe_div(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])
    df["ID_CHANGE_TO_AGE"] = safe_div(df["DAYS_ID_PUBLISH"], df["DAYS_BIRTH"])
    for old, new in DAYS_AGO.items():
        if old in df:
            df[new] = -df[old]
    df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED", *[c for c in DAYS_AGO if c in df]])

    # External bureau scores are the strongest columns in this data. Combine them a few ways.
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_MISSING"] = ext.isna().sum(axis=1)

    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENTS_GIVEN"] = df[doc_cols].sum(axis=1)
    df = df.drop(columns=doc_cols)

    # Text columns -> pandas category, so LightGBM can split on them directly.
    for col in df.select_dtypes(["object", "string"]).columns:
        df[col] = df[col].astype("category")
    return df
