"""How the applicant behaved with Home Credit before: past applications, instalments,
cash/POS loans and credit cards. For many thin-file applicants this is the only history there is."""
import pandas as pd

from credit_copilot.config import ID_COL
from credit_copilot.features.tables import flatten, safe_div


def previous_features(prev: pd.DataFrame) -> pd.DataFrame:
    p = prev.copy()
    p["IS_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype("float32")
    p["IS_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype("float32")
    p["ASKED_TO_GOT"] = safe_div(p["AMT_APPLICATION"], p["AMT_CREDIT"])
    p["IS_RECENT"] = (p["DAYS_DECISION"] > -365).astype("float32")

    agg = p.groupby(ID_COL).agg({
        "SK_ID_PREV": ["count"],
        "IS_REFUSED": ["sum", "mean"],
        "IS_APPROVED": ["sum"],
        "IS_RECENT": ["sum"],
        "ASKED_TO_GOT": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max"],
        "AMT_ANNUITY": ["mean"],
        "CNT_PAYMENT": ["mean"],
        "DAYS_DECISION": ["max", "mean"],
    })
    agg = flatten(agg, "PREV")

    # Refusals in the last year say more than refusals five years ago.
    recent = p[p["IS_RECENT"] == 1].groupby(ID_COL)["IS_REFUSED"].sum().rename("PREV_REFUSED_LAST_YEAR")
    return agg.join(recent, how="left")


def installment_features(inst: pd.DataFrame) -> pd.DataFrame:
    i = inst.copy()
    i["DAYS_LATE"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["DAYS_EARLY"] = (i["DAYS_INSTALMENT"] - i["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    i["IS_LATE"] = (i["DAYS_LATE"] > 0).astype("float32")
    i["PAID_SHARE"] = safe_div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"])
    i["UNDERPAID"] = (i["PAID_SHARE"] < 0.99).astype("float32")
    i["IS_RECENT"] = i["DAYS_INSTALMENT"] > -365

    agg = i.groupby(ID_COL).agg({
        "SK_ID_PREV": ["nunique"],
        "DAYS_LATE": ["mean", "max", "sum"],
        "DAYS_EARLY": ["mean"],
        "IS_LATE": ["mean", "sum"],
        "PAID_SHARE": ["mean", "min"],
        "UNDERPAID": ["mean"],
        "AMT_PAYMENT": ["sum"],
    })
    agg = flatten(agg, "INST")

    recent = i[i["IS_RECENT"]].groupby(ID_COL).agg({"IS_LATE": ["mean"], "DAYS_LATE": ["max"]})
    recent = flatten(recent, "INST_LAST_YEAR")
    return agg.join(recent, how="left")


def pos_features(pos: pd.DataFrame) -> pd.DataFrame:
    p = pos.copy()
    p["HAS_DPD"] = (p["SK_DPD_DEF"] > 0).astype("float32")
    agg = p.groupby(ID_COL).agg({
        "MONTHS_BALANCE": ["size", "min"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max"],
        "HAS_DPD": ["mean"],
        "CNT_INSTALMENT_FUTURE": ["mean"],
    })
    return flatten(agg, "POS")


def card_features(card: pd.DataFrame) -> pd.DataFrame:
    c = card.copy()
    c["UTILISATION"] = safe_div(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["PAID_TO_MIN"] = safe_div(c["AMT_PAYMENT_CURRENT"], c["AMT_INST_MIN_REGULARITY"])
    c["HAS_DPD"] = (c["SK_DPD_DEF"] > 0).astype("float32")
    agg = c.groupby(ID_COL).agg({
        "MONTHS_BALANCE": ["size"],
        "UTILISATION": ["mean", "max"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean"],
        "PAID_TO_MIN": ["mean", "min"],
        "SK_DPD": ["max"],
        "HAS_DPD": ["mean"],
    })
    agg = flatten(agg, "CARD")

    last_6m = c[c["MONTHS_BALANCE"] >= -6].groupby(ID_COL)["UTILISATION"].mean().rename("CARD_UTILISATION_LAST_6M")
    return agg.join(last_6m, how="left")
