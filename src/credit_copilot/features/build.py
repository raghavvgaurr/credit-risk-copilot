"""Turn the 7 Home Credit tables into one row per applicant.

The application table is one row per person. Every other table has many rows per person
(old loans, monthly balances, instalments), so each one gets squashed with groupby -> agg
and joined on SK_ID_CURR.

Run: python -m credit_copilot.features.build
"""
import pandas as pd

from credit_copilot.config import FEATURES_FILE, ID_COL, RAW_DIR
from credit_copilot.features.application import application_features
from credit_copilot.features.behaviour import card_features, installment_features, pos_features, previous_features
from credit_copilot.features.bureau import bureau_features
from credit_copilot.features.loan_terms import add_loan_terms
from credit_copilot.features.tables import read_table

# Which prefix belongs to which source. The thin-file ablation drops groups by these.
FEATURE_GROUPS = {
    "bureau": ("BUREAU_",),
    "behaviour": ("PREV_", "INST_", "POS_", "CARD_"),
    "external_scores": ("EXT_SOURCE_",),
}


def build_feature_table(raw_dir=RAW_DIR) -> pd.DataFrame:
    print("application_train...")
    table = application_features(read_table("application_train.csv", raw_dir=raw_dir))

    print("bureau + bureau_balance...")
    bureau = read_table("bureau.csv", raw_dir=raw_dir)
    bureau_balance = read_table("bureau_balance.csv", ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"], raw_dir)
    parts = [bureau_features(bureau, bureau_balance)]
    del bureau, bureau_balance  # free RAM before the next big table

    print("previous_application...")
    parts.append(previous_features(read_table("previous_application.csv", [
        ID_COL, "SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
        "AMT_ANNUITY", "CNT_PAYMENT", "DAYS_DECISION"], raw_dir)))

    print("installments_payments (biggest one, ~13M rows)...")
    parts.append(installment_features(read_table("installments_payments.csv", [
        ID_COL, "SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"], raw_dir)))

    print("POS_CASH_balance...")
    parts.append(pos_features(read_table("POS_CASH_balance.csv", [
        ID_COL, "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE"], raw_dir)))

    print("credit_card_balance...")
    parts.append(card_features(read_table("credit_card_balance.csv", [
        ID_COL, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_PAYMENT_CURRENT",
        "AMT_INST_MIN_REGULARITY", "AMT_DRAWINGS_CURRENT", "SK_DPD", "SK_DPD_DEF"], raw_dir)))

    for part in parts:
        table = table.merge(part, left_on=ID_COL, right_index=True, how="left")

    table = add_loan_terms(table)  # again, now that bureau debt is there for TOTAL_DEBT_TO_INCOME
    table["HAS_BUREAU_HISTORY"] = table["BUREAU_SK_ID_BUREAU_COUNT"].notna().astype("int8")
    table["HAS_PREVIOUS_LOANS"] = table["PREV_SK_ID_PREV_COUNT"].notna().astype("int8")
    # Thin file = no record at the credit bureau, the usual industry meaning.
    # "No history anywhere" was only 0.8% of applicants, too few to measure anything on.
    table["THIN_FILE"] = (table["HAS_BUREAU_HISTORY"] == 0).astype("int8")

    floats = table.select_dtypes("float64").columns
    table[floats] = table[floats].astype("float32")
    return table


if __name__ == "__main__":
    features = build_feature_table()
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_FILE, index=False)
    print(f"Saved {features.shape[0]:,} applicants x {features.shape[1]} columns to {FEATURES_FILE}")
    print(f"Thin-file applicants: {features['THIN_FILE'].mean():.1%}")
