"""Report card for the holdout: is the model right, is it calibrated, is it fair, does it make money.

Reads reports/holdout_predictions.parquet (written by modeling/train.py) and writes report.md.

Run: python -m credit_copilot.modeling.report
"""
import json

import numpy as np
import pandas as pd

from credit_copilot.config import LOSS_GIVEN_DEFAULT, MARGIN_ON_GOOD_LOAN, RESULTS_DIR, TARGET
from credit_copilot.modeling.metrics import (
    calibration_table, expected_calibration_error, fairness_table, portfolio_profit, ranking_metrics,
)


def md(df: pd.DataFrame) -> str:
    """Small markdown table without needing the tabulate package."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def counter_offer_summary(preds: pd.DataFrame, threshold: float, sample: int = 2000) -> str:
    """How many applicants we would not approve still get a smaller loan we would approve."""
    from credit_copilot.config import FEATURES_FILE, ID_COL
    from credit_copilot.decision.scorer import Scorer

    not_approved = preds.loc[preds["p_lgbm"] >= threshold, ID_COL]
    if not_approved.empty:
        return "Nobody in the holdout is above the threshold."
    ids = not_approved.sample(min(sample, len(not_approved)), random_state=0)

    features = pd.read_parquet(FEATURES_FILE)
    rows = features[features[ID_COL].isin(ids)].reset_index(drop=True)
    results = Scorer().score_frame(rows)
    offers = [r["counter_offer"] for r in results if r["counter_offer"]]
    got_offer = pd.Series([r["counter_offer"] is not None for r in results])
    actual = rows[TARGET].to_numpy()

    lines = [
        f"Checked {len(rows):,} of {len(not_approved):,} holdout applicants above the threshold.",
        f"- Got a counter-offer: **{got_offer.mean():.1%}**",
    ]
    if offers:
        shares = pd.Series([o["share_of_requested"] for o in offers])
        lines.append(f"- Median offer: {shares.median():.0%} of the amount asked for")
        lines.append(f"- Actual default rate, with offer: {actual[got_offer].mean():.2%}, "
                     f"without offer: {actual[~got_offer].mean():.2%}")
    lines.append("\nThe default rate with offer is from the loans they actually took (full amount), "
                 "so it is an upper bound for the smaller loan, not a measured result.")
    return "\n".join(lines)


def main():
    preds = pd.read_parquet(RESULTS_DIR / "holdout_predictions.parquet")
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    threshold = metrics["threshold"]
    y = preds[TARGET]

    models = pd.DataFrame([
        {"model": "Logistic regression (25 features)", **ranking_metrics(y, preds["p_baseline"])},
        {"model": "LightGBM + isotonic calibration", **ranking_metrics(y, preds["p_lgbm"])},
    ])

    calib = calibration_table(y, preds["p_lgbm"]).reset_index()
    ece = expected_calibration_error(y, preds["p_lgbm"])

    money = pd.DataFrame([
        {"policy": "approve everyone", "approval_rate": 1.0,
         "profit": portfolio_profit(y, np.zeros(len(y)), preds["AMT_CREDIT"], 1.0, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)},
        {"policy": f"baseline, p < {threshold}", "approval_rate": (preds["p_baseline"] < threshold).mean(),
         "profit": portfolio_profit(y, preds["p_baseline"], preds["AMT_CREDIT"], threshold, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)},
        {"policy": f"LightGBM, p < {threshold}", "approval_rate": (preds["p_lgbm"] < threshold).mean(),
         "profit": portfolio_profit(y, preds["p_lgbm"], preds["AMT_CREDIT"], threshold, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)},
    ])
    money["approval_rate"] = money["approval_rate"].round(3)
    money["profit"] = (money["profit"] / 1e6).round(1).astype(str) + " M"

    age_band = pd.cut(preds["AGE_YEARS"], [0, 30, 40, 50, 60, 100], labels=["<30", "30-40", "40-50", "50-60", "60+"])
    history = preds["THIN_FILE"].map({0: "has credit history", 1: "thin file (no history)"})
    gender = preds["CODE_GENDER"].where(preds["CODE_GENDER"].isin(["F", "M"]))

    report = f"""# Holdout report

Holdout: {len(preds):,} applicants the model never saw, default rate {y.mean():.2%}.
Threshold {threshold} was picked on out-of-fold predictions from the training split, not on this holdout.

## Ranking

{md(models)}

## Calibration (LightGBM, deciles of predicted risk)

Expected calibration error: {ece:.4f}

{md(calib)}

## Money (assumed margin {MARGIN_ON_GOOD_LOAN:.0%}, loss given default {LOSS_GIVEN_DEFAULT:.0%})

{md(money)}

## Counter-offers

{counter_offer_summary(preds, threshold)}

## Fairness at the chosen threshold

Gender is not a model input. It is used here only to check outcomes.

### By gender
{md(fairness_table(y[gender.notna()], preds["p_lgbm"][gender.notna()], gender.dropna(), threshold))}

### By age
{md(fairness_table(y, preds["p_lgbm"], age_band, threshold))}

### Thin file vs credit history
{md(fairness_table(y, preds["p_lgbm"], history, threshold))}
"""
    out = RESULTS_DIR / "report.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print("Saved", out)


if __name__ == "__main__":
    main()
