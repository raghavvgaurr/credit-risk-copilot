"""Credit-risk metrics: ranking (AUC, Gini, KS), calibration, money, and fairness."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def ks_statistic(y, p) -> float:
    """Biggest gap between the cumulative share of bads and of goods. Banks quote this a lot."""
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def ranking_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {
        "auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(ks_statistic(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
    }


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Split into deciles of predicted risk and compare predicted vs actual default rate."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False) + 1
    table = df.groupby("decile").agg(count=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    table["gap"] = table["actual"] - table["predicted"]
    return table.round(4)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    table = calibration_table(y, p, bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * table["gap"].abs()).sum())


def portfolio_profit(y, p, credit, threshold: float, margin: float, lgd: float) -> float:
    """Money made if we approve everyone with p < threshold.
    A repaid loan earns margin * credit, a default loses lgd * credit."""
    y, p, credit = np.asarray(y), np.asarray(p), np.asarray(credit)
    approved = p < threshold
    earned = (credit * margin * (1 - y))[approved].sum()
    lost = (credit * lgd * y)[approved].sum()
    return float(earned - lost)


def best_threshold(y, p, credit, margin: float, lgd: float) -> tuple[float, pd.DataFrame]:
    grid = np.round(np.arange(0.02, 0.41, 0.005), 3)
    rows = []
    for t in grid:
        rows.append({
            "threshold": t,
            "approval_rate": float((np.asarray(p) < t).mean()),
            "profit": portfolio_profit(y, p, credit, t, margin, lgd),
        })
    curve = pd.DataFrame(rows)
    best = float(curve.loc[curve["profit"].idxmax(), "threshold"])
    return best, curve


def fairness_table(y, p, groups, threshold: float) -> pd.DataFrame:
    """Per group: who gets approved, and who gets wrongly rejected.

    wrongly_rejected = good payers we would have turned away (false positive rate).
    defaults_caught  = defaulters we would have turned away (true positive rate).
    """
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "group": np.asarray(groups)})
    df["rejected"] = df["p"] >= threshold
    rows = []
    for name, g in df.groupby("group", observed=True):
        goods, bads = g[g["y"] == 0], g[g["y"] == 1]
        rows.append({
            "group": name,
            "count": len(g),
            "default_rate": g["y"].mean(),
            "approval_rate": 1 - g["rejected"].mean(),
            "wrongly_rejected": goods["rejected"].mean() if len(goods) else np.nan,
            "defaults_caught": bads["rejected"].mean() if len(bads) else np.nan,
            "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() == 2 else np.nan,
        })
    return pd.DataFrame(rows).round(4)
