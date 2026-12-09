"""Are new applications still like the ones the model was trained on?

Population Stability Index (PSI) per feature: bin the training values into deciles, see what
share of new applications falls in each bin, and add up (new - old) * ln(new / old).
Rule of thumb used in credit risk: < 0.10 stable, 0.10 - 0.25 watch it, > 0.25 investigate.

Run: python -m credit_copilot.monitoring.drift --new path/to/new_applications.parquet
"""
import argparse

import numpy as np
import pandas as pd

from credit_copilot.config import FEATURES_FILE, PSI_ALERT, PSI_BINS, PSI_WARN, RESULTS_DIR

EPS = 1e-4  # keeps ln() finite when a bin is empty


def psi_numeric(expected: pd.Series, actual: pd.Series, bins: int = PSI_BINS) -> float:
    expected, actual = expected.dropna(), actual.dropna()
    if expected.empty or actual.empty:
        return np.nan
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    e = expected.astype("object").fillna("missing").value_counts(normalize=True)
    a = actual.astype("object").fillna("missing").value_counts(normalize=True)
    levels = e.index.union(a.index)
    e = np.clip(e.reindex(levels, fill_value=0).to_numpy(), EPS, None)
    a = np.clip(a.reindex(levels, fill_value=0).to_numpy(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def missing_rate_change(expected: pd.Series, actual: pd.Series) -> float:
    # A feature that suddenly goes missing (a broken data feed) can look stable in PSI.
    return float(actual.isna().mean() - expected.isna().mean())


def drift_report(train: pd.DataFrame, new: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in new:
            rows.append({"feature": col, "psi": np.nan, "missing_change": np.nan, "status": "missing in new data"})
            continue
        categorical = not pd.api.types.is_numeric_dtype(train[col])
        psi = psi_categorical(train[col], new[col]) if categorical else psi_numeric(train[col], new[col])
        status = "alert" if psi > PSI_ALERT else "watch" if psi > PSI_WARN else "stable"
        rows.append({"feature": col, "psi": round(psi, 4), "missing_change": round(missing_rate_change(train[col], new[col]), 4),
                     "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="first").reset_index(drop=True)


if __name__ == "__main__":
    import json
    from credit_copilot.config import ARTIFACTS_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--new", required=True, help="parquet with new applications, feature-table columns")
    args = parser.parse_args()

    features = json.loads((ARTIFACTS_DIR / "model_meta.json").read_text())["features"]
    report = drift_report(pd.read_parquet(FEATURES_FILE), pd.read_parquet(args.new), features)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(RESULTS_DIR / "drift.csv", index=False)
    print(report.head(20).to_string(index=False))
    print(f"\nalert: {(report['status'] == 'alert').sum()}, watch: {(report['status'] == 'watch').sum()}")
