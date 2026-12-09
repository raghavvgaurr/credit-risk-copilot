"""Research question: how well does the model serve people with no credit history,
and how much does it lean on the external scores?

Trains the same LightGBM on different feature sets and compares AUC on three segments:
everyone, thin-file (no credit bureau record) and has-history.

The main holdout stays untouched: this splits the *training* part again (80/20).

Run: python -m experiments.thin_file_ablation
"""
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from credit_copilot.config import (
    ABLATION_ROUNDS, FEATURES_FILE, HOLDOUT_SIZE, LGBM_PARAMS, RANDOM_SEED, RESULTS_DIR, TARGET,
)
from credit_copilot.features.build import FEATURE_GROUPS
from credit_copilot.modeling.train import model_columns

# Columns that only exist because of a group, even if their name does not start with its prefix.
EXTRA_GROUP_COLUMNS = {
    "bureau": ["TOTAL_DEBT_TO_INCOME", "HAS_BUREAU_HISTORY", "THIN_FILE"],
    "behaviour": ["HAS_PREVIOUS_LOANS", "THIN_FILE"],
    "external_scores": [],
}

FEATURE_SETS = {
    "application only": [],
    "application + external scores": ["external_scores"],
    "application + bureau + behaviour (no external scores)": ["bureau", "behaviour"],
    "everything": ["external_scores", "bureau", "behaviour"],
}


def columns_of(group: str, columns: list[str]) -> set[str]:
    prefixes = FEATURE_GROUPS[group]
    found = {c for c in columns if c.startswith(prefixes)}
    return found | {c for c in EXTRA_GROUP_COLUMNS[group] if c in columns}


def pick_columns(all_columns: list[str], groups_kept: list[str]) -> list[str]:
    dropped = set()
    for group in FEATURE_GROUPS:
        if group not in groups_kept:
            dropped |= columns_of(group, all_columns)
    return [c for c in all_columns if c not in dropped]


def segment_auc(y, p, mask) -> float | None:
    y, p = y[mask], p[mask]
    return round(roc_auc_score(y, p), 4) if y.nunique() == 2 else None


def main():
    df = pd.read_parquet(FEATURES_FILE)
    train_df, _holdout = train_test_split(df, test_size=HOLDOUT_SIZE, stratify=df[TARGET], random_state=RANDOM_SEED)
    fit_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df[TARGET], random_state=RANDOM_SEED)

    all_columns = model_columns(df)
    thin = val_df["THIN_FILE"] == 1
    print(f"Validation: {len(val_df):,} rows, thin-file {thin.mean():.1%} "
          f"(default rate thin {val_df.loc[thin, TARGET].mean():.2%} vs history {val_df.loc[~thin, TARGET].mean():.2%})")

    rows = []
    for name, groups in FEATURE_SETS.items():
        cols = pick_columns(all_columns, groups)
        booster = lgb.train(LGBM_PARAMS, lgb.Dataset(fit_df[cols], fit_df[TARGET]), num_boost_round=ABLATION_ROUNDS)
        p = pd.Series(booster.predict(val_df[cols]), index=val_df.index)
        y = val_df[TARGET]
        rows.append({
            "feature set": name,
            "n_features": len(cols),
            "auc_all": segment_auc(y, p, y.notna()),
            "auc_thin_file": segment_auc(y, p, thin),
            "auc_has_history": segment_auc(y, p, ~thin),
        })
        print(rows[-1])

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "thin_file_ablation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
