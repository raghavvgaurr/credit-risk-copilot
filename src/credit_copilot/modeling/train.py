"""Train the baseline scorecard and the LightGBM model, calibrate, pick the threshold, save everything.

Flow:
  features.parquet -> 80/20 split (holdout never touched)
  -> logistic regression baseline
  -> LightGBM, 5-fold CV on the 80% (out-of-fold predictions)
  -> isotonic calibration fitted on those out-of-fold predictions
  -> approve/reject threshold picked on out-of-fold predictions by expected profit
  -> final model on the full 80%, scored once on the holdout

Run: python -m credit_copilot.modeling.train
"""
import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_copilot.config import (
    ARTIFACTS_DIR, AUDIT_ONLY_COLS, BASELINE_N_FEATURES, EARLY_STOPPING, FEATURES_FILE, ID_COL,
    LGBM_PARAMS, LOSS_GIVEN_DEFAULT, MARGIN_ON_GOOD_LOAN, MAX_ROUNDS, MONOTONE_INCREASING, N_FOLDS, RANDOM_SEED,
    RESULTS_DIR, TARGET, HOLDOUT_SIZE,
)
from credit_copilot.modeling.metrics import best_threshold, expected_calibration_error, portfolio_profit, ranking_metrics


def model_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in [ID_COL, TARGET, *AUDIT_ONLY_COLS]]


def pick_baseline_features(X: pd.DataFrame, y, n: int) -> list[str]:
    """Strongest numeric columns by single-feature AUC. Simple, and easy to explain."""
    scores = {}
    for col in X.select_dtypes("number").columns:
        values = X[col]
        if values.isna().mean() > 0.6:
            continue
        filled = values.fillna(values.median())
        if filled.nunique() < 2:
            continue
        scores[col] = abs(roc_auc_score(y, filled) - 0.5)
    return sorted(scores, key=scores.get, reverse=True)[:n]


def train_baseline(X_train, y_train, columns):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.5),
    )
    model.fit(X_train[columns], y_train)
    return model


def lgbm_params(columns: list[str]) -> dict:
    """LGBM_PARAMS plus the monotone constraints, lined up with the column order."""
    constraints = [1 if c in MONOTONE_INCREASING else 0 for c in columns]
    return {**LGBM_PARAMS, "monotone_constraints": constraints}


def train_lgbm_cv(X: pd.DataFrame, y: pd.Series):
    """5-fold CV. Returns out-of-fold predictions and the best number of trees per fold."""
    oof = np.zeros(len(X))
    best_rounds = []
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    for fold, (tr, va) in enumerate(folds.split(X, y), start=1):
        train_set = lgb.Dataset(X.iloc[tr], y.iloc[tr])
        valid_set = lgb.Dataset(X.iloc[va], y.iloc[va], reference=train_set)
        booster = lgb.train(
            {**lgbm_params(list(X.columns)), "metric": "auc"},
            train_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        oof[va] = booster.predict(X.iloc[va], num_iteration=booster.best_iteration)
        best_rounds.append(booster.best_iteration)
        print(f"  fold {fold}: AUC {roc_auc_score(y.iloc[va], oof[va]):.4f} at {booster.best_iteration} trees")

    return oof, best_rounds


def main():
    df = pd.read_parquet(FEATURES_FILE)
    columns = model_columns(df)
    print(f"{len(df):,} applicants, {len(columns)} model features, default rate {df[TARGET].mean():.2%}")

    train_df, holdout_df = train_test_split(
        df, test_size=HOLDOUT_SIZE, stratify=df[TARGET], random_state=RANDOM_SEED)
    X_train, y_train = train_df[columns], train_df[TARGET]
    X_hold, y_hold = holdout_df[columns], holdout_df[TARGET]

    print("Baseline (logistic regression)...")
    baseline_cols = pick_baseline_features(X_train, y_train, BASELINE_N_FEATURES)
    baseline = train_baseline(X_train, y_train, baseline_cols)
    p_base = baseline.predict_proba(X_hold[baseline_cols])[:, 1]

    print("LightGBM cross-validation...")
    oof, best_rounds = train_lgbm_cv(X_train, y_train)

    # Calibrate on out-of-fold scores, so the calibrator never sees a score from a model trained on that row.
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(oof, y_train)
    oof_cal = calibrator.predict(oof)

    threshold, profit_curve = best_threshold(
        y_train, oof_cal, train_df["AMT_CREDIT"], MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)
    print(f"Best threshold on out-of-fold predictions: {threshold}")

    n_rounds = int(np.mean(best_rounds) * 1.1)  # a bit more trees, the final model sees 25% more data
    print(f"Final model on the full training split, {n_rounds} trees...")
    final = lgb.train(lgbm_params(columns), lgb.Dataset(X_train, y_train), num_boost_round=n_rounds)

    p_raw = final.predict(X_hold)
    p_lgbm = calibrator.predict(p_raw)

    credit = holdout_df["AMT_CREDIT"]
    approve_all = portfolio_profit(y_hold, np.zeros(len(y_hold)), credit, 1.0, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)
    metrics = {
        "rows": {"train": len(train_df), "holdout": len(holdout_df)},
        "default_rate_holdout": round(float(y_hold.mean()), 4),
        "cv_auc_mean": round(float(roc_auc_score(y_train, oof)), 4),
        "baseline_holdout": ranking_metrics(y_hold, p_base),
        "lgbm_holdout": ranking_metrics(y_hold, p_lgbm),
        "lgbm_ece_holdout": round(expected_calibration_error(y_hold, p_lgbm), 5),
        "threshold": threshold,
        "approval_rate_holdout": round(float((p_lgbm < threshold).mean()), 4),
        "profit_holdout": {
            "approve_everyone": round(approve_all),
            "baseline_same_threshold": round(portfolio_profit(
                y_hold, p_base, credit, threshold, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)),
            "lgbm": round(portfolio_profit(
                y_hold, p_lgbm, credit, threshold, MARGIN_ON_GOOD_LOAN, LOSS_GIVEN_DEFAULT)),
        },
    }
    print(json.dumps(metrics, indent=2))

    # ---- save
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    final.save_model(str(ARTIFACTS_DIR / "lgbm_model.txt"))
    joblib.dump(calibrator, ARTIFACTS_DIR / "calibrator.joblib")
    joblib.dump({"model": baseline, "columns": baseline_cols}, ARTIFACTS_DIR / "baseline.joblib")

    categories = {c: list(X_train[c].cat.categories) for c in X_train.select_dtypes("category").columns}
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": columns,
        "categories": categories,
        "threshold": threshold,
        "n_rounds": n_rounds,
        "metrics": metrics,
    }
    (ARTIFACTS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    profit_curve.to_csv(RESULTS_DIR / "profit_curve.csv", index=False)

    # Holdout scores for modeling/report.py (fairness, calibration, money).
    pd.DataFrame({
        ID_COL: holdout_df[ID_COL].values,
        TARGET: y_hold.values,
        "p_lgbm": p_lgbm,
        "p_baseline": p_base,
        "AMT_CREDIT": credit.values,
        "CODE_GENDER": holdout_df["CODE_GENDER"].astype(str).values,
        "AGE_YEARS": holdout_df["AGE_YEARS"].values,
        "THIN_FILE": holdout_df["THIN_FILE"].values,
    }).to_parquet(RESULTS_DIR / "holdout_predictions.parquet", index=False)
    print("Saved model and results.")


if __name__ == "__main__":
    main()
