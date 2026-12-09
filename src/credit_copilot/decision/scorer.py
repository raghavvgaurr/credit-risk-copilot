"""Score applicants: probability of default, risk band, decision, reasons and counter-offer.

The output dict is what the API returns and what the LLM step will read later,
so keep its keys stable.

Run: python -m credit_copilot.decision.scorer --id 100002
"""
import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from credit_copilot.config import ARTIFACTS_DIR, FEATURES_FILE, ID_COL, TARGET, TOP_REASONS
from credit_copilot.decision.counter_offer import find_counter_offer
from credit_copilot.decision.explain import top_reasons
from credit_copilot.decision.policy import decide, risk_band
from credit_copilot.features.loan_terms import add_loan_terms


def requested_loan(row: pd.Series) -> dict:
    """What the applicant asked for, so the letter can compare it with the counter-offer."""
    def amount(name):
        value = row.get(name)
        return None if value is None or pd.isna(value) else round(float(value))
    return {"amount": amount("AMT_CREDIT"), "monthly_payment": amount("AMT_ANNUITY")}


class Scorer:
    """Load the trained model once and reuse it for every request."""

    def __init__(self, artifacts_dir=ARTIFACTS_DIR, features_file=FEATURES_FILE):
        self.meta = json.loads((artifacts_dir / "model_meta.json").read_text())
        self.features = self.meta["features"]
        self.categories = self.meta["categories"]
        self.threshold = self.meta["threshold"]
        self.model = lgb.Booster(model_file=str(artifacts_dir / "lgbm_model.txt"))
        self.calibrator = joblib.load(artifacts_dir / "calibrator.joblib")
        self.features_file = features_file
        self._lookup = None

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Same columns, same order, same category codes as in training. Missing columns become NaN."""
        X = df.reindex(columns=self.features).copy()
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col].astype("object"), categories=cats)
        for col in X.columns:
            if col not in self.categories:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype("float32")
        return X

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.model.predict(self.prepare(df)))

    def score_frame(self, df: pd.DataFrame, with_counter_offer: bool = True) -> list[dict]:
        X = self.prepare(df)
        probs = self.calibrator.predict(self.model.predict(X))
        contribs = self.model.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias

        results = []
        for i in range(len(X)):
            p = float(probs[i])
            decision = decide(p, self.threshold)
            counter_offer = None
            if with_counter_offer and decision != "approve":
                counter_offer = find_counter_offer(df.iloc[i], self.predict_proba, self.threshold)
            results.append({
                "applicant_id": int(df[ID_COL].iloc[i]) if ID_COL in df else None,
                "default_probability": round(p, 4),
                "risk_band": risk_band(p),
                "decision": decision,
                "threshold": self.threshold,
                "loan_requested": requested_loan(df.iloc[i]),
                "reasons": top_reasons(X.iloc[i], contribs[i], self.features, TOP_REASONS),
                "counter_offer": counter_offer,
                "model_trained_at": self.meta["trained_at"],
            })
        return results

    def score_one(self, applicant: dict) -> dict:
        """A new applicant from the API. Ratios are computed here, so callers only send raw amounts."""
        row = add_loan_terms(pd.DataFrame([applicant]))
        return self.score_frame(row)[0]

    def score_id(self, applicant_id: int) -> dict | None:
        """Look up an applicant already in features.parquet (handy for demos and the API)."""
        if self._lookup is None:
            self._lookup = pd.read_parquet(self.features_file).set_index(ID_COL, drop=False)
        if applicant_id not in self._lookup.index:
            return None
        row = self._lookup.loc[[applicant_id]].reset_index(drop=True)
        result = self.score_frame(row)[0]
        if TARGET in row:
            result["actual_outcome"] = "defaulted" if int(row[TARGET].iloc[0]) == 1 else "repaid"
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, required=True, help="SK_ID_CURR from application_train")
    args = parser.parse_args()

    result = Scorer().score_id(args.id)
    print(json.dumps(result, indent=2) if result else f"No applicant with id {args.id}")
