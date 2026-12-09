"""Settings shared across the project. Change numbers here, not inside other files."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # explicit path, so it works no matter which folder streamlit/uvicorn starts in

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "reports"

FEATURES_FILE = PROCESSED_DIR / "features.parquet"
KAGGLE_COMPETITION = "home-credit-default-risk"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"

# Kept in the table for the fairness audit, never given to the model.
AUDIT_ONLY_COLS = ["CODE_GENDER"]

# Home Credit writes "unemployed / pensioner" as +365243 days employed. It is not a real number.
DAYS_EMPLOYED_ANOMALY = 365243

# Splits
RANDOM_SEED = 42
HOLDOUT_SIZE = 0.20  # never touched while training or picking the threshold
N_FOLDS = 5

# LightGBM. Early stopping picks the number of trees per fold.
LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 32,
    "min_child_samples": 100,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": RANDOM_SEED,
}
MAX_ROUNDS = 5000
EARLY_STOPPING = 200

# The model is forced to agree with common sense on these: a heavier loan for the same income
# can never lower the risk. Without this the counter-offer could find "bigger loan = safer" quirks.
MONOTONE_INCREASING = ["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "TOTAL_DEBT_TO_INCOME"]

# Baseline: logistic regression on the strongest few features, like a bank scorecard.
BASELINE_N_FEATURES = 25

# Business numbers used to pick the approve/reject cut-off. These are my assumptions,
# not Home Credit's real ones. Change them and re-run train.py to see the new threshold.
MARGIN_ON_GOOD_LOAN = 0.12   # share of the credit amount earned when the loan is repaid
LOSS_GIVEN_DEFAULT = 0.60    # share of the credit amount lost when the borrower defaults

# Anything between threshold and threshold * REVIEW_BAND goes to a human, not straight to reject.
REVIEW_BAND = 1.5

# Risk bands by calibrated default probability (upper limits).
RISK_BANDS = [("A", 0.025), ("B", 0.05), ("C", 0.10), ("D", 0.20), ("E", 1.01)]

TOP_REASONS = 4

# Counter-offer: try 95%, 90%, ... of the asked amount, never below 30%.
COUNTER_OFFER_STEP = 0.05
COUNTER_OFFER_MIN_SHARE = 0.30

# Thin-file ablation (experiments/thin_file_ablation.py): quicker settings than the main model.
ABLATION_FOLDS = 3
ABLATION_ROUNDS = 600

# LLM layer (Groq, same setup as my RAG project). The LLM explains decisions, it never makes them.
LETTER_MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
LLM_TIMEOUT_SEC = 60
LLM_MAX_RETRIES = 3
LETTER_ATTEMPTS = 2       # regenerate once if the checker finds a problem, then fall back to the template
USE_LLM_JUDGE = True      # second LLM pass that lists claims not backed by the decision JSON

# Drift: PSI above these means the new applications look different from the training data.
PSI_WARN = 0.10
PSI_ALERT = 0.25
PSI_BINS = 10


def get_secret(name: str) -> str:
    """Read a key from the environment (.env is loaded above)."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Put it in your .env file (see .env.example).")
    return value
