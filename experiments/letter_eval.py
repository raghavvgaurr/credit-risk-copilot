"""How often does the LLM write a faithful letter on real applicants?

Takes a small sample of holdout applicants (some approve, some manual review, some reject),
writes the letter in English and Hindi, and counts how many letters passed the checks first
time, after the retry, or fell back to the template.

Costs real Groq calls (up to 4 per letter), so the sample is small on purpose.

Run: python -m experiments.letter_eval --per-decision 4
"""
import argparse
import json
from collections import Counter

import pandas as pd

from credit_copilot.config import RANDOM_SEED, RESULTS_DIR
from credit_copilot.decision.policy import decide
from credit_copilot.decision.scorer import Scorer
from credit_copilot.llm.letters import generate_letter

LANGUAGES = ["en", "hi"]


def pick_applicants(per_decision: int, threshold: float) -> list[int]:
    """Same number of applicants from each decision, so rejects (the hard letters) are not rare."""
    preds = pd.read_parquet(RESULTS_DIR / "holdout_predictions.parquet")
    preds["decision"] = [decide(p, threshold) for p in preds["p_lgbm"]]
    sample = preds.groupby("decision").sample(n=per_decision, random_state=RANDOM_SEED)
    return sample["SK_ID_CURR"].tolist()


def outcome(result: dict) -> str:
    if result["source"] == "template":
        return "template fallback"
    return "passed first try" if len(result["checks"]) == 1 else "passed after retry"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-decision", type=int, default=4)
    args = parser.parse_args()

    scorer = Scorer()
    rows = []
    for applicant_id in pick_applicants(args.per_decision, scorer.threshold):
        decision = scorer.score_id(applicant_id)
        for language in LANGUAGES:
            result = generate_letter(decision, language)
            rows.append({
                "applicant_id": applicant_id,
                "decision": decision["decision"],
                "has_counter_offer": decision["counter_offer"] is not None,
                "language": language,
                "outcome": outcome(result),
                "problems": [c["problems"] for c in result["checks"]],
                "letter": result["letter"],
            })
            print(f"{applicant_id} {decision['decision']:<13} {language}  {rows[-1]['outcome']}")

    out = RESULTS_DIR / "letter_eval.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    table = pd.DataFrame(rows)
    print("\n", pd.crosstab([table["language"], table["decision"]], table["outcome"], margins=True))
    print("\nOverall:", dict(Counter(table["outcome"])))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
