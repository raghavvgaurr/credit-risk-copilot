# Credit Risk Copilot

**Lending decisions for people with little or no credit history: a calibrated default probability, the reasons behind it, and a smaller loan we *would* approve instead of a flat reject.**

Built on [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk): ~307k real applicants, 7 tables, many of them first-time borrowers.

Why this and not "predict default": see [docs/problem_framing.md](docs/problem_framing.md). Short version: the job is a better *decision* per applicant. That means probabilities you can trust, a cut-off set in money, reasons a regulator and a customer can read, and a way to say yes to more people.

## Results

All numbers are on a 20% holdout (61,503 applicants, default rate 8.07%) that training never touched. The threshold (0.165) was picked on out-of-fold predictions, not on the holdout. Full tables: [reports/report.md](reports/report.md).

| | Logistic regression scorecard | LightGBM + calibration |
|---|---|---|
| Holdout AUC / Gini / KS | 0.743 / 0.485 / 0.360 | **0.790 / 0.581 / 0.436** |
| Calibration error (ECE) | not measured | 0.0022 |
| Profit vs approve-everyone (same threshold) | +212.9 M (+8.8%) | **+330.4 M (+13.7%)** |
| Thin-file AUC vs has-history AUC | not measured | 0.779 vs 0.791 |
| Rejects that get a counter-offer | - | 50.8% (sample of 2,000), median 75% of the amount asked |

Profit uses assumed economics (12% margin on a repaid loan, 60% loss given default), set in `config.py`. 5-fold CV AUC: 0.788.

### Thin-file ablation: where does the signal come from?

14.3% of applicants have no credit bureau record. Validation AUC by feature set (`experiments/thin_file_ablation.py`):

| Feature set | All | Thin file | Has history |
|---|---|---|---|
| Application only | 0.717 | 0.707 | 0.717 |
| + external scores | 0.764 | 0.744 | 0.766 |
| + bureau + Home Credit behaviour (no external scores) | 0.763 | 0.752 | 0.764 |
| Everything | 0.785 | 0.777 | 0.785 |

For thin-file applicants, their past behaviour with Home Credit (instalments, POS, cards) is worth slightly more than the external scores (0.752 vs 0.744), and the gap to applicants with a bureau record shrinks from 0.010 to 0.008 AUC when everything is used.

## What one decision looks like

This is what the API returns and what the LLM layer will read:

```json
{
  "applicant_id": 100002,
  "default_probability": 0.21,
  "risk_band": "E",
  "decision": "reject",
  "threshold": 0.13,
  "reasons": {
    "risk_up":   [{"feature": "INST_IS_LATE_MEAN", "label": "share of past instalments paid late", "value": "0.42", "impact": 0.61}],
    "risk_down": [{"feature": "YEARS_EMPLOYED", "label": "years in current job", "value": "8.2", "impact": -0.18}]
  },
  "counter_offer": {
    "loan_amount": 270000, "monthly_payment": 13500, "share_of_requested": 0.6,
    "extra_down_payment": 180000, "default_probability": 0.12
  },
  "model_trained_at": "...",
  "actual_outcome": "defaulted"
}
```
(values illustrative.) `impact` is in log-odds: positive pushes risk up. `actual_outcome` only appears for applicants from the training data.

## How it works

```
7 CSV tables
  │ features/      one row per applicant: affordability, stability, bureau, repayment behaviour
  ▼
features.parquet
  │ modeling/      80/20 split (holdout untouched)
  │                baseline logistic-regression scorecard
  │                LightGBM, 5-fold CV, monotone on loan-to-income
  │                isotonic calibration on out-of-fold scores
  │                threshold = max expected profit on out-of-fold scores
  ▼
artifacts/
  │ decision/      probability -> band -> approve / manual_review / reject
  │                reasons from per-feature contributions
  │                counter-offer: biggest smaller loan the model approves
  ▼
  │ llm/           facts (cleaned) -> letter -> rule check + LLM judge -> retry -> template fallback
  ▼
api/ (FastAPI) ──► frontend
```

### LLM layer: the letter is checked before anyone sees it

The applicant letter (English or Hindi) is written by an LLM, but it only gets a cleaned copy of the decision: no applicant id, no probability, no actual outcome, no protected attributes. Then:

1. **Rule check**: every number in the letter must come from the facts (₹2,70,000 is read as 270000), the decision must match, no protected words (English and Hindi), and a counter-offer must be mentioned with its exact amount.
2. **LLM judge**: a second call lists claims the facts do not support. This catches made-up reasons that have no numbers in them.
3. **One retry** with the problems listed in the prompt.
4. **Template fallback**: if it still fails, a plain letter built only from the facts. It cannot be unfaithful by construction, and a test checks that.

The response says which one was used (`"source": "llm"` or `"template"`) and keeps every check, so unfaithful letters can be counted.

**Measured on real applicants** (`experiments/letter_eval.py`, 12 holdout applicants: 4 approve, 4 manual review, 4 reject, letters in English and Hindi, `openai/gpt-oss-120b` on Groq):

| Run | Passed first try | Passed after retry | Template fallback |
|---|---|---|---|
| First run | 15 / 24 | 4 / 24 | 5 / 24 |
| After fixing the checker | 21 / 24 | 3 / 24 | 0 / 24 |

The first run's failures were mostly **the checker's fault, not the LLM's**: every English reject said "has not been approved", a phrase the decision check did not know, and Hindi letters say "अस्वीकृत", not "अस्वीकार". The same run showed a real hole the other way: "स्वीकृत" (approved) is a substring of "अस्वीकृत" (rejected), so a reject letter sent to an approved applicant would have passed. Both are fixed and have tests. Raw 0-1 external scores were also leaking into letters ("score 0.0901"); the facts now name that reason without its value. Small sample: this shows the checks work end to end, it is not a production failure rate.

### Drift monitoring

`monitoring/drift.py` compares new applications with the training data, feature by feature: PSI for numbers and categories, plus the change in missing rate, because a broken data feed can look "stable" in PSI.

### Decisions I made on purpose

- **The LLM never makes the credit decision.** The model is deterministic, calibrated and auditable; the LLM explains it. ([why](docs/problem_framing.md#4-where-ml-stops-and-the-llm-starts))
- **Gender is not an input.** It is kept only to audit outcomes in the fairness report.
- **Monotone constraint** on loan-to-income, EMI-to-income and total-debt-to-income: a heavier loan can never look safer. The counter-offer depends on this being true.
- **Threshold from money, not accuracy.** Margin 12%, loss given default 60%. These are my assumptions, in `config.py`.
- **Calibration on out-of-fold scores**, so the calibrator never sees a score from a model that trained on that row.
- **Grey zone goes to a human:** between the threshold and 1.5x the threshold the decision is `manual_review`.

### Known limits

- **Selection bias:** Home Credit only knows outcomes for loans it gave, so rejected applicants are missing from the training data.
- **No dates:** there is no out-of-time test. The holdout is random, which flatters the model if behaviour drifts.
- **The counter-offer's safety is predicted, not observed:** nobody in the data took the smaller loan.

## Research question

> For applicants with no bureau or previous-loan history, how much of the gap to the has-history segment does the application data alone close, and how much does the model depend on the external scores?

`experiments/thin_file_ablation.py` trains the same model on 4 feature sets and reports AUC for thin-file vs has-history applicants.

## Run it

```bash
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install -e ".[dev,llm,app]"
copy .env.example .env               # add your GROQ_API_KEY for letters

python -m credit_copilot.data.download        # needs the Kaggle token (below)
python -m credit_copilot.features.build       # ~5-10 min -> data/processed/features.parquet
python -m credit_copilot.modeling.train       # CV + final model -> artifacts/, reports/metrics.json
python -m credit_copilot.modeling.report      # reports/report.md: ranking, calibration, money, counter-offers, fairness
python -m experiments.thin_file_ablation      # reports/thin_file_ablation.csv
python -m credit_copilot.decision.scorer --id 100002
python -m credit_copilot.monitoring.drift --new new_applications.parquet
uvicorn credit_copilot.api.app:app --reload   # http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py            # testing page: pick an applicant, what-if on the loan, write the letter
pytest -q
```

**Kaggle token:** accept the competition rules, then Kaggle → Settings → API → *Generate New Token*, and save the token text to `C:\Users\<you>\.kaggle\access_token` (or set `KAGGLE_API_TOKEN`).

**Testing page** (`app/streamlit_app.py`): three tabs. *Real applicant* scores someone from the data (holdout ones are marked as unseen) and writes the letter in English or Hindi. *What if* keeps the same person and changes the loan amount, length and income. *Model* shows the holdout report.

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | is the model loaded |
| GET | `/model` | training date, threshold, holdout metrics |
| GET | `/applicants/{id}/score` | decision for an applicant in the feature table |
| POST | `/score` | decision for a new applicant: `{"features": {"AMT_CREDIT": ..., "AMT_ANNUITY": ..., "AMT_INCOME_TOTAL": ..., ...}}` |
| POST | `/letter` | checked letter for a decision: `{"decision": <what /score returned>, "language": "en" or "hi"}` |
| GET | `/applicants/{id}/letter?language=hi` | score + letter in one call |

Without `GROQ_API_KEY` the letter endpoints return 503 with the reason; scoring keeps working.

## Layout

```
docs/problem_framing.md        who has the problem, what success means, risks
src/credit_copilot/
  config.py                    every number and path
  data/download.py             Kaggle download
  features/
    tables.py                  read_table, safe_div, flatten
    application.py             the application form
    loan_terms.py              loan-dependent ratios (shared with counter-offer and API)
    bureau.py                  loans with other lenders
    behaviour.py               previous applications, instalments, POS, credit cards
    build.py                   joins everything -> features.parquet
  modeling/
    train.py                   baseline, LightGBM CV, calibration, threshold
    metrics.py                 AUC/Gini/KS, calibration, profit, fairness
    report.py                  holdout report card
  decision/
    policy.py                  bands and approve/review/reject rules (no ML)
    explain.py                 contributions -> readable reasons
    counter_offer.py           biggest smaller loan the model approves
    scorer.py                  ties it together; used by CLI and API
  llm/
    client.py                  Groq chat model, set up once
    facts.py                   what the LLM may see, and number matching
    faithfulness.py            rule check + LLM judge
    letters.py                 prompt, retry, template fallback
  monitoring/drift.py          PSI + missing-rate change per feature
  api/app.py                   FastAPI
experiments/thin_file_ablation.py
tests/                         31 tests: features, metrics, decisions, counter-offer, letters, drift
```

## Next

1. Full run on the real data, fill in the results above
2. Letter eval: run 200 holdout decisions through the letter pipeline, report pass rate per check and how often the template is needed
3. Loan-officer copilot: RAG over lending policy, answers with sources
4. Hindi template fallback (today the fallback is English and the response says so)
