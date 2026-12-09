# Problem framing

Written before the modelling, the way I would scope this for a lender as a forward-deployed engineer.
If a section here changes, the code should change with it.

## 1. Who has the problem

A consumer lender (NBFC / bank) giving small loans to people with little or no credit history.
In India that is a large share of applicants: first-time borrowers, gig workers, people outside cities.

Three people touch every application:

| Person | What they need | What hurts today |
|---|---|---|
| Credit risk head | Lose less to defaults without approving fewer people | A single bureau score says almost nothing about thin-file applicants, so they get rejected by default |
| Loan officer | Decide the grey-zone cases fast and defend the decision | No reason behind a score, so manual review is slow and inconsistent |
| Applicant | Know why they were rejected and what to change | A one-line "not eligible" with no reason and no alternative |

## 2. The real problem (not "predict default")

Predicting default is the tool. The job is **making a better lending decision per applicant**:

1. **Price the risk correctly**: a probability that means what it says (calibration), not just a ranking.
2. **Decide in money, not accuracy**: the cut-off comes from expected profit and loss.
3. **Say why**: every decision carries its reasons. Lenders in India are expected to tell rejected borrowers why (RBI Fair Practices Code), so this is a requirement, not decoration.
4. **Offer a way to yes**: a rejected applicant often qualifies for a smaller loan. A counter-offer keeps a customer that a plain reject would lose.
5. **Be fair to the thin-file segment specifically**: if the model is only good for people who already have credit history, it solves nothing new.

## 3. How success is measured

| Level | Metric | Why this one |
|---|---|---|
| Model | AUC / Gini / KS on an untouched holdout | Ranking quality, the number risk teams quote |
| Model | Expected calibration error, decile table | The decision rule multiplies probabilities by money, so they have to be right |
| Business | Profit vs "approve everyone" and vs the baseline scorecard | The only number the credit head actually cares about |
| Segment | AUC and wrongly-rejected rate for thin-file vs has-history | The point of the project |
| Fairness | Approval and wrongly-rejected rates by gender and age | Gender is never an input; outcomes are still audited |
| Recourse | Share of rejects that get a valid counter-offer | Revenue a plain reject throws away |
| LLM layer (later) | Faithfulness: every claim in the letter maps to a reason in the JSON | An explanation that invents reasons is worse than none |

## 4. Where ML stops and the LLM starts

The **decision stays with the ML model**. It is deterministic, calibrated, testable and auditable.
An LLM making credit decisions would be none of those.

The LLM does what ML cannot:
- Turn the reasons JSON into a letter the applicant understands (Hindi / English)
- Answer the loan officer's questions grounded in lending policy (RAG), with sources
- Later: read documents thin-file people *do* have (bank statements, salary slips) and turn them into features

Guardrails: the LLM only sees the reasons JSON, never protected attributes, and its output is checked against that JSON before it is shown.

## 5. Risks I know about

- **Selection bias.** Home Credit only knows outcomes for loans it gave. Rejected applicants are not in the data, so the model has never seen the people it is most likely to reject. This is the classic reject-inference problem. I report it instead of hiding it, and treat thin-file results with extra caution.
- **No time column.** The data has no application date, so a true out-of-time test is not possible. The holdout is a random stratified 20%, which overestimates performance under drift.
- **Business numbers are assumptions.** Margin and loss-given-default are set in `config.py`, not taken from Home Credit.
- **External scores (EXT_SOURCE_*)** are the strongest features and are black boxes from other bureaus. The ablation measures how much the model leans on them.

## 6. Research question the project answers

> For applicants with no bureau or previous-loan history, how much of the gap to the has-history segment does the application data alone close, and how much does the model depend on external scores?

Answered by `experiments/thin_file_ablation.py`.

## 7. Roadmap

1. ML core: features, calibrated model, profit threshold, reasons, counter-offer, API ✅ code written
2. Results on the real data and the thin-file ablation
3. LLM layer: grounded letters + faithfulness eval, officer copilot with RAG over policy
4. Monitoring: drift (PSI) between training data and new applications
