"""Streamlit page for trying the model by hand. For testing and demos, not the real frontend.

Talks to the Scorer directly (no API server needed).

Run: streamlit run app/streamlit_app.py
"""
import json

import pandas as pd
import streamlit as st

from credit_copilot.config import ARTIFACTS_DIR, FEATURES_FILE, ID_COL, RESULTS_DIR, TARGET
from credit_copilot.decision.scorer import Scorer
from credit_copilot.features.loan_terms import add_loan_terms

st.set_page_config(page_title="Credit Risk Copilot", layout="wide")

DECISION_LOOK = {
    "approve": ("Approve", "green"),
    "manual_review": ("Manual review", "orange"),
    "reject": ("Reject", "red"),
}


@st.cache_resource
def load_scorer():
    return Scorer(ARTIFACTS_DIR, FEATURES_FILE)


@st.cache_data
def load_features():
    return pd.read_parquet(FEATURES_FILE).set_index(ID_COL, drop=False)


@st.cache_data
def holdout_ids():
    """Applicants the model never trained on, split by what it predicted. Better for demos."""
    path = RESULTS_DIR / "holdout_predictions.parquet"
    if not path.exists():
        return None
    preds = pd.read_parquet(path)
    return preds[[ID_COL, TARGET, "p_lgbm"]]


def money(x):
    return "-" if x is None else f"{x:,.0f}"


def show_decision(result: dict, actual: str | None = None, in_holdout: bool = False):
    label, colour = DECISION_LOOK[result["decision"]]
    a, b, c, d = st.columns(4)
    a.markdown(f"### :{colour}[{label}]")
    b.metric("Default probability", f"{result['default_probability']:.1%}")
    c.metric("Risk band", result["risk_band"])
    d.metric("Cut-off", f"{result['threshold']:.1%}")
    if actual:
        seen = "holdout, the model never saw this applicant" if in_holdout else "training data, the model learned from this one"
        st.caption(f"What really happened with this loan: **{actual}** ({seen})")

    loan = result["loan_requested"]
    st.write(f"Asked for **{money(loan['amount'])}**, monthly payment **{money(loan['monthly_payment'])}**")

    offer = result["counter_offer"]
    if offer:
        st.success(
            f"Counter-offer: **{money(offer['loan_amount'])}** ({offer['share_of_requested']:.0%} of the amount asked), "
            f"monthly payment {money(offer['monthly_payment'])}, extra down payment {money(offer['extra_down_payment'])}. "
            f"Risk at that amount: {offer['default_probability']:.1%}"
        )
    elif result["decision"] != "approve":
        st.warning("No smaller loan gets under the cut-off either.")

    up, down = st.columns(2)
    with up:
        st.markdown("**Pushed risk up**")
        st.dataframe(reason_table(result["reasons"]["risk_up"]), hide_index=True, width="stretch")
    with down:
        st.markdown("**Pulled risk down**")
        st.dataframe(reason_table(result["reasons"]["risk_down"]), hide_index=True, width="stretch")


def reason_table(reasons):
    return pd.DataFrame([{"reason": r["label"], "value": r["value"], "impact": r["impact"]} for r in reasons])


def letter_box(result: dict, key: str):
    language = st.radio("Letter language", ["en", "hi"], horizontal=True, key=f"lang_{key}",
                        format_func={"en": "English", "hi": "Hindi"}.get)
    if not st.button("Write letter", key=f"btn_{key}"):
        return
    from credit_copilot.llm.letters import generate_letter
    try:
        with st.spinner("Writing and checking the letter..."):
            out = generate_letter(result, language=language)
    except (RuntimeError, ImportError) as err:  # no GROQ_API_KEY, or langchain-groq not installed
        st.error(str(err))
        return
    st.info(out["letter"])
    st.caption(f"Source: {out['source']}  |  checks: {out['checks']}")
    with st.expander("Facts the LLM was given (nothing else)"):
        st.json(out["facts"])


scorer = load_scorer()
st.title("Credit Risk Copilot")
st.caption("Default risk, reasons and a counter-offer for one loan application. Testing page.")

pick_tab, whatif_tab, model_tab = st.tabs(["Real applicant", "What if", "Model"])

with pick_tab:
    ids = holdout_ids()
    if ids is not None:
        group = st.selectbox("Pick from holdout applicants", ["any", "low risk", "borderline", "high risk"])
        pool = {
            "any": ids,
            "low risk": ids[ids.p_lgbm < 0.05],
            "borderline": ids[(ids.p_lgbm >= scorer.threshold * 0.8) & (ids.p_lgbm < scorer.threshold * 1.5)],
            "high risk": ids[ids.p_lgbm >= 0.3],
        }[group]
        if st.button("Random applicant"):
            st.session_state.applicant_id = int(pool[ID_COL].sample(1).iloc[0])
    applicant_id = st.number_input("Applicant id (SK_ID_CURR)", value=st.session_state.get("applicant_id", 100002), step=1)

    result = scorer.score_id(int(applicant_id))
    if result is None:
        st.error("No applicant with that id.")
    else:
        st.session_state.applicant_id = int(applicant_id)
        in_holdout = ids is not None and int(applicant_id) in set(ids[ID_COL])
        show_decision(result, result.get("actual_outcome"), in_holdout)
        letter_box(result, "real")

with whatif_tab:
    st.write("Take a real applicant and change the loan. Everything else about them stays the same.")
    applicant_id = st.session_state.get("applicant_id", 100002)
    features = load_features()
    if applicant_id not in features.index:
        st.error("Pick a valid applicant in the first tab.")
    else:
        row = features.loc[[applicant_id]].reset_index(drop=True)
        credit, annuity = float(row.AMT_CREDIT.iloc[0]), float(row.AMT_ANNUITY.iloc[0])
        income = float(row.AMT_INCOME_TOTAL.iloc[0])
        st.caption(f"Applicant {applicant_id}: asked {money(credit)}, monthly payment {money(annuity)}, income {money(income)}")

        share = st.slider("Loan amount, % of what they asked", 20, 150, 100, step=5) / 100
        months_now = round(credit / annuity) if annuity else 24
        months = st.slider("Rough number of months", 6, 72, min(max(months_now, 6), 72))
        new_income = st.number_input("Income", value=income, step=10000.0)

        changed = row.copy()
        changed["AMT_CREDIT"] = credit * share
        # Scale the real payment instead of credit / months, so untouched sliders give back the exact original.
        changed["AMT_ANNUITY"] = annuity * share * months_now / months
        changed["AMT_INCOME_TOTAL"] = new_income
        changed = add_loan_terms(changed)
        show_decision(scorer.score_frame(changed)[0])

with model_tab:
    metrics_file = RESULTS_DIR / "metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        a, b, c, d = st.columns(4)
        a.metric("Holdout AUC", m["lgbm_holdout"]["auc"], f"{m['lgbm_holdout']['auc'] - m['baseline_holdout']['auc']:+.3f} vs logistic")
        b.metric("Calibration error", m["lgbm_ece_holdout"])
        c.metric("Approval rate", f"{m['approval_rate_holdout']:.1%}")
        d.metric("Cut-off", m["threshold"])
    report = RESULTS_DIR / "report.md"
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
