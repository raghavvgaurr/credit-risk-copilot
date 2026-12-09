from credit_copilot.llm.facts import letter_facts, numbers_in
from credit_copilot.llm.faithfulness import judge_check, rule_check
from credit_copilot.llm.letters import generate_letter, template_letter


def decision(kind="reject", offer=True):
    return {
        "applicant_id": 123,
        "default_probability": 0.31,
        "decision": kind,
        "loan_requested": {"amount": 450000, "monthly_payment": 22500},
        "reasons": {
            "risk_up": [
                {"feature": "INST_IS_LATE_MEAN", "label": "share of past instalments paid late", "value": "0.42", "impact": 0.6},
                {"feature": "CODE_GENDER", "label": "code gender", "value": "M", "impact": 0.1},
            ],
            "risk_down": [{"feature": "YEARS_EMPLOYED", "label": "years in current job", "value": "8.2", "impact": -0.2}],
        },
        "counter_offer": {"loan_amount": 270000, "monthly_payment": 13500, "share_of_requested": 0.6,
                          "extra_down_payment": 180000, "default_probability": 0.12} if offer else None,
        "actual_outcome": "defaulted",
    }


GOOD_REJECT = ("We are not able to approve your loan of 4,50,000. The main reason is that 42% of your past "
               "instalments were paid late. We can offer 2,70,000 with a monthly payment of 13,500 if you pay "
               "the remaining 1,80,000 yourself.")


def test_facts_drop_ids_ground_truth_and_protected_features():
    facts = letter_facts(decision())
    text = str(facts)
    assert "123" not in text and "defaulted" not in text and "0.31" not in text
    assert all(r["reason"] != "code gender" for r in facts["main_reasons"])


def test_numbers_read_indian_commas():
    assert numbers_in("₹2,70,000 and 13,500.") == ["270000", "13500"]


def test_good_letter_passes_rules():
    assert rule_check(GOOD_REJECT, letter_facts(decision())) == []


def test_invented_number_is_caught():
    bad = GOOD_REJECT + " Our interest rate is 14.5%."
    problems = rule_check(bad, letter_facts(decision()))
    assert any("14.5" in p for p in problems)


def test_saying_approved_on_a_reject_is_caught():
    bad = "Your loan is approved. We can offer 2,70,000."
    problems = rule_check(bad, letter_facts(decision()))
    assert any("says the loan is approved" in p for p in problems)


def test_missing_counter_offer_is_caught():
    bad = "We are not able to approve your loan because of late instalments."
    assert any("counter-offer" in p for p in rule_check(bad, letter_facts(decision())))


def test_protected_word_is_caught():
    bad = GOOD_REJECT + " Being male was also a factor."
    assert any("protected" in p for p in rule_check(bad, letter_facts(decision())))


def test_template_letter_always_passes_its_own_rules():
    for kind in ["reject", "manual_review"]:
        for offer in [True, False]:
            facts = letter_facts(decision(kind, offer))
            assert rule_check(template_letter(facts), facts) == [], (kind, offer)


def test_retry_then_success():
    replies = iter(["Your loan is approved!", GOOD_REJECT])
    out = generate_letter(decision(), ask_fn=lambda model, system, user: next(replies), use_judge=False)
    assert out["source"] == "llm"
    assert len(out["checks"]) == 2 and out["checks"][0]["problems"]


def test_second_prompt_lists_the_problems():
    prompts = []

    def fake(model, system, user):
        prompts.append(user)
        return "Your loan is approved!"

    generate_letter(decision(), ask_fn=fake, use_judge=False)
    assert "previous letter had these problems" in prompts[1]


def test_falls_back_to_template_when_llm_keeps_failing():
    out = generate_letter(decision(), ask_fn=lambda *a: "Approved, rate 9%.", use_judge=False)
    assert out["source"] == "template"
    assert "270,000" in out["letter"]


def test_judge_findings_block_the_letter():
    def fake(model, system, user):
        if "You check letters" in system:
            return '{"unsupported_claims": ["says the applicant has too many credit cards"]}'
        return GOOD_REJECT

    out = generate_letter(decision(), ask_fn=fake, use_judge=True)
    assert out["source"] == "template"
    assert "credit cards" in out["checks"][0]["problems"][0]


def test_not_approved_wording_counts_as_reject():
    letter = "Your loan application has not been approved because many past instalments were paid late."
    facts = letter_facts(decision(offer=False))
    assert rule_check(letter, facts) == []


def test_hindi_reject_letter_on_an_approve_is_caught():
    # "स्वीकृत" sits inside "अस्वीकृत", so the approve word alone used to let this through
    facts = letter_facts(decision("approve", offer=False))
    problems = rule_check("आपका ऋण आवेदन अस्वीकृत किया गया है।", facts, "hi")
    assert any("not approved" in p for p in problems)


def test_hindi_asvikrit_counts_as_reject():
    facts = letter_facts(decision(offer=False))
    assert rule_check("आपका ऋण आवेदन अस्वीकृत किया गया है।", facts, "hi") == []


def test_external_score_value_is_hidden_but_reason_kept():
    d = decision(offer=False)
    d["reasons"]["risk_up"].append({"feature": "EXT_SOURCE_MEAN", "label": "average external credit score", "value": "0.214", "impact": 0.9})
    facts = letter_facts(d)
    ext = [r for r in facts["main_reasons"] if r["reason"] == "average external credit score"]
    assert ext == [{"reason": "average external credit score", "value": None}]
    assert "0.214" not in str(facts)
    assert facts["main_reasons_effect"] == "these raised the risk"


def test_judge_garbage_reply_is_not_treated_as_pass():
    assert judge_check("letter", {}, lambda *a: "looks fine to me", "m")


def test_occupation_becomes_one_neutral_line_without_value():
    d = decision()
    d["reasons"]["risk_up"] += [
        {"feature": "OCCUPATION_TYPE", "label": "occupation", "value": "Drivers", "impact": 0.3},
        {"feature": "ORGANIZATION_TYPE", "label": "employer type", "value": "Self-employed", "impact": 0.2},
    ]
    facts = letter_facts(d)
    text = str(facts)
    assert "Drivers" not in text and "Self-employed" not in text
    profile = [r for r in facts["main_reasons"] if r["reason"] == "general employment and income profile"]
    assert profile == [{"reason": "general employment and income profile", "value": None}]
