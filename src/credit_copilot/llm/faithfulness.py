"""Check a generated letter against the facts it was given, before anyone sees it.

Two layers:
1. Rules (cheap, deterministic): every number must come from the facts, the decision must
   match, protected attributes must not appear, a counter-offer must be mentioned if there is one.
2. LLM judge (optional): lists claims the facts do not support. Catches made-up reasons
   that contain no numbers, which the rules cannot see.
"""
import json
import re

from credit_copilot.llm.facts import allowed_numbers, numbers_in, number_variants

PROTECTED_WORDS = [
    "gender", "male", "female", "religion", "caste", "pregnan", "marital", "married",
    "लिंग", "धर्म", "जाति", "विवाह",
]

# Words a letter must (or must not) contain for each decision, per language.
DECISION_WORDS = {
    "en": {"approve": ["approv"], "manual_review": ["review"],
           "reject": ["not able", "unable", "cannot", "decline", "not approved", "not been approved", "regret"]},
    "hi": {"approve": ["स्वीकृत", "मंजूर"], "manual_review": ["समीक्षा", "जांच"], "reject": ["नहीं", "अस्वीकार", "अस्वीकृत"]},
}
SAYS_APPROVED = {"en": ["has been approved", "is approved"], "hi": ["स्वीकृत कर दिया", "मंजूर कर दिया"]}
SAYS_REJECTED = {
    "en": ["not approved", "not been approved", "unable to approve", "cannot approve", "not able to approve", "declin", "reject"],
    "hi": ["अस्वीकृत", "अस्वीकार", "स्वीकृत नहीं", "मंजूर नहीं"],
}

SMALL_NUMBERS_OK = {str(i) for i in range(0, 13)}  # "1.", "2 reasons", "12 months" style numbers


def rule_check(letter: str, facts: dict, language: str = "en") -> list[str]:
    problems = []
    text = letter.lower()

    allowed = allowed_numbers(facts) | SMALL_NUMBERS_OK
    invented = [n for n in numbers_in(letter) if n not in allowed]
    if invented:
        problems.append(f"numbers not in the facts: {sorted(set(invented))}")

    protected = [w for w in PROTECTED_WORDS if w in text]
    if protected:
        problems.append(f"mentions protected attributes: {protected}")

    decision = facts["decision"]
    words = DECISION_WORDS[language][decision]
    if not any(w in text for w in words):
        problems.append(f"does not clearly state the decision '{decision}'")
    if decision != "approve" and any(w in text for w in SAYS_APPROVED[language]):
        problems.append("says the loan is approved but the decision is not approve")
    if decision == "approve" and any(w in text for w in SAYS_REJECTED[language]):
        problems.append("says the loan is not approved but the decision is approve")

    offer = facts.get("counter_offer")
    if offer:
        offer_amounts = number_variants(offer["loan_amount"])
        if not offer_amounts & set(numbers_in(letter)):
            problems.append("there is a counter-offer but the letter does not give its amount")
    return problems


JUDGE_SYSTEM = """
You check letters written to loan applicants.

You get FACTS (JSON) and a LETTER. List every claim in the LETTER about the applicant,
the decision, the reasons or the offer that the FACTS do not support.
General polite sentences ("we value you as a customer") are fine and are not claims.

Answer with JSON only, in this shape:
{"unsupported_claims": ["...", "..."]}
Use an empty list if every claim is supported.
"""


def judge_check(letter: str, facts: dict, ask_fn, model: str) -> list[str]:
    reply = ask_fn(model, JUDGE_SYSTEM, f"FACTS:\n{json.dumps(facts, ensure_ascii=False)}\n\nLETTER:\n{letter}")
    match = re.search(r"\{.*\}", reply, flags=re.S)
    if not match:
        return ["judge reply was not JSON, letter not verified"]
    try:
        claims = json.loads(match.group(0)).get("unsupported_claims", [])
    except json.JSONDecodeError:
        return ["judge reply was not JSON, letter not verified"]
    return [f"unsupported claim: {c}" for c in claims]
