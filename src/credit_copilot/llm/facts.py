"""The only things the LLM is allowed to know about an applicant.

The scorer output has more in it (applicant id, raw probability, actual outcome). The letter
gets a smaller, cleaned copy: no ids, no protected attributes, no ground truth.
"""
import re

# Features the letter must never mention, even if they ever end up in the reasons.
PROTECTED_FEATURES = {"CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN"}

# Not protected by law, but about other people (friends, family) and nothing the applicant
# can act on. The model may use them; a letter blaming someone's friends reads badly.
NOT_FOR_LETTERS = {
    "DEF_30_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
    "OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE",
}
PROTECTED_FEATURES = PROTECTED_FEATURES | NOT_FOR_LETTERS

# Reasons we name but whose raw value we do not show: 0-1 scores and ratios like 0.08 mean
# nothing to an applicant.
HIDE_VALUE_PREFIXES = ("EXT_SOURCE", "CREDIT_TERM")


def letter_facts(decision: dict) -> dict:
    reasons = decision["reasons"]
    # A rejected applicant needs to hear what hurt; an approved one what helped.
    key = "risk_down" if decision["decision"] == "approve" else "risk_up"
    shown = [
        {"reason": r["label"], "value": None if r["feature"].startswith(HIDE_VALUE_PREFIXES) else r["value"]}
        for r in reasons[key]
        if r["feature"] not in PROTECTED_FEATURES
    ]
    return {
        "decision": decision["decision"],
        "loan_requested": decision.get("loan_requested"),
        "main_reasons": shown,
        # Without this the judge flags "your score is low" as unsupported: the facts never said which way.
        "main_reasons_effect": "these lowered the risk" if key == "risk_down" else "these raised the risk",
        "counter_offer": decision.get("counter_offer"),
    }


def number_variants(value) -> set[str]:
    """All the ways a number from the facts may fairly appear in a letter."""
    if value is None:
        return set()
    try:
        x = float(str(value).replace(",", ""))
    except ValueError:
        return set()
    variants = {f"{x:g}", f"{round(x)}", f"{x:.1f}", f"{x:.2f}"}
    if 0 < x <= 1:  # shares like 0.6 may be written as 60%
        variants |= {f"{x * 100:g}", f"{round(x * 100)}"}
    return variants


def allowed_numbers(facts: dict) -> set[str]:
    allowed = set()
    for item in facts["main_reasons"]:
        allowed |= number_variants(item["value"])
    for block in (facts.get("loan_requested") or {}, facts.get("counter_offer") or {}):
        for value in block.values():
            allowed |= number_variants(value)
    return allowed


def numbers_in(text: str) -> list[str]:
    """Numbers as written in the letter, commas removed: '₹2,70,000' -> '270000'."""
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return [n.replace(",", "").rstrip(".") for n in found]
